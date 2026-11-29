from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from . import config as C

def _read(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(C.DATA_DIR / f"{name}.csv", encoding="utf-8", **kw)

def load_raw() -> dict[str, pd.DataFrame]:
    dates = [
        "order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
        "order_delivered_customer_date", "order_estimated_delivery_date",
    ]
    return {
        "orders": _read("olist_orders_dataset", parse_dates=dates),
        "items": _read("olist_order_items_dataset", parse_dates=["shipping_limit_date"]),
        "products": _read("olist_products_dataset"),
        "sellers": _read("olist_sellers_dataset"),
        "customers": _read("olist_customers_dataset"),
        "payments": _read("olist_order_payments_dataset"),
        "reviews": _read("olist_order_reviews_dataset"),
        "geo": _read("olist_geolocation_dataset"),
    }

def base_orders(raw: dict[str, pd.DataFrame], log: dict) -> pd.DataFrame:
    o = raw["orders"]
    log["n_orders_raw"] = len(o)
    o = o[o["order_status"] == "delivered"]
    log["n_delivered"] = len(o)
    log["n_2016_removed"] = int((o["order_purchase_timestamp"].dt.year < 2017).sum())
    o = o[o["order_purchase_timestamp"].dt.year >= 2017]
    st = raw["customers"].set_index("customer_id")["customer_state"]
    keep = (o["customer_id"].map(st) == C.SUBSET_STATE) & (o["order_purchase_timestamp"].dt.year == C.SUBSET_YEAR)
    log["subset"] = f"{C.SUBSET_STATE} {C.SUBSET_YEAR}"
    log["n_outside_subset_removed"] = int((~keep).sum())
    o = o[keep]
    log["n_no_delivery_date_removed"] = int(o["order_delivered_customer_date"].isna().sum())
    o = o[o["order_delivered_customer_date"].notna()].copy()
    log["anomaly_carrier_after_delivery"] = int(
        (o["order_delivered_carrier_date"] > o["order_delivered_customer_date"]).sum()
    )
    o[C.TARGET] = (
        o["order_delivered_customer_date"].dt.normalize() > o["order_estimated_delivery_date"]
    ).astype(int)
    log["N"] = len(o)
    log["n_late"] = int(o[C.TARGET].sum())
    log["pi"] = float(o[C.TARGET].mean())
    return o.reset_index(drop=True)

def split_ids(orders: pd.DataFrame, seed: int = C.SEED) -> dict[str, np.ndarray]:
    ids, y = orders["order_id"].to_numpy(), orders[C.TARGET].to_numpy()
    tr, tmp, _, ytmp = train_test_split(ids, y, test_size=C.VAL_FRAC + C.TEST_FRAC, stratify=y, random_state=seed)
    va, te = train_test_split(tmp, test_size=C.TEST_FRAC / (C.VAL_FRAC + C.TEST_FRAC), stratify=ytmp, random_state=seed)
    return {"train": tr, "val": va, "test": te}

def _geo_lookup(geo: pd.DataFrame, log: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    inside = geo["geolocation_lat"].between(*C.BR_LAT) & geo["geolocation_lng"].between(*C.BR_LNG)
    log["anomaly_geo_outside_brazil"] = int((~inside).sum())
    g = geo[inside]
    by_zip = g.groupby("geolocation_zip_code_prefix")[["geolocation_lat", "geolocation_lng"]].mean()
    by_city = g.groupby(["geolocation_city", "geolocation_state"])[["geolocation_lat", "geolocation_lng"]].mean()
    by_state = g.groupby("geolocation_state")[["geolocation_lat", "geolocation_lng"]].mean()
    return by_zip, by_city, by_state

def _attach_coords(df: pd.DataFrame, prefix: str, lookups, log: dict) -> pd.DataFrame:
    by_zip, by_city, by_state = lookups
    zip_col, city_col, st_col = f"{prefix}_zip_code_prefix", f"{prefix}_city", f"{prefix}_state"
    lat = df[zip_col].map(by_zip["geolocation_lat"])
    lng = df[zip_col].map(by_zip["geolocation_lng"])
    miss = lat.isna()
    log[f"{prefix}_zip_without_geo_frac"] = float(miss.mean())
    key = pd.MultiIndex.from_arrays([df[city_col], df[st_col]])
    lat = lat.fillna(pd.Series(by_city["geolocation_lat"].reindex(key).to_numpy(), index=df.index))
    lng = lng.fillna(pd.Series(by_city["geolocation_lng"].reindex(key).to_numpy(), index=df.index))
    lat = lat.fillna(df[st_col].map(by_state["geolocation_lat"]))
    lng = lng.fillna(df[st_col].map(by_state["geolocation_lng"]))
    return df.assign(**{f"{prefix}_lat": lat, f"{prefix}_lng": lng})

def haversine_km(lat1, lng1, lat2, lng2):
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))

def _mode(s: pd.Series):
    m = s.mode()
    return m.iloc[0] if len(m) else np.nan

def build_features(raw: dict[str, pd.DataFrame], orders: pd.DataFrame, train_ids: np.ndarray, log: dict) -> pd.DataFrame:
    train_set = set(train_ids)
    items = raw["items"].merge(orders[["order_id"]], on="order_id")
    prods = raw["products"].copy()

    log["products_missing_category"] = int(prods["product_category_name"].isna().sum())
    prods["product_category"] = prods["product_category_name"].fillna("desconhecida")
    dims = ["product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm"]
    log["products_missing_dims"] = int(prods[dims].isna().any(axis=1).sum())
    log["products_weight_zero"] = int((prods["product_weight_g"] == 0).sum())
    prods.loc[prods["product_weight_g"] == 0, "product_weight_g"] = np.nan
    prods["volume_cm3"] = prods["product_length_cm"] * prods["product_height_cm"] * prods["product_width_cm"]
    train_prod_ids = items.loc[items["order_id"].isin(train_set), "product_id"].unique()
    ptr = prods[prods["product_id"].isin(train_prod_ids)]
    for col in ["product_weight_g", "volume_cm3"]:
        med_cat = ptr.groupby("product_category")[col].median()
        med_all = ptr[col].median()
        prods[col] = prods[col].fillna(prods["product_category"].map(med_cat)).fillna(med_all)

    items = items.merge(prods[["product_id", "product_category", "product_weight_g", "volume_cm3"]], on="product_id", how="left")
    sellers = raw["sellers"]
    customers = raw["customers"]
    lookups = _geo_lookup(raw["geo"], log)
    sellers = _attach_coords(sellers, "seller", lookups, log)
    customers = _attach_coords(customers, "customer", lookups, log)

    items = items.merge(sellers[["seller_id", "seller_state", "seller_lat", "seller_lng"]], on="seller_id", how="left")
    items = items.merge(orders[["order_id", "customer_id"]], on="order_id").merge(
        customers[["customer_id", "customer_lat", "customer_lng"]], on="customer_id", how="left"
    )
    items["dist_km"] = haversine_km(items["seller_lat"], items["seller_lng"], items["customer_lat"], items["customer_lng"])

    agg = items.groupby("order_id").agg(
        price_total=("price", "sum"),
        freight_total=("freight_value", "sum"),
        n_items=("order_item_id", "count"),
        n_sellers=("seller_id", "nunique"),
        weight_total_g=("product_weight_g", "sum"),
        volume_total_cm3=("volume_cm3", "sum"),
        distance_km=("dist_km", "max"),
        shipping_limit=("shipping_limit_date", "max"),
        seller_lat=("seller_lat", "mean"),
        seller_lng=("seller_lng", "mean"),
    )
    cat_mode = items.groupby("order_id")["product_category"].agg(_mode).rename("product_category")
    seller_st = items.groupby("order_id")["seller_state"].agg(_mode).rename("seller_state")

    pay = raw["payments"].merge(orders[["order_id"]], on="order_id")
    n_inst = pay.groupby("order_id")["payment_installments"].max().rename("n_installments")
    main_type = (
        pay.groupby(["order_id", "payment_type"])["payment_value"].sum().reset_index()
        .sort_values(["order_id", "payment_value"], ascending=[True, False])
        .drop_duplicates("order_id").set_index("order_id")["payment_type"]
    )

    df = orders[["order_id", "customer_id", "order_purchase_timestamp", "order_estimated_delivery_date", C.TARGET]].copy()
    df = df.merge(customers[["customer_id", "customer_lat", "customer_lng"]], on="customer_id", how="left")
    df = df.join(agg, on="order_id").join(cat_mode, on="order_id").join(seller_st, on="order_id")
    df = df.join(n_inst, on="order_id").join(main_type, on="order_id")
    df["promised_days"] = (
        df["order_estimated_delivery_date"] - df["order_purchase_timestamp"].dt.normalize()
    ).dt.days.astype(float)
    df["purchase_month"] = df["order_purchase_timestamp"].dt.month.astype(str)
    df["purchase_weekday"] = df["order_purchase_timestamp"].dt.dayofweek.astype(str)
    # shipping_limit_date é definido no momento da venda (prazo do vendedor para postar), logo não vaza
    df["posting_window_days"] = (df["shipping_limit"] - df["order_purchase_timestamp"]).dt.total_seconds() / 86400
    df["carrier_slack_days"] = (df["order_estimated_delivery_date"] - df["shipping_limit"]).dt.total_seconds() / 86400
    df["purchase_hour"] = df["order_purchase_timestamp"].dt.hour.astype(float)
    df["purchase_day"] = df["order_purchase_timestamp"].dt.day.astype(float)


    is_tr = df["order_id"].isin(train_set)
    log["orders_missing_payment"] = int(df["payment_type"].isna().sum())
    log["orders_missing_items"] = int(df["price_total"].isna().sum())
    df.loc[df["n_installments"] == 0, "n_installments"] = 1
    # janela/folga têm registros extremos (até ~1000 dias): winsorização nos quantis 0,5% e 99,5% do treino
    for col in ["posting_window_days", "carrier_slack_days"]:
        lo, hi = df.loc[is_tr, col].quantile([0.005, 0.995])
        log[f"{col}_clip"] = [float(lo), float(hi)]
        df[col] = df[col].clip(lo, hi)
    for col in C.NUMERIC:
        df[col] = df[col].fillna(df.loc[is_tr, col].median())
    for col in C.CATEGORICAL:
        df[col] = df[col].fillna(df.loc[is_tr, col].mode().iloc[0]).astype(str)
    assert df[C.FEATURES].isna().sum().sum() == 0
    return df

def load_dataset(log: dict | None = None):
    log = {} if log is None else log
    raw = load_raw()
    orders = base_orders(raw, log)
    splits = split_ids(orders)
    df = build_features(raw, orders, splits["train"], log)
    df = df.set_index("order_id")
    log["d"] = len(C.FEATURES)
    for k, v in splits.items():
        log[f"n_{k}"] = len(v)
        log[f"pi_{k}"] = float(df.loc[v, C.TARGET].mean())
    return df, splits, raw, log
