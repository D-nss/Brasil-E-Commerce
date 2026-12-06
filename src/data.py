import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C

GEO_COORDS = ["geolocation_lat", "geolocation_lng"]
SECONDS_PER_DAY = 86400


def _read_csv(name: str, **kwargs) -> pd.DataFrame:
    return pd.read_csv(C.DATA_DIR / f"{name}.csv", **kwargs)


def load_raw() -> dict[str, pd.DataFrame]:
    order_dates = [
        "order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
        "order_delivered_customer_date", "order_estimated_delivery_date",
    ]
    return {
        "orders": _read_csv("olist_orders_dataset", parse_dates=order_dates),
        "items": _read_csv("olist_order_items_dataset", parse_dates=["shipping_limit_date"]),
        "products": _read_csv("olist_products_dataset"),
        "sellers": _read_csv("olist_sellers_dataset"),
        "customers": _read_csv("olist_customers_dataset"),
        "payments": _read_csv("olist_order_payments_dataset"),
        "reviews": _read_csv("olist_order_reviews_dataset"),
        "geo": _read_csv("olist_geolocation_dataset"),
    }


def select_orders(raw: dict[str, pd.DataFrame], log: dict) -> pd.DataFrame:
    orders = raw["orders"]
    log["n_orders_raw"] = len(orders)

    orders = orders[orders["order_status"] == "delivered"]
    log["n_delivered"] = len(orders)

    log["n_2016_removed"] = int((orders["order_purchase_timestamp"].dt.year < 2017).sum())
    orders = orders[orders["order_purchase_timestamp"].dt.year >= 2017]

    customer_state = orders["customer_id"].map(raw["customers"].set_index("customer_id")["customer_state"])
    in_subset = (customer_state == C.SUBSET_STATE) & (orders["order_purchase_timestamp"].dt.year == C.SUBSET_YEAR)
    log["subset"] = f"{C.SUBSET_STATE} {C.SUBSET_YEAR}"
    log["n_outside_subset_removed"] = int((~in_subset).sum())
    orders = orders[in_subset]

    delivered_at = orders["order_delivered_customer_date"]
    log["n_no_delivery_date_removed"] = int(delivered_at.isna().sum())
    orders = orders[delivered_at.notna()].copy()

    log["anomaly_carrier_after_delivery"] = int(
        (orders["order_delivered_carrier_date"] > orders["order_delivered_customer_date"]).sum()
    )
    # A data estimada cai sempre a meia-noite; entrega em qualquer dia posterior conta como atraso
    orders[C.TARGET] = (
        orders["order_delivered_customer_date"].dt.normalize() > orders["order_estimated_delivery_date"]
    ).astype(int)
    log["N"] = len(orders)
    log["n_late"] = int(orders[C.TARGET].sum())
    log["pi"] = float(orders[C.TARGET].mean())
    return orders.reset_index(drop=True)


def split_order_ids(orders: pd.DataFrame, seed: int = C.SEED) -> dict[str, np.ndarray]:
    order_ids, late = orders["order_id"].to_numpy(), orders[C.TARGET].to_numpy()
    train_ids, holdout_ids, _, holdout_late = train_test_split(
        order_ids, late, test_size=C.VAL_FRAC + C.TEST_FRAC, stratify=late, random_state=seed)
    val_ids, test_ids = train_test_split(
        holdout_ids, test_size=C.TEST_FRAC / (C.VAL_FRAC + C.TEST_FRAC), stratify=holdout_late, random_state=seed)
    return {"train": train_ids, "val": val_ids, "test": test_ids}


def _clean_products(products: pd.DataFrame, train_product_ids: np.ndarray, log: dict) -> pd.DataFrame:
    products = products.copy()
    log["products_missing_category"] = int(products["product_category_name"].isna().sum())
    products["product_category"] = products["product_category_name"].fillna("desconhecida")

    dims = ["product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm"]
    log["products_missing_dims"] = int(products[dims].isna().any(axis=1).sum())
    weight_is_zero = products["product_weight_g"] == 0
    log["products_weight_zero"] = int(weight_is_zero.sum())
    products.loc[weight_is_zero, "product_weight_g"] = np.nan
    products["volume_cm3"] = products["product_length_cm"] * products["product_height_cm"] * products["product_width_cm"]

    train_products = products[products["product_id"].isin(train_product_ids)]
    for col in ["product_weight_g", "volume_cm3"]:
        median_by_category = train_products.groupby("product_category")[col].median()
        products[col] = (
            products[col]
            .fillna(products["product_category"].map(median_by_category))
            .fillna(train_products[col].median())
        )
    return products


def _geo_lookup(geo: pd.DataFrame, log: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    inside_brazil = geo["geolocation_lat"].between(*C.BR_LAT) & geo["geolocation_lng"].between(*C.BR_LNG)
    log["anomaly_geo_outside_brazil"] = int((~inside_brazil).sum())
    geo = geo[inside_brazil]
    by_zip = geo.groupby("geolocation_zip_code_prefix")[GEO_COORDS].mean()
    by_city = geo.groupby(["geolocation_city", "geolocation_state"])[GEO_COORDS].mean()
    by_state = geo.groupby("geolocation_state")[GEO_COORDS].mean()
    return by_zip, by_city, by_state


def _attach_coords(df: pd.DataFrame, prefix: str, geo_lookups, log: dict) -> pd.DataFrame:
    by_zip, by_city, by_state = geo_lookups
    zip_code, city, state = df[f"{prefix}_zip_code_prefix"], df[f"{prefix}_city"], df[f"{prefix}_state"]
    log[f"{prefix}_zip_without_geo_frac"] = float(zip_code.map(by_zip["geolocation_lat"]).isna().mean())
    city_key = pd.MultiIndex.from_arrays([city, state])
    coords = {}
    for geo_col in GEO_COORDS:
        by_city_values = pd.Series(by_city[geo_col].reindex(city_key).to_numpy(), index=df.index)
        coords[f"{prefix}_{geo_col.removeprefix('geolocation_')}"] = (
            zip_code.map(by_zip[geo_col]).fillna(by_city_values).fillna(state.map(by_state[geo_col])))
    return df.assign(**coords)


def haversine_km(lat1, lng1, lat2, lng2):
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def _mode(values: pd.Series):
    modes = values.mode()  # vem ordenado: em empate fica o menor valor
    return modes.iloc[0] if len(modes) else np.nan


def _order_item_features(items: pd.DataFrame) -> pd.DataFrame:
    by_order = items.groupby("order_id")
    totals = by_order.agg(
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
    product_category = by_order["product_category"].agg(_mode).rename("product_category")
    seller_state = by_order["seller_state"].agg(_mode).rename("seller_state")
    return totals.join(product_category).join(seller_state)


def _payment_features(payments: pd.DataFrame, orders: pd.DataFrame) -> pd.DataFrame:
    payments = payments.merge(orders[["order_id"]], on="order_id")
    n_installments = payments.groupby("order_id")["payment_installments"].max().rename("n_installments")
    main_payment_type = (
        payments.groupby(["order_id", "payment_type"])["payment_value"].sum().reset_index()
        .sort_values(["order_id", "payment_value"], ascending=[True, False])
        .drop_duplicates("order_id").set_index("order_id")["payment_type"]
    )
    return n_installments.to_frame().join(main_payment_type)


def _add_purchase_time_features(df: pd.DataFrame) -> None:
    purchased_at = df["order_purchase_timestamp"]
    promised_date = df["order_estimated_delivery_date"]
    df["promised_days"] = (promised_date - purchased_at.dt.normalize()).dt.days.astype(float)
    df["purchase_month"] = purchased_at.dt.month.astype(str)
    df["purchase_weekday"] = purchased_at.dt.dayofweek.astype(str)
    # shipping_limit_date fica definido na venda, entao nao vaza o resultado
    df["posting_window_days"] = (df["shipping_limit"] - purchased_at).dt.total_seconds() / SECONDS_PER_DAY
    df["carrier_slack_days"] = (promised_date - df["shipping_limit"]).dt.total_seconds() / SECONDS_PER_DAY
    df["purchase_hour"] = purchased_at.dt.hour.astype(float)
    df["purchase_day"] = purchased_at.dt.day.astype(float)


def _clip_and_impute_with_train_stats(df: pd.DataFrame, is_train: pd.Series, log: dict) -> None:
    df.loc[df["n_installments"] == 0, "n_installments"] = 1
    # Ha registros de ate ~1000 dias; cortar nos quantis do treino limita o peso deles
    for col in ["posting_window_days", "carrier_slack_days"]:
        low, high = df.loc[is_train, col].quantile([0.005, 0.995])
        log[f"{col}_clip"] = [float(low), float(high)]
        df[col] = df[col].clip(low, high)
    for col in C.NUMERIC:
        df[col] = df[col].fillna(df.loc[is_train, col].median())
    for col in C.CATEGORICAL:
        df[col] = df[col].fillna(df.loc[is_train, col].mode().iloc[0]).astype(str)


def build_features(raw: dict[str, pd.DataFrame], orders: pd.DataFrame, train_ids: np.ndarray, log: dict) -> pd.DataFrame:
    train_ids = set(train_ids)
    items = raw["items"].merge(orders[["order_id"]], on="order_id")
    train_product_ids = items.loc[items["order_id"].isin(train_ids), "product_id"].unique()
    products = _clean_products(raw["products"], train_product_ids, log)

    geo_lookups = _geo_lookup(raw["geo"], log)
    sellers = _attach_coords(raw["sellers"], "seller", geo_lookups, log)
    customer_coords = _attach_coords(raw["customers"], "customer", geo_lookups, log)[
        ["customer_id", "customer_lat", "customer_lng"]]

    items = (
        items
        .merge(products[["product_id", "product_category", "product_weight_g", "volume_cm3"]], on="product_id", how="left")
        .merge(sellers[["seller_id", "seller_state", "seller_lat", "seller_lng"]], on="seller_id", how="left")
        .merge(orders[["order_id", "customer_id"]], on="order_id")
        .merge(customer_coords, on="customer_id", how="left")
    )
    items["dist_km"] = haversine_km(items["seller_lat"], items["seller_lng"], items["customer_lat"], items["customer_lng"])

    df = (
        orders[["order_id", "customer_id", "order_purchase_timestamp", "order_estimated_delivery_date", C.TARGET]]
        .merge(customer_coords, on="customer_id", how="left")
        .join(_order_item_features(items), on="order_id")
        .join(_payment_features(raw["payments"], orders), on="order_id")
    )
    _add_purchase_time_features(df)

    log["orders_missing_payment"] = int(df["payment_type"].isna().sum())
    log["orders_missing_items"] = int(df["price_total"].isna().sum())
    _clip_and_impute_with_train_stats(df, df["order_id"].isin(train_ids), log)
    if df[C.FEATURES].isna().any().any():
        raise ValueError("atributos com valores faltantes depois da imputacao")
    return df


def load_dataset():
    log = {}
    raw = load_raw()
    orders = select_orders(raw, log)
    splits = split_order_ids(orders)
    df = build_features(raw, orders, splits["train"], log).set_index("order_id")
    log["d"] = len(C.FEATURES)
    for split_name, ids in splits.items():
        log[f"n_{split_name}"] = len(ids)
        log[f"pi_{split_name}"] = float(df.loc[ids, C.TARGET].mean())
    return df, splits, raw, log
