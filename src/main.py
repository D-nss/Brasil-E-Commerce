import os

os.environ.setdefault("PYTHONHASHSEED", "42")  # antes dos imports pesados, para os processos filhos herdarem

import argparse
import json
import pickle
import random
import sys
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from . import config as C
from . import models as M
from .data import load_dataset
from .evaluate import (bootstrap_metrics, confidence_intervals, confusion_at, full_metrics, mean_cost,
                       paired_differences)
from .gate import run_gate
from .plotting import COLORS, ORDER, save_table, savefig

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


def utf8_console():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass


def seed_everything(seed=C.SEED):
    random.seed(seed)
    np.random.seed(seed)


def _late_rate(df, by) -> pd.DataFrame:
    return df.groupby(by, observed=True)[C.TARGET].agg(["mean", "count"])


def review_score_by_lateness(df, reviews):
    scored = df.join(reviews.groupby("order_id")["review_score"].mean(), how="left")
    table = scored.groupby(C.TARGET)["review_score"].agg(["mean", "count"]).reset_index()
    table["situacao"] = table[C.TARGET].map({0: "Entregue no prazo", 1: "Entregue com atraso"})
    table["frac_nota_le_2"] = scored.groupby(C.TARGET)["review_score"].apply(lambda s: (s <= 2).mean()).to_numpy()
    save_table(table, "s1_avaliacao_por_atraso")


def late_rate_by_month(df, pi):
    monthly = _late_rate(df, df["order_purchase_timestamp"].dt.to_period("M")).reset_index()
    monthly.columns = ["mes", "taxa_atraso", "n"]
    monthly["mes"] = monthly["mes"].astype(str)
    save_table(monthly, "s1_taxa_atraso_por_mes")

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.bar(monthly["mes"], monthly["taxa_atraso"] * 100, color="#4C72B0")
    ax.axhline(pi * 100, ls="--", c="k", lw=1, label=f"média = {pi*100:.2f}%")
    ax.set_ylabel("Taxa de atraso (%)")
    ax.set_xlabel("Mês da compra")
    ax.tick_params(axis="x", rotation=60)
    ax.legend()
    savefig(fig, "s1_taxa_atraso_por_mes")


def late_rate_by_segment(df):
    promised_band = pd.cut(df["promised_days"], [-np.inf, 19, 24, 29, np.inf], labels=["≤19", "20–24", "25–29", "≥30"])
    by_promised = _late_rate(df, promised_band).reset_index()
    save_table(by_promised.rename(columns={"promised_days": "prazo", "mean": "taxa_atraso", "count": "n"}),
               "s1_taxa_atraso_por_prazo")

    by_seller_state = _late_rate(df, "seller_state").sort_values("count", ascending=False).reset_index()
    save_table(by_seller_state.rename(columns={"mean": "taxa_atraso", "count": "n"}), "s1_taxa_atraso_por_uf_vendedor")

    by_distance = df.groupby(pd.qcut(df["distance_km"], 4), observed=True)[C.TARGET].mean().reset_index()
    by_distance["distance_km"] = by_distance["distance_km"].astype(str)
    save_table(by_distance.rename(columns={C.TARGET: "taxa_atraso"}), "s1_taxa_atraso_por_quartil_distancia")


def feature_descriptives(df):
    numeric = df[C.NUMERIC]
    desc = numeric.describe(percentiles=[0.5, 0.9, 0.99]).T.reset_index().rename(columns={"index": "atributo"})
    desc["assimetria"] = numeric.skew().to_numpy()
    save_table(desc, "s1_descritivas_numericos")

    spearman = numeric.corr(method="spearman").reset_index().rename(columns={"index": "atributo"})
    spearman.to_csv(C.TAB_DIR / "s1_spearman.csv", index=False, float_format="%.3f", encoding="utf-8")

    cardinality = pd.DataFrame({"atributo": C.CATEGORICAL, "niveis": [df[c].nunique() for c in C.CATEGORICAL]})
    save_table(cardinality, "s1_cardinalidade_categoricos")


def delivery_time_tables(df, orders):
    delivered_at = orders.set_index("order_id").loc[df.index, "order_delivered_customer_date"]
    delay_days = (delivered_at.dt.normalize() - df["order_estimated_delivery_date"]).dt.days
    # Piso do tempo decorrido (nao dias de calendario), como nos numeros do relatorio
    delivery_days = (delivered_at - df["order_purchase_timestamp"]).dt.days

    late_delay = delay_days[df[C.TARGET] == 1]
    save_table(pd.DataFrame([{"n_atrasados": len(late_delay), "mediana_dias_atraso": late_delay.median(),
                              "p90_dias_atraso": late_delay.quantile(0.9),
                              "frac_atraso_ge_31_dias": (late_delay >= 31).mean()}]),
               "s1_dias_de_atraso")

    by_seller_state = (
        df.assign(dias_ate_entrega=delivery_days)
        .groupby("seller_state")
        .agg(n=(C.TARGET, "size"), taxa_atraso=(C.TARGET, "mean"),
             prazo_prometido_mediano=("promised_days", "median"), dias_ate_entrega_mediano=("dias_ate_entrega", "median"))
        .sort_values("n", ascending=False).reset_index()
    )
    save_table(by_seller_state, "s1_prazos_por_uf_vendedor")

    by_month = (
        df.groupby(df["order_purchase_timestamp"].dt.to_period("M").astype(str).rename("mes"))
        .agg(n=(C.TARGET, "size"), taxa_atraso=(C.TARGET, "mean"), prazo_prometido_mediano=("promised_days", "median"))
        .reset_index()
    )
    save_table(by_month, "s1_prazo_por_mes")


def describe_dataset(df, raw, log):
    print("\n[1] Checagem e sanidade dos dados")
    (C.TAB_DIR / "data_summary.json").write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
    for key, value in log.items():
        print(f"  {key}: {value}")
    review_score_by_lateness(df, raw["reviews"])
    late_rate_by_month(df, log["pi"])
    late_rate_by_segment(df)
    feature_descriptives(df)
    delivery_time_tables(df, raw["orders"])


def sanity_gate(df):
    print("\n[2] Gate de sanidade (notebook da disciplina)")
    X, y = df[C.FEATURES], df[C.TARGET].to_numpy()
    subset = f"{C.SUBSET_STATE} {C.SUBSET_YEAR}"
    ordinal_result, ordinal_report = run_gate(
        M.tree_preprocessor().fit_transform(X), y,
        f"Olist Brazilian E-Commerce - {subset} (d={len(C.FEATURES)}, categoricos ordinais)")
    onehot_result, onehot_report = run_gate(
        M.linear_preprocessor().fit_transform(X), y, f"Olist Brazilian E-Commerce - {subset} (log1p + one-hot)")

    (C.TAB_DIR / "s2_gate_sanidade.txt").write_text(
        f"Acurácia do classificador majoritário (nunca atrasa) = {1 - y.mean():.4f}\n\n"
        + ordinal_report + "\n" + onehot_report, encoding="utf-8")
    summary = pd.DataFrame([
        {"versao": label, "N": result["N"], "d": result["d"], "max_metrica": result["max_metric"], "aprovado": result["passed"]}
        for label, result in [(f"d={len(C.FEATURES)} ordinal", ordinal_result), ("log1p+one-hot", onehot_result)]])
    save_table(summary, "s2_gate_resumo")


def fit_naive_baseline(X_train, y_train, X_val, y_val, X_test, y_test):
    naive = M.fit(M.make_naive_logistic(), X_train, y_train)
    rows = []
    for split_name, X, y in [("validação", X_val, y_val), ("teste", X_test, y_test)]:
        p = naive.predict_proba(X)[:, 1]
        rows.append({"particao": split_name, "acuracia@0.5": float(((p > C.TAU_NAIVE) == y).mean()), **full_metrics(y, p)})
    save_table(pd.DataFrame(rows), "s2_logistica_ingenua")
    return naive


def tune_models(X_train, y_train, X_val, y_val):
    print("\n[3] Busca de hiperparâmetros (treino → PR-AUC de validação)")
    best_models, best_params, search_tables = {}, {}, []
    for name in M.GRIDS:
        start = time.perf_counter()
        table, best_params[name], best_models[name] = M.search(name, X_train, y_train, X_val, y_val)
        search_tables.append(table)
        print(f"  >> {name}: melhor {best_params[name]} ({time.perf_counter()-start:.0f}s)")
    table, best_params["LightGBM"], best_models["LightGBM"] = M.search_lgbm(X_train, y_train, X_val, y_val)
    search_tables.append(table)
    print(f"  >> LightGBM: melhor {best_params['LightGBM']}")

    save_table(pd.concat(search_tables, ignore_index=True), "s3_busca_hiperparametros")
    (C.TAB_DIR / "s3_melhores_hiperparametros.json").write_text(
        json.dumps(best_params, indent=2, default=str, ensure_ascii=False), encoding="utf-8")

    svm = best_models.pop("SVM linear")
    best_models["SVM linear + Platt"] = M.CalibratedMargin(svm, "sigmoid").fit(X_val, y_val)
    best_models["SVM linear + isotônica"] = M.CalibratedMargin(svm, "isotonic").fit(X_val, y_val)
    return best_models, best_params


def predict_all(models, naive, pi_train, X) -> dict[str, np.ndarray]:
    preds = {C.CONSTANT: np.full(len(X), pi_train), C.NAIVE: naive.predict_proba(X)[:, 1]}
    preds.update({name: M.scores(model, X) for name, model in models.items()})
    return {name: preds[name] for name in ORDER}


def test_metrics_with_ci(y_test, preds_test):
    rows = [{"modelo": name, **full_metrics(y_test, p),
             **{f"{k}@τ*": v for k, v in confusion_at(y_test, p, C.TAU_STAR).items()}}
            for name, p in preds_test.items()]
    boot = bootstrap_metrics(y_test, preds_test)
    ci = confidence_intervals(boot)
    test = pd.DataFrame(rows).merge(ci[["modelo"] + [c for c in ci.columns if c.endswith("IC95")]], on="modelo")
    save_table(test, "s4_metricas_teste")
    save_table(ci, "s4_bootstrap_ic")
    save_table(paired_differences(boot, [("LightGBM", m) for m in preds_test if m != "LightGBM"]),
               "s4_bootstrap_diferencas_vs_lightgbm")
    save_table(paired_differences(boot, [("Random Forest", "CART"), ("Random Forest", C.RIDGE)]),
               "s4_bootstrap_diferencas_vs_rf")
    save_table(paired_differences(boot, [(m, C.RIDGE) for m in preds_test if m != C.RIDGE]),
               "s4_bootstrap_diferencas_vs_ridge")
    print(test[["modelo", "PR-AUC", "PR-AUC IC95", "ROC-AUC", "Log-loss", "Brier", "C̄(τ*=0,20)", "C̄(τ=0,50)"]]
          .to_string(index=False))


def timings(models, X_train, y_train, X_test, repeats=3) -> pd.DataFrame:
    rows = []
    for name, model in models.items():
        if isinstance(model, M.CalibratedMargin):
            continue
        start = time.perf_counter()
        M.fit(clone(model), X_train, y_train)
        fit_seconds = time.perf_counter() - start
        inference_seconds = []
        for _ in range(repeats):
            start = time.perf_counter()
            M.scores(model, X_test)
            inference_seconds.append(time.perf_counter() - start)
        median_seconds = float(np.median(inference_seconds))
        rows.append({"modelo": name, "treino_s": fit_seconds, "inferencia_teste_s": median_seconds,
                     "inferencia_ms_por_1000": 1000 * median_seconds / len(X_test) * 1000})
    return pd.DataFrame(rows)


def plot_roc_pr(y, preds):
    pi = y.mean()
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, p in preds.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax_roc.plot(fpr, tpr, c=COLORS[name], lw=1.4, label=name)
        precision, recall, _ = precision_recall_curve(y, p)
        ax_pr.plot(recall, precision, c=COLORS[name], lw=1.4, label=name)
    ax_roc.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax_roc.set(xlabel="Taxa de falsos positivos", ylabel="Revocação (TPR)", title="Curva ROC (teste)")
    ax_pr.axhline(pi, ls="--", c="k", lw=0.8, label=f"aleatório (π={pi:.3f})")
    ax_pr.set(xlabel="Revocação", ylabel="Precisão", title="Curva precisão–revocação (teste)")
    ax_pr.legend(fontsize=7, loc="upper right")
    savefig(fig, "s4_roc_pr_teste")


def plot_calibration(y, preds):
    fig, (ax_cal, ax_hist) = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, p in preds.items():
        observed, predicted = calibration_curve(y, np.clip(p, 0, 1), n_bins=15, strategy="quantile")
        ax_cal.plot(predicted, observed, "o-", ms=3, c=COLORS[name], lw=1.2, label=name)
    ax_cal.plot([0, 0.6], [0, 0.6], "k--", lw=0.8)
    ax_cal.set(xlabel="Probabilidade prevista média", ylabel="Fração observada de atrasos",
               title="Diagrama de calibração (teste, 15 bins por quantil)")
    ax_cal.legend(fontsize=7)
    for name in [C.RIDGE, "CART", "Random Forest", "LightGBM", "SVM linear + Platt"]:
        ax_hist.hist(preds[name], bins=50, range=(0, 1), histtype="step", lw=1.2, color=COLORS[name], label=name, density=True)
    ax_hist.axvline(C.TAU_STAR, c="k", ls=":", label="τ* = 0,20")
    ax_hist.set_yscale("log")
    ax_hist.set(xlabel="p̂(x)", ylabel="densidade (log)", title="Distribuição de p̂ no teste")
    ax_hist.legend(fontsize=7)
    savefig(fig, "s5_calibracao_teste")


def plot_cost_vs_threshold(y, preds):
    taus = np.linspace(0.01, 0.8, 80)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name in [C.RIDGE, "CART", "SVM linear + Platt", "Random Forest", "LightGBM"]:
        ax.plot(taus, [mean_cost(y, preds[name], t) for t in taus], c=COLORS[name], label=name)
    ax.axhline(y.mean() * C.C_FN, c="#999999", ls="--", label="nunca intervir (π·C_FN)")
    ax.axvline(C.TAU_STAR, c="k", ls=":", label="τ* = 0,20")
    ax.axvline(C.TAU_NAIVE, c="k", ls="-.", lw=0.8, label="τ = 0,50")
    ax.set(xlabel="Limiar τ", ylabel="Custo médio por pedido C̄", title="Custo empírico no teste vs limiar")
    ax.legend(fontsize=7)
    savefig(fig, "s5_custo_vs_limiar")


def calibration_summary(y, preds):
    summary, by_quintile = [], []
    for name, p in preds.items():
        if name == C.CONSTANT:
            continue
        summary.append({"modelo": name, "p_medio": p.mean(), "taxa_observada": y.mean(),
                        "n_valores_distintos": len(np.unique(p))})
        quintile = pd.qcut(pd.Series(p).rank(method="first"), 5, labels=range(1, 6))
        grouped = pd.DataFrame({"p": p, "y": y, "quintil": quintile}).groupby("quintil", observed=True)
        by_quintile += [{"modelo": name, "quintil": q, "p_medio": g["p"].mean(), "taxa_observada": g["y"].mean()}
                        for q, g in grouped]
    save_table(pd.DataFrame(summary), "s5_calibracao_resumo")
    save_table(pd.DataFrame(by_quintile), "s5_calibracao_quintis")


def cost_threshold_table(preds_val, y_val, preds_test, y_test) -> pd.DataFrame:
    taus = np.round(np.arange(0.02, 0.81, 0.01), 2)
    rows = []
    for name, p_test in preds_test.items():
        if name == C.CONSTANT:
            continue
        val_costs = [mean_cost(y_val, preds_val[name], t) for t in taus]
        tau_empirical = float(taus[int(np.argmin(val_costs))])
        rows.append({"modelo": name, "τ_empírico(val)": tau_empirical,
                     "C̄ teste @0,20": mean_cost(y_test, p_test, C.TAU_STAR),
                     "C̄ teste @0,50": mean_cost(y_test, p_test, C.TAU_NAIVE),
                     "C̄ teste @τ_emp": mean_cost(y_test, p_test, tau_empirical),
                     "nunca intervir": y_test.mean() * C.C_FN, "sempre intervir": C.C_FP})
    return pd.DataFrame(rows)


def evaluate_test(models, preds_val, y_val, preds_test, y_test, X_train, y_train, X_test, with_timing):
    print("\n[4] Avaliação final no teste")
    save_table(pd.DataFrame([{"modelo": name, **full_metrics(y_val, p)} for name, p in preds_val.items()]),
               "s4_metricas_validacao")
    test_metrics_with_ci(y_test, preds_test)
    pd.DataFrame({"y": y_test, **preds_test}).to_csv(
        C.OUT_DIR / "predicoes_teste.csv", index=False, float_format="%.6f", encoding="utf-8")

    curves = {name: p for name, p in preds_test.items() if name != C.CONSTANT}
    plot_roc_pr(y_test, curves)
    plot_calibration(y_test, curves)
    plot_cost_vs_threshold(y_test, preds_test)
    calibration_summary(y_test, preds_test)

    if with_timing:
        timing = timings(models, X_train, y_train, X_test)
        save_table(timing, "s4_tempos")
        print(timing.to_string(index=False))
    save_table(cost_threshold_table(preds_val, y_val, preds_test, y_test), "s5_custo_limiares")


def features_and_target(df, order_ids):
    return df.loc[order_ids, C.FEATURES], df.loc[order_ids, C.TARGET].to_numpy()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-extras", action="store_true",
                        help="pula curvas de aprendizado, sensibilidade, viés-variância e interpretabilidade")
    parser.add_argument("--no-timing", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    utf8_console()
    seed_everything()
    for directory in (C.OUT_DIR, C.FIG_DIR, C.TAB_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    df, splits, raw, log = load_dataset()
    describe_dataset(df, raw, log)

    X_train, y_train = features_and_target(df, splits["train"])
    X_val, y_val = features_and_target(df, splits["val"])
    X_test, y_test = features_and_target(df, splits["test"])

    sanity_gate(df)
    naive = fit_naive_baseline(X_train, y_train, X_val, y_val, X_test, y_test)
    models, best_params = tune_models(X_train, y_train, X_val, y_val)

    pi_train = y_train.mean()
    preds_val = predict_all(models, naive, pi_train, X_val)
    preds_test = predict_all(models, naive, pi_train, X_test)
    evaluate_test(models, preds_val, y_val, preds_test, y_test, X_train, y_train, X_test, with_timing=not args.no_timing)

    with open(C.OUT_DIR / "modelos_pequenos.pkl", "wb") as f:  # o RF fica de fora pelo tamanho do arquivo
        pickle.dump({name: model for name, model in models.items() if name != "Random Forest"}, f)

    if not args.skip_extras:
        from . import analysis
        analysis.run_all(models, best_params, X_train, y_train, X_val, y_val, X_test, y_test)

    print(f"\nConcluído em {(time.perf_counter()-start)/60:.1f} min. Saídas em {C.OUT_DIR}")


if __name__ == "__main__":
    main()
