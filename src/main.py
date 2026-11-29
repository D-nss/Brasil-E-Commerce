from __future__ import annotations
import argparse
import json
import os
import pickle
import random
import sys
import time
os.environ.setdefault("PYTHONHASHSEED", "42")
import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve
from . import config as C
from . import models as M
from .data import load_dataset
from .evaluate import bootstrap, confusion_at, full_metrics, mean_cost, val_metrics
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

def sanity(df, splits, raw, log):
    print("\n[1] Checagem e sanidade dos dados")
    (C.TAB_DIR / "data_summary.json").write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
    for k, v in log.items():
        print(f"  {k}: {v}")

    rev = raw["reviews"].groupby("order_id")["review_score"].mean()
    r = df.join(rev, how="left")
    t1 = r.groupby(C.TARGET)["review_score"].agg(["mean", "count"]).reset_index()
    t1["situacao"] = t1[C.TARGET].map({0: "Entregue no prazo", 1: "Entregue com atraso"})
    t1["frac_nota_le_2"] = r.groupby(C.TARGET)["review_score"].apply(lambda s: (s <= 2).mean()).to_numpy()
    save_table(t1, "s1_avaliacao_por_atraso")

    ym = df["order_purchase_timestamp"].dt.to_period("M")
    monthly = df.groupby(ym)[C.TARGET].agg(["mean", "count"]).reset_index()
    monthly.columns = ["mes", "taxa_atraso", "n"]
    monthly["mes"] = monthly["mes"].astype(str)
    save_table(monthly, "s1_taxa_atraso_por_mes")
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.bar(monthly["mes"], monthly["taxa_atraso"] * 100, color="#4C72B0")
    ax.axhline(log["pi"] * 100, ls="--", c="k", lw=1, label=f"média = {log['pi']*100:.2f}%")
    ax.set_ylabel("Taxa de atraso (%)"); ax.set_xlabel("Mês da compra")
    ax.tick_params(axis="x", rotation=60); ax.legend()
    savefig(fig, "s1_taxa_atraso_por_mes")

    bins = pd.cut(df["promised_days"], [-np.inf, 19, 24, 29, np.inf], labels=["≤19", "20–24", "25–29", "≥30"])
    t = df.groupby(bins, observed=True)[C.TARGET].agg(["mean", "count"]).reset_index()
    save_table(t.rename(columns={"promised_days": "prazo", "mean": "taxa_atraso", "count": "n"}), "s1_taxa_atraso_por_prazo")

    uf = df.groupby("customer_state")[C.TARGET].agg(["mean", "count"]).sort_values("mean").reset_index()
    save_table(uf.rename(columns={"mean": "taxa_atraso", "count": "n"}), "s1_taxa_atraso_por_uf")
    q = df.groupby(pd.qcut(df["distance_km"], 4), observed=True)[C.TARGET].mean().reset_index()
    q["distance_km"] = q["distance_km"].astype(str)
    save_table(q.rename(columns={C.TARGET: "taxa_atraso"}), "s1_taxa_atraso_por_quartil_distancia")

    desc = df[C.NUMERIC].describe(percentiles=[0.5, 0.9, 0.99]).T.reset_index().rename(columns={"index": "atributo"})
    desc["assimetria"] = df[C.NUMERIC].skew().to_numpy()
    save_table(desc, "s1_descritivas_numericos")
    sp = df[C.NUMERIC].corr(method="spearman")
    sp.reset_index().rename(columns={"index": "atributo"}).to_csv(C.TAB_DIR / "s1_spearman.csv", index=False, float_format="%.3f", encoding="utf-8")
    card = pd.DataFrame({"atributo": C.CATEGORICAL, "niveis": [df[c].nunique() for c in C.CATEGORICAL]})
    save_table(card, "s1_cardinalidade_categoricos")


def gate(df, Xtr, ytr, Xva, yva, Xte, yte):
    print("\n[2] Gate de sanidade (notebook da disciplina)")
    X = df[C.FEATURES]
    y = df[C.TARGET].to_numpy()
    Xa = M.tree_preprocessor().fit_transform(X)
    res_a, txt_a = run_gate(Xa, y, "Olist Brazilian E-Commerce (d=15, categoricos ordinais)")
    Xb = M.linear_preprocessor().fit_transform(X)
    res_b, txt_b = run_gate(Xb, y, "Olist Brazilian E-Commerce (log1p + one-hot)")
    rng = np.random.default_rng(C.SEED)
    pos = np.flatnonzero(y == 1); neg = rng.choice(np.flatnonzero(y == 0), size=len(pos), replace=False)
    sel = np.sort(np.concatenate([pos, neg]))
    res_c, txt_c = run_gate(Xb[sel], y[sel], "Olist Brazilian E-Commerce (amostra balanceada 50-50, log1p + one-hot)")
    (C.TAB_DIR / "s2_gate_sanidade.txt").write_text(
        f"Acurácia do classificador majoritário (nunca atrasa) = {1 - y.mean():.4f}\n\n" + txt_a + "\n" + txt_b + "\n" + txt_c, encoding="utf-8")
    gate_tab = pd.DataFrame([
        {"versao": v, "N": r["N"], "d": r["d"], "max_metrica": r["max_metric"], "aprovado": r["passed"]}
        for v, r in [("d=15 ordinal", res_a), ("log1p+one-hot", res_b), ("balanceada 50/50", res_c)]])
    save_table(gate_tab, "s2_gate_resumo")

    naive = M.fit_pipe(M.make_naive_logistic(), Xtr, ytr)
    rows = []
    for nm, Xs, ys in [("validação", Xva, yva), ("teste", Xte, yte)]:
        p = naive.predict_proba(Xs)[:, 1]
        acc = float(((p > 0.5) == ys).mean())
        rows.append({"particao": nm, "acuracia@0.5": acc, **full_metrics(ys, p)})
    save_table(pd.DataFrame(rows), "s2_logistica_ingenua")
    return naive, {"gate_d15": res_a, "gate_onehot": res_b, "gate_balanced": res_c}

def fit_all(Xtr, ytr, Xva, yva):
    print("\n[3] Busca de hiperparâmetros (treino → PR-AUC de validação)")
    best_models, best_params, search_tables = {}, {}, []
    for name in M.GRIDS:
        t0 = time.perf_counter()
        tab, params, model = M.search(name, Xtr, ytr, Xva, yva)
        print(f"  >> {name}: melhor {params} ({time.perf_counter()-t0:.0f}s)")
        search_tables.append(tab); best_params[name] = params; best_models[name] = model
    tab, params, model = M.search_lgbm(Xtr, ytr, Xva, yva)
    print(f"  >> LightGBM: melhor {params}")
    search_tables.append(tab); best_params["LightGBM"] = params; best_models["LightGBM"] = model

    allsearch = pd.concat(search_tables, ignore_index=True)
    save_table(allsearch, "s3_busca_hiperparametros")
    (C.TAB_DIR / "s3_melhores_hiperparametros.json").write_text(json.dumps(best_params, indent=2, default=str, ensure_ascii=False), encoding="utf-8")

    svm = best_models.pop("SVM linear")
    best_models["SVM linear + Platt"] = M.CalibratedMargin(svm, "sigmoid").fit(Xva, yva)
    best_models["SVM linear + isotônica"] = M.CalibratedMargin(svm, "isotonic").fit(Xva, yva)
    return best_models, best_params, svm

def timings(models, Xtr, ytr, Xte, reps=3):
    rows = []
    for name, mdl in models.items():
        if name in ("Constante (π)",) or isinstance(mdl, M.CalibratedMargin):
            continue
        t0 = time.perf_counter(); M.fit_pipe(M.clone(mdl), Xtr, ytr); fit_s = time.perf_counter() - t0
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter(); M.scores(mdl, Xte); ts.append(time.perf_counter() - t0)
        rows.append({"modelo": name, "treino_s": fit_s, "inferencia_teste_s": float(np.median(ts)),
                     "inferencia_ms_por_1000": 1000 * float(np.median(ts)) / len(Xte) * 1000})
    return pd.DataFrame(rows)

def evaluate_test(models, naive, pi_train, Xtr, ytr, Xva, yva, Xte, yte, do_timing=True):
    print("\n[4] Avaliação final no teste")
    preds_val = {"Constante (π)": np.full(len(yva), pi_train), "Logística ingênua": naive.predict_proba(Xva)[:, 1]}
    preds = {"Constante (π)": np.full(len(yte), pi_train), "Logística ingênua": naive.predict_proba(Xte)[:, 1]}
    for name, mdl in models.items():
        preds[name] = M.scores(mdl, Xte)
        preds_val[name] = M.scores(mdl, Xva)
    preds = {k: preds[k] for k in ORDER}; preds_val = {k: preds_val[k] for k in ORDER}

    rows_val = [{"modelo": k, **full_metrics(yva, p)} for k, p in preds_val.items()]
    save_table(pd.DataFrame(rows_val), "s4_metricas_validacao")
    rows = []
    for k, p in preds.items():
        rows.append({"modelo": k, **full_metrics(yte, p), **{f"{a}@τ*": b for a, b in confusion_at(yte, p, C.TAU_STAR).items()}})
    test = pd.DataFrame(rows)
    ci, diffs = bootstrap(yte, preds, ref="LightGBM")
    test = test.merge(ci[["modelo"] + [c for c in ci.columns if c.endswith("IC95")]], on="modelo")
    save_table(test, "s4_metricas_teste")
    save_table(ci, "s4_bootstrap_ic")
    save_table(diffs, "s4_bootstrap_diferencas_vs_lightgbm")
    _, d_rf = bootstrap(yte, {k: preds[k] for k in ["Random Forest", "CART", "Logística Ridge (L2)"]}, ref="Random Forest")
    save_table(d_rf, "s4_bootstrap_diferencas_vs_rf")
    pd.DataFrame({"y": yte, **preds}).to_csv(C.OUT_DIR / "predicoes_teste.csv", index=False, float_format="%.6f", encoding="utf-8")
    print(test[["modelo", "PR-AUC", "PR-AUC IC95", "ROC-AUC", "Log-loss", "Brier", "C̄(τ*=0,20)", "C̄(τ=0,50)"]].to_string(index=False))

    plot_curves(yte, preds)
    if do_timing:
        tm = timings({k: models[k] for k in models}, Xtr, ytr, Xte)
        save_table(tm, "s4_tempos")
        print(tm.to_string(index=False))
    return preds, test

def plot_curves(y, preds):
    names = [k for k in preds if k != "Constante (π)"]
    pi = y.mean()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for k in names:
        fpr, tpr, _ = roc_curve(y, preds[k]); axes[0].plot(fpr, tpr, c=COLORS[k], lw=1.4, label=k)
        pr, rc, _ = precision_recall_curve(y, preds[k]); axes[1].plot(rc, pr, c=COLORS[k], lw=1.4, label=k)
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8); axes[0].set(xlabel="Taxa de falsos positivos", ylabel="Revocação (TPR)", title="Curva ROC (teste)")
    axes[1].axhline(pi, ls="--", c="k", lw=0.8, label=f"aleatório (π={pi:.3f})")
    axes[1].set(xlabel="Revocação", ylabel="Precisão", title="Curva precisão–revocação (teste)")
    axes[1].legend(fontsize=7, loc="upper right")
    savefig(fig, "s4_roc_pr_teste")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for k in names:
        frac, mean_p = calibration_curve(y, np.clip(preds[k], 0, 1), n_bins=15, strategy="quantile")
        axes[0].plot(mean_p, frac, "o-", ms=3, c=COLORS[k], lw=1.2, label=k)
    axes[0].plot([0, 0.6], [0, 0.6], "k--", lw=0.8)
    axes[0].set(xlabel="Probabilidade prevista média", ylabel="Fração observada de atrasos", title="Diagrama de calibração (teste, 15 bins por quantil)")
    axes[0].legend(fontsize=7)
    for k in ["Logística Ridge (L2)", "CART", "Random Forest", "LightGBM", "SVM linear + Platt"]:
        axes[1].hist(preds[k], bins=50, range=(0, 1), histtype="step", lw=1.2, color=COLORS[k], label=k, density=True)
    axes[1].axvline(C.TAU_STAR, c="k", ls=":", label="τ* = 0,20"); axes[1].set_yscale("log")
    axes[1].set(xlabel="p̂(x)", ylabel="densidade (log)", title="Distribuição de p̂ no teste"); axes[1].legend(fontsize=7)
    savefig(fig, "s5_calibracao_teste")

    taus = np.linspace(0.01, 0.8, 80)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for k in ["Logística Ridge (L2)", "CART", "SVM linear + Platt", "Random Forest", "LightGBM"]:
        ax.plot(taus, [mean_cost(y, preds[k], t) for t in taus], c=COLORS[k], label=k)
    ax.axhline(pi * C.C_FN, c="#999999", ls="--", label="nunca intervir (π·C_FN)")
    ax.axvline(C.TAU_STAR, c="k", ls=":", label="τ* = 0,20"); ax.axvline(0.5, c="k", ls="-.", lw=0.8, label="τ = 0,50")
    ax.set(xlabel="Limiar τ", ylabel="Custo médio por pedido C̄", title="Custo empírico no teste vs limiar")
    ax.legend(fontsize=7)
    savefig(fig, "s5_custo_vs_limiar")


def cost_threshold_table(preds_val, yva, preds_te, yte):
    taus = np.round(np.arange(0.02, 0.81, 0.01), 2)
    rows = []
    for k in preds_te:
        if k == "Constante (π)":
            continue
        cv = [mean_cost(yva, preds_val[k], t) for t in taus]
        t_emp = float(taus[int(np.argmin(cv))])
        rows.append({"modelo": k, "τ_empírico(val)": t_emp,
                     "C̄ teste @0,20": mean_cost(yte, preds_te[k], C.TAU_STAR),
                     "C̄ teste @0,50": mean_cost(yte, preds_te[k], 0.5),
                     "C̄ teste @τ_emp": mean_cost(yte, preds_te[k], t_emp),
                     "nunca intervir": yte.mean() * C.C_FN, "sempre intervir": C.C_FP})
    return pd.DataFrame(rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-extras", action="store_true", help="pula curvas de aprendizado, sensibilidade, viés-variância e interpretabilidade")
    ap.add_argument("--no-timing", action="store_true")
    args = ap.parse_args()

    utf8_console()
    seed_everything()
    for d in (C.OUT_DIR, C.FIG_DIR, C.TAB_DIR):
        d.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    log = {}
    df, splits, raw, log = load_dataset(log)
    sanity(df, splits, raw, log)

    X, y = df[C.FEATURES], df[C.TARGET].to_numpy()
    idx = {k: df.index.get_indexer(v) for k, v in splits.items()}
    Xtr, ytr = X.iloc[idx["train"]], y[idx["train"]]
    Xva, yva = X.iloc[idx["val"]], y[idx["val"]]
    Xte, yte = X.iloc[idx["test"]], y[idx["test"]]

    naive, gate_res = gate(df, Xtr, ytr, Xva, yva, Xte, yte)
    models, params, svm_raw = fit_all(Xtr, ytr, Xva, yva)
    preds_te, test = evaluate_test(models, naive, ytr.mean(), Xtr, ytr, Xva, yva, Xte, yte, do_timing=not args.no_timing)
    preds_va = {"Constante (π)": np.full(len(yva), ytr.mean()), "Logística ingênua": naive.predict_proba(Xva)[:, 1],
                **{k: M.scores(m, Xva) for k, m in models.items()}}
    save_table(cost_threshold_table(preds_va, yva, preds_te, yte), "s5_custo_limiares")

    with open(C.OUT_DIR / "modelos_pequenos.pkl", "wb") as f:  # RF fica de fora (tamanho)
        pickle.dump({k: v for k, v in models.items() if k != "Random Forest"}, f)

    if not args.skip_extras:
        from . import analysis
        analysis.run_all(models, params, Xtr, ytr, Xva, yva, Xte, yte)

    print(f"\nConcluído em {(time.perf_counter()-t_start)/60:.1f} min. Saídas em {C.OUT_DIR}")

if __name__ == "__main__":
    main()
