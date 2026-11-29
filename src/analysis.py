from __future__ import annotations
import time
import warnings
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import train_test_split
from . import config as C
from . import models as M
from .plotting import COLORS, save_table, savefig

LABEL = C.FEATURE_LABELS

def _sub(X, y, frac, seed=C.SEED):
    if frac >= 1:
        return X, y
    Xs, _, ys, _ = train_test_split(X, y, train_size=frac, stratify=y, random_state=seed)
    return Xs, ys

def _ap(y, p):
    return average_precision_score(y, p)

def learning_curves(params, Xtr, ytr, Xva, yva):
    print("\n[5a] Curvas de aprendizado")
    fr = [0.05, 0.1, 0.2, 0.4, 0.7, 1.0]
    makers = {
        "Logística Ridge (L2)": lambda: M.make_logistic(penalty="l2", **params["Logística Ridge (L2)"]),
        "CART": lambda: M.make_cart(**params["CART"]),
        "Random Forest": lambda: M.make_rf(n_estimators=200, **params["Random Forest"]),
        "LightGBM": lambda: M.make_lgbm(**params["LightGBM"]),
    }
    rows = []
    for name, mk in makers.items():
        for f in fr:
            Xs, ys = _sub(Xtr, ytr, f)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = M.fit_pipe(mk(), Xs, ys)
            rows.append({"modelo": name, "frac_treino": f, "n_treino": len(ys),
                         "pr_auc_treino": _ap(ys, M.scores(m, Xs)), "pr_auc_val": _ap(yva, M.scores(m, Xva))})
            print(f"  {name} n={len(ys)}: treino {rows[-1]['pr_auc_treino']:.3f} val {rows[-1]['pr_auc_val']:.3f}")
    lc = pd.DataFrame(rows)
    save_table(lc, "s4_curvas_aprendizado")
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=False)
    for ax, (name, g) in zip(axes, lc.groupby("modelo", sort=False)):
        ax.plot(g["n_treino"], g["pr_auc_treino"], "o--", c=COLORS[name], label="treino")
        ax.plot(g["n_treino"], g["pr_auc_val"], "o-", c=COLORS[name], label="validação")
        ax.set_xscale("log"); ax.set_title(name); ax.set_xlabel("Nº de pedidos de treino"); ax.legend(fontsize=8)
    axes[0].set_ylabel("PR-AUC")
    savefig(fig, "s4_curvas_aprendizado")

def cart_complexity(params, Xtr, ytr, Xva, yva):
    print("\n[5b] Complexidade da CART (profundidade)")
    rows = []
    for d in [2, 3, 4, 6, 8, 10, 12, 14, 18, 24, None]:
        for leaf in [1, params["CART"]["min_samples_leaf"]]:
            m = M.fit_pipe(M.make_cart(max_depth=d, min_samples_leaf=leaf, criterion=params["CART"]["criterion"]), Xtr, ytr)
            rows.append({"max_depth": d if d else 99, "min_samples_leaf": leaf,
                         "pr_auc_treino": _ap(ytr, M.scores(m, Xtr)), "pr_auc_val": _ap(yva, M.scores(m, Xva)),
                         "n_folhas": m.named_steps["model"].get_n_leaves()})
    t = pd.DataFrame(rows)
    save_table(t, "s4_cart_profundidade")
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for leaf, g in t.groupby("min_samples_leaf"):
        ax.plot(g["max_depth"], g["pr_auc_treino"], "o--", label=f"treino (folha ≥ {leaf})")
        ax.plot(g["max_depth"], g["pr_auc_val"], "o-", label=f"validação (folha ≥ {leaf})")
    ax.set(xlabel="Profundidade máxima (99 = sem limite)", ylabel="PR-AUC", title="CART: viés → variância com a profundidade")
    ax.legend(fontsize=7)
    savefig(fig, "s4_cart_profundidade")

def ensemble_sensitivity(params, Xtr, ytr, Xva, yva):
    print("\n[5c] Sensibilidade: RF (M, profundidade) e LightGBM (M, η, profundidade)")
    prep = M.tree_preprocessor().fit(Xtr)
    Ztr, Zva = prep.transform(Xtr), prep.transform(Xva)

    rfp = params["Random Forest"]
    rf = M.make_rf(n_estimators=1, **rfp).named_steps["model"].set_params(warm_start=True)
    rows = []
    for m in [1, 2, 5, 10, 25, 50, 100, 200, 400]:
        rf.set_params(n_estimators=m).fit(Ztr, ytr)
        rows.append({"M": m, "pr_auc_val": _ap(yva, rf.predict_proba(Zva)[:, 1]),
                     "brier_val": brier_score_loss(yva, rf.predict_proba(Zva)[:, 1])})
    rf_m = pd.DataFrame(rows); save_table(rf_m, "s4_rf_vs_M")
    rows = []
    for d in [4, 8, 12, 16, 20, None]:
        r = M.make_rf(n_estimators=200, max_depth=d, **rfp).named_steps["model"].fit(Ztr, ytr)
        rows.append({"max_depth": d if d else 99, "pr_auc_treino": _ap(ytr, r.predict_proba(Ztr)[:, 1]),
                     "pr_auc_val": _ap(yva, r.predict_proba(Zva)[:, 1])})
    rf_d = pd.DataFrame(rows); save_table(rf_d, "s4_rf_vs_profundidade")

    lp = {k: v for k, v in params["LightGBM"].items() if k not in ("n_estimators", "learning_rate")}
    traj = {}
    for eta in [0.01, 0.03, 0.1, 0.3]:
        n = 3000 if eta <= 0.03 else 1500
        clf = M.make_lgbm(n_estimators=n, learning_rate=eta, **lp).named_steps["model"]
        clf.fit(Ztr, ytr, eval_set=[(Ztr, ytr), (Zva, yva)], eval_names=["treino", "val"],
                eval_metric="average_precision", categorical_feature=M.CAT_IDX_TREE)
        ev = clf.evals_result_
        traj[eta] = (np.array(ev["treino"]["average_precision"]), np.array(ev["val"]["average_precision"]),
                     np.array(ev["val"]["binary_logloss"]))
        print(f"  LightGBM η={eta}: PR-AUC val máx {traj[eta][1].max():.4f} em M={traj[eta][1].argmax()+1}, final {traj[eta][1][-1]:.4f}")
    lg_rows = [{"eta": e, "M_otimo": int(v[1].argmax() + 1), "pr_auc_val_max": float(v[1].max()),
                "pr_auc_val_final": float(v[1][-1]), "M_final": len(v[1]), "pr_auc_treino_final": float(v[0][-1]),
                "logloss_val_min": float(v[2].min()), "logloss_val_final": float(v[2][-1])} for e, v in traj.items()]
    save_table(pd.DataFrame(lg_rows), "s4_lgbm_vs_M_eta")
    rows = []
    for depth in [1, 2, 3, 4, 6, 8, -1]:
        nl = min(2 ** depth, params["LightGBM"]["num_leaves"]) if depth > 0 else params["LightGBM"]["num_leaves"]
        p2 = {**lp, "num_leaves": max(nl, 2), "max_depth": depth}
        clf = M.make_lgbm(n_estimators=3000, learning_rate=params["LightGBM"]["learning_rate"], **p2).named_steps["model"]
        clf.set_params(metric="average_precision")
        clf.fit(Ztr, ytr, eval_set=[(Zva, yva)], eval_metric="average_precision", categorical_feature=M.CAT_IDX_TREE,
                callbacks=[lgb.early_stopping(150, verbose=False)])
        it = clf.best_iteration_
        rows.append({"max_depth": depth, "num_leaves": p2["num_leaves"], "M_otimo": it,
                     "pr_auc_val": _ap(yva, clf.predict_proba(Zva, num_iteration=it)[:, 1])})
    lg_d = pd.DataFrame(rows); save_table(lg_d, "s4_lgbm_vs_profundidade")

    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    axes[0].plot(rf_m["M"], rf_m["pr_auc_val"], "o-", c=COLORS["Random Forest"])
    axes[0].set(xscale="log", xlabel="Nº de árvores M", ylabel="PR-AUC validação", title="Random Forest: PR-AUC vs M")
    for e, (tr, va, _) in traj.items():
        x = np.arange(1, len(va) + 1)
        l, = axes[1].plot(x, va, label=f"η={e} (val)")
        axes[1].plot(x, tr, ls=":", c=l.get_color(), lw=0.8)
    axes[1].set(xscale="log", xlabel="Nº de iterações M", ylabel="PR-AUC", title="LightGBM: val (—) e treino (···) vs M")
    axes[1].legend(fontsize=7)
    axes[2].plot(rf_d["max_depth"], rf_d["pr_auc_val"], "o-", c=COLORS["Random Forest"], label="RF (val)")
    axes[2].plot(rf_d["max_depth"], rf_d["pr_auc_treino"], "o--", c=COLORS["Random Forest"], label="RF (treino)")
    dd = lg_d.assign(max_depth=lg_d["max_depth"].replace(-1, 99))
    axes[2].plot(dd["max_depth"], dd["pr_auc_val"], "s-", c=COLORS["LightGBM"], label="LightGBM (val, M ótimo)")
    axes[2].set(xlabel="Profundidade máxima (99 = sem limite)", ylabel="PR-AUC", title="Sensibilidade à profundidade")
    axes[2].legend(fontsize=7)
    savefig(fig, "s4_sensibilidade_ensembles")

def bias_variance(params, Xtr, ytr, Xva, yva, B=20):
    """Ajusta cada modelo em B reamostras bootstrap do treino e prevê na validação.
    Brier esperado = E_x[(p̄(x) − y)²] (viés² + ruído)  +  E_x[Var_b p̂_b(x)] (variância)."""
    print(f"\n[5d] Decomposição viés–variância (B={B} bootstraps do treino, avaliado na validação)")
    rfp = params["Random Forest"]
    makers = {
        "Logística Ridge (L2)": lambda: M.make_logistic(penalty="l2", **params["Logística Ridge (L2)"]),
        "CART (sem poda)": lambda: M.make_cart(max_depth=None, min_samples_leaf=rfp["min_samples_leaf"]),
        "CART (ajustada)": lambda: M.make_cart(**params["CART"]),
        "Random Forest": lambda: M.make_rf(n_estimators=200, **rfp),
        "LightGBM": lambda: M.make_lgbm(**params["LightGBM"]),
    }
    rng = np.random.default_rng(C.SEED)
    boots = [rng.integers(0, len(ytr), len(ytr)) for _ in range(B)]
    rows, tree0, tree1 = [], [], []
    for name, mk in makers.items():
        t0 = time.perf_counter()
        P = np.empty((B, len(yva)))
        for b, ix in enumerate(boots):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = M.fit_pipe(mk(), Xtr.iloc[ix], ytr[ix])
            P[b] = M.scores(m, Xva)
            if name == "Random Forest":
                Z = m.named_steps["prep"].transform(Xva)
                ests = m.named_steps["model"].estimators_
                tree0.append(ests[0].predict_proba(Z)[:, 1]); tree1.append(ests[1].predict_proba(Z)[:, 1])
        pbar = P.mean(0)
        var = P.var(0, ddof=1).mean()
        bias2_noise = np.mean((pbar - yva) ** 2)
        rows.append({"modelo": name, "brier_medio_individual": np.mean((P - yva) ** 2),
                     "vies2_mais_ruido": bias2_noise, "variancia": var,
                     "pr_auc_media_individual": np.mean([_ap(yva, p) for p in P]),
                     "pr_auc_do_p_medio": _ap(yva, pbar),
                     "dp_pr_auc_entre_bootstraps": np.std([_ap(yva, p) for p in P], ddof=1),
                     "tempo_s": time.perf_counter() - t0})
        print(f"  {name}: viés²+ruído={bias2_noise:.5f} variância={var:.6f} ({rows[-1]['tempo_s']:.0f}s)")
    bv = pd.DataFrame(rows)
    T0, T1 = np.array(tree0), np.array(tree1)
    sigma2 = 0.5 * (T0.var(0, ddof=1).mean() + T1.var(0, ddof=1).mean())
    cov01 = np.mean([np.cov(T0[:, i], T1[:, i])[0, 1] for i in range(T0.shape[1])])
    Mtrees = 200
    var_rf = float(bv.loc[bv["modelo"] == "Random Forest", "variancia"].iloc[0])
    rho_formula = (var_rf - sigma2 / Mtrees) / (sigma2 * (1 - 1 / Mtrees))
    extra = pd.DataFrame([{"sigma2_arvore_individual_RF": sigma2, "cov_entre_duas_arvores": cov01,
                           "rho_direto(cov/σ²)": cov01 / sigma2, "rho_pela_formula": rho_formula,
                           "var_RF_observada": var_rf, "var_RF_prevista(ρσ²+(1−ρ)σ²/M)": (cov01 / sigma2) * sigma2 + (1 - cov01 / sigma2) * sigma2 / Mtrees,
                           "M": Mtrees}])
    save_table(bv, "s4_vies_variancia")
    save_table(extra, "s4_rf_correlacao_arvores")
    print(extra.T.to_string())

    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = np.arange(len(bv))
    ax.bar(x, bv["vies2_mais_ruido"], color="#4C72B0", label="viés² + ruído  E[(p̄−y)²]")
    ax.bar(x, bv["variancia"], bottom=bv["vies2_mais_ruido"], color="#DD8452", label="variância  E[Var_b p̂]")
    ax.set_xticks(x, bv["modelo"], rotation=20, fontsize=8)
    lo = bv["vies2_mais_ruido"].min() * 0.97
    ax.set_ylim(lo, (bv["vies2_mais_ruido"] + bv["variancia"]).max() * 1.01)
    ax.set(ylabel="Brier (validação)", title=f"Decomposição do erro quadrático (B={B} bootstraps)")
    ax.legend(fontsize=8)
    savefig(fig, "s4_vies_variancia")

def importances(models, Xte, yte):
    print("\n[5e] Importâncias: MDI/ganho vs permutação (teste, PR-AUC)")
    rows = []
    rf, lg = models["Random Forest"], models["LightGBM"]
    names = list(rf.named_steps["prep"].get_feature_names_out())
    mdi = pd.Series(rf.named_steps["model"].feature_importances_, index=names)
    gain = pd.Series(lg.named_steps["model"].booster_.feature_importance("gain"), index=names)
    gain = gain / gain.sum()
    perm = {}
    for nm, mdl in [("Random Forest", rf), ("LightGBM", lg), ("Logística Ridge (L2)", models["Logística Ridge (L2)"])]:
        r = permutation_importance(mdl, Xte, yte, scoring="average_precision", n_repeats=5, random_state=C.SEED, n_jobs=1)
        perm[nm] = pd.DataFrame({"media": r.importances_mean, "dp": r.importances_std}, index=Xte.columns)
    for f in names:
        rows.append({"atributo": f, "rotulo": LABEL[f], "RF_MDI": mdi[f], "LGBM_ganho": gain[f],
                     "RF_perm_ΔPR-AUC": perm["Random Forest"].loc[f, "media"], "RF_perm_dp": perm["Random Forest"].loc[f, "dp"],
                     "LGBM_perm_ΔPR-AUC": perm["LightGBM"].loc[f, "media"], "LGBM_perm_dp": perm["LightGBM"].loc[f, "dp"],
                     "LR_perm_ΔPR-AUC": perm["Logística Ridge (L2)"].loc[f, "media"]})
    imp = pd.DataFrame(rows).sort_values("LGBM_perm_ΔPR-AUC", ascending=False)
    imp["rank_RF_MDI"] = imp["RF_MDI"].rank(ascending=False).astype(int)
    imp["rank_LGBM_perm"] = imp["LGBM_perm_ΔPR-AUC"].rank(ascending=False).astype(int)
    save_table(imp, "s5_importancias")
    print(imp[["rotulo", "RF_MDI", "RF_perm_ΔPR-AUC", "LGBM_ganho", "LGBM_perm_ΔPR-AUC", "LR_perm_ΔPR-AUC"]].to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    o = imp.iloc[::-1]
    yy = np.arange(len(o))
    axes[0].barh(yy - 0.2, o["RF_MDI"], 0.4, label="RF — MDI (impureza)", color="#8FBF9F")
    axes[0].barh(yy + 0.2, o["LGBM_ganho"], 0.4, label="LightGBM — ganho", color="#F0B27A")
    axes[0].set_yticks(yy, o["rotulo"]); axes[0].set_xlabel("Importância normalizada"); axes[0].legend(fontsize=8)
    axes[0].set_title("Importância por impureza (treino)")
    axes[1].barh(yy - 0.2, o["RF_perm_ΔPR-AUC"], 0.4, xerr=o["RF_perm_dp"], label="RF", color=COLORS["Random Forest"])
    axes[1].barh(yy + 0.2, o["LGBM_perm_ΔPR-AUC"], 0.4, xerr=o["LGBM_perm_dp"], label="LightGBM", color=COLORS["LightGBM"])
    axes[1].set_xlabel("Queda da PR-AUC no teste ao permutar (MDA)"); axes[1].legend(fontsize=8)
    axes[1].set_title("Importância por permutação (teste)")
    savefig(fig, "s5_importancias_mdi_vs_permutacao")
    return imp


def _pd_curve(model, X, feat, grid):
    out = []
    Xc = X.copy()
    for v in grid:
        Xc[feat] = v
        out.append(M.scores(model, Xc).mean())
    return np.array(out)


def partial_dependence(models, imp, Xtr, Xte):
    print("\n[5f] Dependência parcial (top-2 por permutação) e comparação com a logística")
    top = list(imp["atributo"].head(2))
    feats = top + [f for f in ["promised_days", "distance_km"] if f not in top]
    sample = Xte.sample(n=min(3000, len(Xte)), random_state=C.SEED)
    lr = models["Logística Ridge (L2)"]
    rows = []
    fig, axes = plt.subplots(1, len(feats), figsize=(4.6 * len(feats), 3.8))
    for ax, f in zip(axes, feats):
        if f in C.CATEGORICAL:
            vc = Xtr[f].value_counts()
            grid = list(vc.index[:15])
        else:
            grid = np.unique(np.quantile(Xtr[f], np.linspace(0.01, 0.99, 30)))
        curves = {k: _pd_curve(models[k], sample, f, grid) for k in ["LightGBM", "Random Forest", "Logística Ridge (L2)"]}
        for k, cv in curves.items():
            for g, v in zip(grid, cv):
                rows.append({"atributo": f, "valor": g, "modelo": k, "p_media": v})
        if f in C.CATEGORICAL:
            order = np.argsort(curves["LightGBM"])
            xs = np.arange(len(grid))
            for k, cv in curves.items():
                ax.plot(xs, cv[order], "o-", ms=3, c=COLORS[k], label=k)
            ax.set_xticks(xs, [str(grid[i]) for i in order], rotation=60, fontsize=7)
        else:
            for k, cv in curves.items():
                ax.plot(grid, cv, c=COLORS[k], label=k)
            if f in C.NUM_SKEWED:
                ax.set_xscale("log")
        ax.set(title=f"PDP: {LABEL[f]}", ylabel="p̂ médio de atraso")
    axes[0].legend(fontsize=7)
    savefig(fig, "s5_pdp")
    save_table(pd.DataFrame(rows), "s5_pdp")
    return feats

def logistic_coefficients(models):
    rows = []
    for nm in ["Logística Ridge (L2)", "Logística Lasso (L1)"]:
        pipe = models[nm]
        names = pipe.named_steps["prep"].get_feature_names_out()
        coef = pipe.named_steps["model"].coef_.ravel()
        for n, c in zip(names, coef):
            rows.append({"modelo": nm, "coluna": n, "beta": c, "odds_ratio_por_dp": np.exp(c)})
    t = pd.DataFrame(rows)
    save_table(t, "s5_coeficientes_logistica")
    nz = t[t["modelo"] == "Logística Lasso (L1)"]
    num = t[t["coluna"].isin(C.NUMERIC)].pivot(index="coluna", columns="modelo", values="beta").reset_index()
    save_table(num, "s5_coeficientes_numericos")
    print(f"  Lasso: {int((nz['beta'].abs() < 1e-10).sum())} de {len(nz)} coeficientes zerados")
    print(num.to_string(index=False))

def run_all(models, params, Xtr, ytr, Xva, yva, Xte, yte):
    t0 = time.perf_counter()
    logistic_coefficients(models)
    imp = importances(models, Xte, yte)
    partial_dependence(models, imp, Xtr, Xte)
    learning_curves(params, Xtr, ytr, Xva, yva)
    cart_complexity(params, Xtr, ytr, Xva, yva)
    ensemble_sensitivity(params, Xtr, ytr, Xva, yva)
    bias_variance(params, Xtr, ytr, Xva, yva)
    print(f"  análises extras: {(time.perf_counter()-t0)/60:.1f} min")
