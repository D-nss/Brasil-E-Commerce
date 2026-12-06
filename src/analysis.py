import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score as pr_auc
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split

from . import config as C
from . import models as M
from .plotting import COLORS, save_table, savefig

RF_TREES = 200  # menos que as 300 do modelo final, para as analises rodarem rapido
NO_DEPTH_LIMIT = 99  # substitui None para tabelas e eixos continuarem numericos


def _fit_quietly(pipe, X, y):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return M.fit(pipe, X, y)


def _stratified_subsample(X, y, frac, seed=C.SEED):
    if frac >= 1:
        return X, y
    X_sub, _, y_sub, _ = train_test_split(X, y, train_size=frac, stratify=y, random_state=seed)
    return X_sub, y_sub


def learning_curves(params, X_train, y_train, X_val, y_val):
    print("\n[5a] Curvas de aprendizado")
    makers = {
        C.RIDGE: lambda: M.make_logistic(penalty="l2", **params[C.RIDGE]),
        "CART": lambda: M.make_cart(**params["CART"]),
        "Random Forest": lambda: M.make_rf(n_estimators=RF_TREES, **params["Random Forest"]),
        "LightGBM": lambda: M.make_lgbm(**params["LightGBM"]),
    }
    rows = []
    for name, make_model in makers.items():
        for frac in [0.05, 0.1, 0.2, 0.4, 0.7, 1.0]:
            X_sub, y_sub = _stratified_subsample(X_train, y_train, frac)
            model = _fit_quietly(make_model(), X_sub, y_sub)
            row = {"modelo": name, "frac_treino": frac, "n_treino": len(y_sub),
                   "pr_auc_treino": pr_auc(y_sub, M.scores(model, X_sub)), "pr_auc_val": pr_auc(y_val, M.scores(model, X_val))}
            rows.append(row)
            print(f"  {name} n={len(y_sub)}: treino {row['pr_auc_treino']:.3f} val {row['pr_auc_val']:.3f}")
    curves = pd.DataFrame(rows)
    save_table(curves, "s4_curvas_aprendizado")

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    for ax, (name, curve) in zip(axes, curves.groupby("modelo", sort=False)):
        ax.plot(curve["n_treino"], curve["pr_auc_treino"], "o--", c=COLORS[name], label="treino")
        ax.plot(curve["n_treino"], curve["pr_auc_val"], "o-", c=COLORS[name], label="validação")
        ax.set_xscale("log")
        ax.set_title(name)
        ax.set_xlabel("Nº de pedidos de treino")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("PR-AUC")
    savefig(fig, "s4_curvas_aprendizado")


def cart_complexity(params, X_train, y_train, X_val, y_val):
    print("\n[5b] Complexidade da CART (profundidade)")
    best = params["CART"]
    rows = []
    for depth in [2, 3, 4, 6, 8, 10, 12, 14, 18, 24, None]:
        for min_leaf in [1, best["min_samples_leaf"]]:
            model = M.fit(M.make_cart(max_depth=depth, min_samples_leaf=min_leaf, criterion=best["criterion"]), X_train, y_train)
            rows.append({"max_depth": depth or NO_DEPTH_LIMIT, "min_samples_leaf": min_leaf,
                         "pr_auc_treino": pr_auc(y_train, M.scores(model, X_train)),
                         "pr_auc_val": pr_auc(y_val, M.scores(model, X_val)),
                         "n_folhas": model.named_steps["model"].get_n_leaves()})
    table = pd.DataFrame(rows)
    save_table(table, "s4_cart_profundidade")

    fig, ax = plt.subplots(figsize=(6, 3.8))
    for min_leaf, curve in table.groupby("min_samples_leaf"):
        ax.plot(curve["max_depth"], curve["pr_auc_treino"], "o--", label=f"treino (folha ≥ {min_leaf})")
        ax.plot(curve["max_depth"], curve["pr_auc_val"], "o-", label=f"validação (folha ≥ {min_leaf})")
    ax.set(xlabel="Profundidade máxima (99 = sem limite)", ylabel="PR-AUC", title="CART: viés → variância com a profundidade")
    ax.legend(fontsize=7)
    savefig(fig, "s4_cart_profundidade")


def _rf_vs_n_trees(rf_params, Z_train, y_train, Z_val, y_val) -> pd.DataFrame:
    # warm_start reaproveita as arvores ja treinadas em vez de recomecar do zero
    rf = M.rf_classifier(n_estimators=1, **rf_params).set_params(warm_start=True)
    rows = []
    for n_trees in [1, 2, 5, 10, 25, 50, 100, 200, 400]:
        p_val = rf.set_params(n_estimators=n_trees).fit(Z_train, y_train).predict_proba(Z_val)[:, 1]
        rows.append({"M": n_trees, "pr_auc_val": pr_auc(y_val, p_val), "brier_val": brier_score_loss(y_val, p_val)})
    return pd.DataFrame(rows)


def _rf_vs_depth(rf_params, Z_train, y_train, Z_val, y_val) -> pd.DataFrame:
    rows = []
    for depth in [4, 8, 12, 16, 20, None]:
        rf = M.rf_classifier(n_estimators=RF_TREES, max_depth=depth, **rf_params).fit(Z_train, y_train)
        rows.append({"max_depth": depth or NO_DEPTH_LIMIT, "pr_auc_treino": pr_auc(y_train, rf.predict_proba(Z_train)[:, 1]),
                     "pr_auc_val": pr_auc(y_val, rf.predict_proba(Z_val)[:, 1])})
    return pd.DataFrame(rows)


def _lgbm_trajectories_by_eta(tree_params, Z_train, y_train, Z_val, y_val) -> dict:
    trajectories = {}
    for eta in [0.01, 0.03, 0.1, 0.3]:
        clf = M.lgbm_classifier(n_estimators=3000 if eta <= 0.03 else 1500, learning_rate=eta, **tree_params)
        clf.fit(Z_train, y_train, eval_set=[(Z_train, y_train), (Z_val, y_val)], eval_names=["treino", "val"],
                eval_metric="average_precision", categorical_feature=M.TREE_CATEGORICAL_IDX)
        history = clf.evals_result_
        train_ap = np.array(history["treino"]["average_precision"])
        val_ap = np.array(history["val"]["average_precision"])
        val_logloss = np.array(history["val"]["binary_logloss"])
        trajectories[eta] = (train_ap, val_ap, val_logloss)
        print(f"  LightGBM η={eta}: PR-AUC val máx {val_ap.max():.4f} em M={val_ap.argmax()+1}, final {val_ap[-1]:.4f}")
    return trajectories


def _lgbm_eta_summary(trajectories) -> pd.DataFrame:
    return pd.DataFrame([
        {"eta": eta, "M_otimo": int(val_ap.argmax() + 1), "pr_auc_val_max": float(val_ap.max()),
         "pr_auc_val_final": float(val_ap[-1]), "M_final": len(val_ap), "pr_auc_treino_final": float(train_ap[-1]),
         "logloss_val_min": float(val_logloss.min()), "logloss_val_final": float(val_logloss[-1])}
        for eta, (train_ap, val_ap, val_logloss) in trajectories.items()])


def _lgbm_vs_depth(lgbm_params, Z_train, y_train, Z_val, y_val) -> pd.DataFrame:
    rows = []
    for depth in [1, 2, 3, 4, 6, 8, -1]:
        # uma arvore de profundidade d tem no maximo 2^d folhas
        num_leaves = min(2 ** depth, lgbm_params["num_leaves"]) if depth > 0 else lgbm_params["num_leaves"]
        clf, best_m = M.fit_lgbm_early_stopping(
            {"learning_rate": lgbm_params["learning_rate"], "min_child_samples": lgbm_params["min_child_samples"],
             "num_leaves": num_leaves, "max_depth": depth},
            Z_train, y_train, Z_val, y_val)
        rows.append({"max_depth": depth, "num_leaves": num_leaves, "M_otimo": best_m,
                     "pr_auc_val": pr_auc(y_val, clf.predict_proba(Z_val, num_iteration=best_m)[:, 1])})
    return pd.DataFrame(rows)


def ensemble_sensitivity(params, X_train, y_train, X_val, y_val):
    print("\n[5c] Sensibilidade: RF (M, profundidade) e LightGBM (M, η, profundidade)")
    prep = M.tree_preprocessor().fit(X_train)
    Z_train, Z_val = prep.transform(X_train), prep.transform(X_val)
    train_val = (Z_train, y_train, Z_val, y_val)
    lgbm_params = params["LightGBM"]

    rf_by_trees = _rf_vs_n_trees(params["Random Forest"], *train_val)
    save_table(rf_by_trees, "s4_rf_vs_M")
    rf_by_depth = _rf_vs_depth(params["Random Forest"], *train_val)
    save_table(rf_by_depth, "s4_rf_vs_profundidade")
    trajectories = _lgbm_trajectories_by_eta(
        {"num_leaves": lgbm_params["num_leaves"], "min_child_samples": lgbm_params["min_child_samples"]}, *train_val)
    save_table(_lgbm_eta_summary(trajectories), "s4_lgbm_vs_M_eta")
    lgbm_by_depth = _lgbm_vs_depth(lgbm_params, *train_val)
    save_table(lgbm_by_depth, "s4_lgbm_vs_profundidade")

    fig, (ax_rf, ax_eta, ax_depth) = plt.subplots(1, 3, figsize=(15, 3.8))
    ax_rf.plot(rf_by_trees["M"], rf_by_trees["pr_auc_val"], "o-", c=COLORS["Random Forest"])
    ax_rf.set(xscale="log", xlabel="Nº de árvores M", ylabel="PR-AUC validação", title="Random Forest: PR-AUC vs M")
    for eta, (train_ap, val_ap, _) in trajectories.items():
        iterations = np.arange(1, len(val_ap) + 1)
        line, = ax_eta.plot(iterations, val_ap, label=f"η={eta} (val)")
        ax_eta.plot(iterations, train_ap, ls=":", c=line.get_color(), lw=0.8)
    ax_eta.set(xscale="log", xlabel="Nº de iterações M", ylabel="PR-AUC", title="LightGBM: val (—) e treino (···) vs M")
    ax_eta.legend(fontsize=7)
    ax_depth.plot(rf_by_depth["max_depth"], rf_by_depth["pr_auc_val"], "o-", c=COLORS["Random Forest"], label="RF (val)")
    ax_depth.plot(rf_by_depth["max_depth"], rf_by_depth["pr_auc_treino"], "o--", c=COLORS["Random Forest"], label="RF (treino)")
    ax_depth.plot(lgbm_by_depth["max_depth"].replace(-1, NO_DEPTH_LIMIT), lgbm_by_depth["pr_auc_val"], "s-",
                  c=COLORS["LightGBM"], label="LightGBM (val, M ótimo)")
    ax_depth.set(xlabel="Profundidade máxima (99 = sem limite)", ylabel="PR-AUC", title="Sensibilidade à profundidade")
    ax_depth.legend(fontsize=7)
    savefig(fig, "s4_sensibilidade_ensembles")


def _rf_tree_correlation(first_tree, second_tree, rf_variance) -> pd.DataFrame:
    # Var(RF) = rho*sigma2 + (1 - rho)*sigma2/M
    sigma2 = 0.5 * (first_tree.var(0, ddof=1).mean() + second_tree.var(0, ddof=1).mean())
    cov = np.mean([np.cov(first_tree[:, i], second_tree[:, i])[0, 1] for i in range(first_tree.shape[1])])
    rho = cov / sigma2
    rho_from_variance = (rf_variance - sigma2 / RF_TREES) / (sigma2 * (1 - 1 / RF_TREES))
    return pd.DataFrame([{"sigma2_arvore_individual_RF": sigma2, "cov_entre_duas_arvores": cov,
                          "rho_direto(cov/σ²)": rho, "rho_pela_formula": rho_from_variance,
                          "var_RF_observada": rf_variance,
                          "var_RF_prevista(ρσ²+(1−ρ)σ²/M)": rho * sigma2 + (1 - rho) * sigma2 / RF_TREES,
                          "M": RF_TREES}])


def bias_variance(params, X_train, y_train, X_val, y_val, n_boot=20):
    # Brier esperado = E[(p_medio - y)^2] (vies^2 + ruido) + E[Var_b p_b] (variancia)
    print(f"\n[5d] Decomposição viés–variância (B={n_boot} bootstraps do treino, avaliado na validação)")
    rf_params = params["Random Forest"]
    makers = {
        C.RIDGE: lambda: M.make_logistic(penalty="l2", **params[C.RIDGE]),
        # mesma folha minima das arvores do RF, para a comparacao com uma arvore isolada ser justa
        "CART (sem poda)": lambda: M.make_cart(max_depth=None, min_samples_leaf=rf_params["min_samples_leaf"]),
        "CART (ajustada)": lambda: M.make_cart(**params["CART"]),
        "Random Forest": lambda: M.make_rf(n_estimators=RF_TREES, **rf_params),
        "LightGBM": lambda: M.make_lgbm(**params["LightGBM"]),
    }
    rng = np.random.default_rng(C.SEED)
    boot_rows = [rng.integers(0, len(y_train), len(y_train)) for _ in range(n_boot)]
    rows, first_tree, second_tree = [], [], []
    for name, make_model in makers.items():
        start = time.perf_counter()
        preds = np.empty((n_boot, len(y_val)))
        for b, idx in enumerate(boot_rows):
            model = _fit_quietly(make_model(), X_train.iloc[idx], y_train[idx])
            preds[b] = M.scores(model, X_val)
            if name == "Random Forest":
                Z_val = model.named_steps["prep"].transform(X_val)
                trees = model.named_steps["model"].estimators_
                first_tree.append(trees[0].predict_proba(Z_val)[:, 1])
                second_tree.append(trees[1].predict_proba(Z_val)[:, 1])
        mean_pred = preds.mean(0)
        variance = preds.var(0, ddof=1).mean()
        bias2_noise = np.mean((mean_pred - y_val) ** 2)
        pr_aucs = [pr_auc(y_val, p) for p in preds]
        rows.append({"modelo": name, "brier_medio_individual": np.mean((preds - y_val) ** 2),
                     "vies2_mais_ruido": bias2_noise, "variancia": variance,
                     "pr_auc_media_individual": np.mean(pr_aucs),
                     "pr_auc_do_p_medio": pr_auc(y_val, mean_pred),
                     "dp_pr_auc_entre_bootstraps": np.std(pr_aucs, ddof=1),
                     "tempo_s": time.perf_counter() - start})
        print(f"  {name}: viés²+ruído={bias2_noise:.5f} variância={variance:.6f} ({rows[-1]['tempo_s']:.0f}s)")
    decomposition = pd.DataFrame(rows)
    rf_variance = float(decomposition.loc[decomposition["modelo"] == "Random Forest", "variancia"].iloc[0])
    tree_correlation = _rf_tree_correlation(np.array(first_tree), np.array(second_tree), rf_variance)
    save_table(decomposition, "s4_vies_variancia")
    save_table(tree_correlation, "s4_rf_correlacao_arvores")
    print(tree_correlation.T.to_string())

    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = np.arange(len(decomposition))
    bias2 = decomposition["vies2_mais_ruido"]
    ax.bar(x, bias2, color="#4C72B0", label="viés² + ruído  E[(p̄−y)²]")
    ax.bar(x, decomposition["variancia"], bottom=bias2, color="#DD8452", label="variância  E[Var_b p̂]")
    ax.set_xticks(x, decomposition["modelo"], rotation=20, fontsize=8)
    ax.set_ylim(bias2.min() * 0.97, (bias2 + decomposition["variancia"]).max() * 1.01)
    ax.set(ylabel="Brier (validação)", title=f"Decomposição do erro quadrático (B={n_boot} bootstraps)")
    ax.legend(fontsize=8)
    savefig(fig, "s4_vies_variancia")


def importances(models, X_test, y_test) -> pd.DataFrame:
    print("\n[5e] Importâncias: MDI/ganho vs permutação (teste, PR-AUC)")
    rf, lgbm = models["Random Forest"], models["LightGBM"]
    features = list(rf.named_steps["prep"].get_feature_names_out())
    rf_mdi = pd.Series(rf.named_steps["model"].feature_importances_, index=features)
    lgbm_gain = pd.Series(lgbm.named_steps["model"].booster_.feature_importance("gain"), index=features)
    lgbm_gain = lgbm_gain / lgbm_gain.sum()

    permutation = {}
    for name, model in [("Random Forest", rf), ("LightGBM", lgbm), (C.RIDGE, models[C.RIDGE])]:
        result = permutation_importance(model, X_test, y_test, scoring="average_precision", n_repeats=5,
                                        random_state=C.SEED, n_jobs=1)
        permutation[name] = pd.DataFrame({"media": result.importances_mean, "dp": result.importances_std}, index=X_test.columns)
    rf_perm, lgbm_perm, ridge_perm = permutation["Random Forest"], permutation["LightGBM"], permutation[C.RIDGE]

    table = pd.DataFrame([
        {"atributo": f, "rotulo": C.FEATURE_LABELS[f], "RF_MDI": rf_mdi[f], "LGBM_ganho": lgbm_gain[f],
         "RF_perm_ΔPR-AUC": rf_perm.loc[f, "media"], "RF_perm_dp": rf_perm.loc[f, "dp"],
         "LGBM_perm_ΔPR-AUC": lgbm_perm.loc[f, "media"], "LGBM_perm_dp": lgbm_perm.loc[f, "dp"],
         "LR_perm_ΔPR-AUC": ridge_perm.loc[f, "media"]}
        for f in features]).sort_values("LGBM_perm_ΔPR-AUC", ascending=False)
    table["rank_RF_MDI"] = table["RF_MDI"].rank(ascending=False).astype(int)
    table["rank_LGBM_perm"] = table["LGBM_perm_ΔPR-AUC"].rank(ascending=False).astype(int)
    save_table(table, "s5_importancias")
    print(table[["rotulo", "RF_MDI", "RF_perm_ΔPR-AUC", "LGBM_ganho", "LGBM_perm_ΔPR-AUC", "LR_perm_ΔPR-AUC"]].to_string(index=False))

    fig, (ax_mdi, ax_perm) = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    bottom_up = table.iloc[::-1]
    y_pos = np.arange(len(bottom_up))
    ax_mdi.barh(y_pos - 0.2, bottom_up["RF_MDI"], 0.4, label="RF — MDI (impureza)", color="#8FBF9F")
    ax_mdi.barh(y_pos + 0.2, bottom_up["LGBM_ganho"], 0.4, label="LightGBM — ganho", color="#F0B27A")
    ax_mdi.set_yticks(y_pos, bottom_up["rotulo"])
    ax_mdi.set_xlabel("Importância normalizada")
    ax_mdi.legend(fontsize=8)
    ax_mdi.set_title("Importância por impureza (treino)")
    ax_perm.barh(y_pos - 0.2, bottom_up["RF_perm_ΔPR-AUC"], 0.4, xerr=bottom_up["RF_perm_dp"], label="RF", color=COLORS["Random Forest"])
    ax_perm.barh(y_pos + 0.2, bottom_up["LGBM_perm_ΔPR-AUC"], 0.4, xerr=bottom_up["LGBM_perm_dp"], label="LightGBM", color=COLORS["LightGBM"])
    ax_perm.set_xlabel("Queda da PR-AUC no teste ao permutar (MDA)")
    ax_perm.legend(fontsize=8)
    ax_perm.set_title("Importância por permutação (teste)")
    savefig(fig, "s5_importancias_mdi_vs_permutacao")
    return table


def _partial_dependence_curve(model, X, feature, grid) -> np.ndarray:
    X = X.copy()
    curve = []
    for value in grid:
        X[feature] = value
        curve.append(M.scores(model, X).mean())
    return np.array(curve)


def partial_dependence(models, importance, X_train, X_test):
    print("\n[5f] Dependência parcial (top-2 por permutação) e comparação com a logística")
    top2 = list(importance["atributo"].head(2))
    features = top2 + [f for f in ["promised_days", "distance_km"] if f not in top2]
    sample = X_test.sample(n=min(3000, len(X_test)), random_state=C.SEED)
    rows = []
    fig, axes = plt.subplots(1, len(features), figsize=(4.6 * len(features), 3.8))
    for ax, feature in zip(axes, features):
        is_categorical = feature in C.CATEGORICAL
        if is_categorical:
            grid = list(X_train[feature].value_counts().index[:15])
        else:
            grid = np.unique(np.quantile(X_train[feature], np.linspace(0.01, 0.99, 30)))
        curves = {name: _partial_dependence_curve(models[name], sample, feature, grid)
                  for name in ["LightGBM", "Random Forest", C.RIDGE]}
        rows += [{"atributo": feature, "valor": value, "modelo": name, "p_media": p}
                 for name, curve in curves.items() for value, p in zip(grid, curve)]

        if is_categorical:
            order = np.argsort(curves["LightGBM"])
            positions = np.arange(len(grid))
            for name, curve in curves.items():
                ax.plot(positions, curve[order], "o-", ms=3, c=COLORS[name], label=name)
            ax.set_xticks(positions, [str(grid[i]) for i in order], rotation=60, fontsize=7)
        else:
            for name, curve in curves.items():
                ax.plot(grid, curve, c=COLORS[name], label=name)
            if feature in C.NUM_SKEWED:
                ax.set_xscale("log")
        ax.set(title=f"PDP: {C.FEATURE_LABELS[feature]}", ylabel="p̂ médio de atraso")
    axes[0].legend(fontsize=7)
    savefig(fig, "s5_pdp")
    save_table(pd.DataFrame(rows), "s5_pdp")


def logistic_coefficients(models):
    rows = []
    for name in [C.RIDGE, C.LASSO]:
        pipe = models[name]
        columns = pipe.named_steps["prep"].get_feature_names_out()
        betas = pipe.named_steps["model"].coef_.ravel()  # entradas padronizadas: cada beta vale por desvio-padrao
        rows += [{"modelo": name, "coluna": col, "beta": beta, "odds_ratio_por_dp": np.exp(beta)}
                 for col, beta in zip(columns, betas)]
    table = pd.DataFrame(rows)
    save_table(table, "s5_coeficientes_logistica")
    numeric = table[table["coluna"].isin(C.NUMERIC)].pivot(index="coluna", columns="modelo", values="beta").reset_index()
    save_table(numeric, "s5_coeficientes_numericos")
    lasso = table[table["modelo"] == C.LASSO]
    print(f"  Lasso: {int((lasso['beta'].abs() < 1e-10).sum())} de {len(lasso)} coeficientes zerados")
    print(numeric.to_string(index=False))


def run_all(models, params, X_train, y_train, X_val, y_val, X_test, y_test):
    start = time.perf_counter()
    logistic_coefficients(models)
    importance = importances(models, X_test, y_test)
    partial_dependence(models, importance, X_train, X_test)
    learning_curves(params, X_train, y_train, X_val, y_val)
    cart_complexity(params, X_train, y_train, X_val, y_val)
    ensemble_sensitivity(params, X_train, y_train, X_val, y_val)
    bias_variance(params, X_train, y_train, X_val, y_val)
    print(f"  análises extras: {(time.perf_counter()-start)/60:.1f} min")
