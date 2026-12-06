import itertools
import time
import warnings
from functools import partial

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from . import config as C
from .evaluate import val_metrics

N_JOBS = 4
LGBM_EARLY_STOPPING_ROUNDS = 150
# o tree_preprocessor coloca as colunas numericas primeiro
TREE_CATEGORICAL_IDX = list(range(len(C.NUMERIC), len(C.NUMERIC) + len(C.CATEGORICAL)))


def linear_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("skewed", make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"), StandardScaler()), C.NUM_SKEWED),
            ("num", StandardScaler(), C.NUM_PLAIN + C.ORDINAL),
            ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False), C.CATEGORICAL),
        ],
        verbose_feature_names_out=False,
    )


def tree_preprocessor() -> ColumnTransformer:
    # Divisoes de arvore nao dependem da escala: sem padronizacao nem one-hot
    return ColumnTransformer(
        [
            ("num", "passthrough", C.NUMERIC),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1), C.CATEGORICAL),
        ],
        verbose_feature_names_out=False,
    )


def _pipeline(preprocessor, model) -> Pipeline:
    return Pipeline([("prep", preprocessor), ("model", model)])


def make_logistic(C_reg=1.0, penalty="l2"):
    return _pipeline(linear_preprocessor(), LogisticRegression(
        C=C_reg, penalty=penalty, solver="liblinear", max_iter=2000, random_state=C.SEED))


def make_naive_logistic():
    # Linha de base sem ajuste, como no gate da disciplina
    return _pipeline(linear_preprocessor(), LogisticRegression(C=1.0, max_iter=1000, random_state=C.SEED))


def make_cart(max_depth=None, min_samples_leaf=1, criterion="gini"):
    return _pipeline(tree_preprocessor(), DecisionTreeClassifier(
        max_depth=max_depth, min_samples_leaf=min_samples_leaf, criterion=criterion, random_state=C.SEED))


def make_svm(C_reg=1.0):
    return _pipeline(linear_preprocessor(), LinearSVC(C=C_reg, dual=False, max_iter=5000, random_state=C.SEED))


def rf_classifier(n_estimators=300, max_features="sqrt", min_samples_leaf=1, max_depth=None) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=n_estimators, max_features=max_features, min_samples_leaf=min_samples_leaf,
        max_depth=max_depth, n_jobs=N_JOBS, random_state=C.SEED)


def make_rf(**params):
    return _pipeline(tree_preprocessor(), rf_classifier(**params))


def lgbm_classifier(*, n_estimators, learning_rate, num_leaves, min_child_samples, max_depth=-1) -> lgb.LGBMClassifier:
    # Amostragem e L2 fixas para manter a grade pequena
    return lgb.LGBMClassifier(
        n_estimators=n_estimators, learning_rate=learning_rate, num_leaves=num_leaves,
        min_child_samples=min_child_samples, max_depth=max_depth,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, cat_smooth=10,
        random_state=C.SEED, n_jobs=N_JOBS, deterministic=True, force_row_wise=True, verbose=-1)


def make_lgbm(**params):
    return _pipeline(tree_preprocessor(), lgbm_classifier(**params))


def fit_lgbm_early_stopping(params: dict, Z_train, y_train, Z_val, y_val) -> tuple[lgb.LGBMClassifier, int]:
    clf = lgbm_classifier(n_estimators=3000, **params)
    clf.set_params(metric="average_precision")  # sem isso o log-loss padrao tambem dispara a parada
    clf.fit(Z_train, y_train, eval_set=[(Z_val, y_val)], eval_metric="average_precision",
            categorical_feature=TREE_CATEGORICAL_IDX,
            callbacks=[lgb.early_stopping(LGBM_EARLY_STOPPING_ROUNDS, verbose=False)])
    return clf, int(clf.best_iteration_)


def fit(pipe: Pipeline, X, y) -> Pipeline:
    if isinstance(pipe.named_steps["model"], lgb.LGBMClassifier):
        return pipe.fit(X, y, model__categorical_feature=TREE_CATEGORICAL_IDX)
    return pipe.fit(X, y)


def scores(model, X) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


class CalibratedMargin:
    def __init__(self, svm, method="sigmoid"):
        self.svm = svm
        self.method = method

    def fit(self, X, y):
        margin = self.svm.decision_function(X)
        if self.method == "sigmoid":
            # C enorme: o Platt scaling fica sem regularizacao
            self.calibrator_ = LogisticRegression(C=1e6, max_iter=1000).fit(margin.reshape(-1, 1), y)
        else:
            self.calibrator_ = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(margin, y)
        return self

    def predict_proba(self, X):
        margin = self.svm.decision_function(X)
        if self.method == "sigmoid":
            p = self.calibrator_.predict_proba(margin.reshape(-1, 1))[:, 1]
        else:
            p = self.calibrator_.predict(margin)
        return np.column_stack([1 - p, p])


LOGISTIC_C_GRID = [1e-3, 1e-2, 1e-1, 1, 10]
GRIDS = {
    C.RIDGE: (partial(make_logistic, penalty="l2"), {"C_reg": LOGISTIC_C_GRID}),
    C.LASSO: (partial(make_logistic, penalty="l1"), {"C_reg": LOGISTIC_C_GRID}),
    "CART": (make_cart, {"max_depth": [4, 6, 8, 10, 14, None], "min_samples_leaf": [1, 20, 100, 400], "criterion": ["gini", "entropy"]}),
    "SVM linear": (make_svm, {"C_reg": [1e-3, 1e-2, 1e-1, 1]}),
    "Random Forest": (make_rf, {"max_features": ["sqrt", 0.5], "min_samples_leaf": [1, 5, 20]}),
}
LGBM_GRID = {"learning_rate": [0.03, 0.1], "num_leaves": [15, 63, 255], "min_child_samples": [20, 100]}


def _param_combinations(grid: dict):
    # Mantem a ordem das chaves (o ParameterGrid ordena): em empate de PR-AUC vence a primeira combinacao
    for values in itertools.product(*grid.values()):
        yield dict(zip(grid, values))


def search(name, X_train, y_train, X_val, y_val):
    make_model, grid = GRIDS[name]
    rows, best_pr_auc, best_params, best_model = [], -np.inf, None, None
    for params in _param_combinations(grid):
        start = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = fit(make_model(**params), X_train, y_train)
        fit_seconds = time.perf_counter() - start
        metrics = val_metrics(y_val, scores(model, X_val), prob=hasattr(model, "predict_proba"))
        rows.append({"modelo": name, **{k: str(v) for k, v in params.items()}, **metrics, "fit_s": fit_seconds})
        print(f"  {name} {params} -> PR-AUC val {metrics['pr_auc']:.4f} ({fit_seconds:.1f}s)")
        if metrics["pr_auc"] > best_pr_auc:
            best_pr_auc, best_params, best_model = metrics["pr_auc"], params, model
    return pd.DataFrame(rows), best_params, best_model


def search_lgbm(X_train, y_train, X_val, y_val):
    prep = tree_preprocessor().fit(X_train)
    Z_train, Z_val = prep.transform(X_train), prep.transform(X_val)
    rows, best_pr_auc, best_params = [], -np.inf, None
    for params in _param_combinations(LGBM_GRID):
        start = time.perf_counter()
        clf, best_m = fit_lgbm_early_stopping(params, Z_train, y_train, Z_val, y_val)
        fit_seconds = time.perf_counter() - start
        metrics = val_metrics(y_val, clf.predict_proba(Z_val, num_iteration=best_m)[:, 1])
        rows.append({"modelo": "LightGBM", **{k: str(v) for k, v in params.items()}, "n_estimators": best_m,
                     **metrics, "fit_s": fit_seconds})
        print(f"  LightGBM {params} M*={best_m} -> PR-AUC val {metrics['pr_auc']:.4f} ({fit_seconds:.1f}s)")
        if metrics["pr_auc"] > best_pr_auc:
            best_pr_auc, best_params = metrics["pr_auc"], {**params, "n_estimators": best_m}
    return pd.DataFrame(rows), best_params, fit(make_lgbm(**best_params), X_train, y_train)
