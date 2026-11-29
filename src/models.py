from __future__ import annotations
import itertools
import time
import warnings
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone  # noqa: F401 (clone é usado em main)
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

def linear_preprocessor() -> ColumnTransformer:
    """log1p nos valores assimétricos + padronização (média/desvio do treino) + one-hot."""
    return ColumnTransformer(
        [
            ("skewed", make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"), StandardScaler()), C.NUM_SKEWED),
            ("num", StandardScaler(), C.NUM_OTHER + C.NUM_NEW + C.ORDINAL),
            ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False), C.CATEGORICAL),
        ],
        verbose_feature_names_out=False,
    )

def tree_preprocessor() -> ColumnTransformer:
    """Árvores são invariantes a transformações monótonas: numéricos crus + categorias codificadas como inteiros."""
    return ColumnTransformer(
        [
            ("num", "passthrough", C.NUMERIC),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1), C.CATEGORICAL),
        ],
        verbose_feature_names_out=False,
    )

CAT_IDX_TREE = list(range(len(C.NUMERIC), len(C.NUMERIC) + len(C.CATEGORICAL)))

def make_logistic(C_reg=1.0, penalty="l2"):
    return Pipeline([
        ("prep", linear_preprocessor()),
        ("model", LogisticRegression(C=C_reg, penalty=penalty, solver="liblinear", max_iter=2000, random_state=C.SEED)),
    ])

def make_naive_logistic():
    """Linha de base do gate: logística L2 com C=1, sem tuning (mesma configuração do notebook do curso)."""
    return Pipeline([
        ("prep", linear_preprocessor()),
        ("model", LogisticRegression(C=1.0, max_iter=1000, random_state=C.SEED)),  # L2, C=1 (padrão)
    ])

def make_cart(max_depth=None, min_samples_leaf=1, criterion="gini"):
    return Pipeline([
        ("prep", tree_preprocessor()),
        ("model", DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_samples_leaf, criterion=criterion, random_state=C.SEED)),
    ])

def make_svm(C_reg=1.0):
    return Pipeline([
        ("prep", linear_preprocessor()),
        ("model", LinearSVC(C=C_reg, dual=False, max_iter=5000, random_state=C.SEED)),
    ])

def make_rf(n_estimators=300, max_features="sqrt", min_samples_leaf=1, max_depth=None, max_samples=None):
    return Pipeline([
        ("prep", tree_preprocessor()),
        ("model", RandomForestClassifier(
            n_estimators=n_estimators, max_features=max_features, min_samples_leaf=min_samples_leaf,
            max_depth=max_depth, max_samples=max_samples, n_jobs=N_JOBS, random_state=C.SEED)),
    ])

def make_lgbm(n_estimators=500, learning_rate=0.05, num_leaves=31, min_child_samples=50, max_depth=-1,
              subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0):
    return Pipeline([
        ("prep", tree_preprocessor()),
        ("model", lgb.LGBMClassifier(
            n_estimators=n_estimators, learning_rate=learning_rate, num_leaves=num_leaves,
            min_child_samples=min_child_samples, max_depth=max_depth, subsample=subsample, subsample_freq=1,
            colsample_bytree=colsample_bytree, reg_lambda=reg_lambda, cat_smooth=10,
            random_state=C.SEED, n_jobs=N_JOBS, deterministic=True, force_row_wise=True, verbose=-1)),
    ])

def lgbm_fit_kwargs():
    return {"model__categorical_feature": CAT_IDX_TREE}

def fit_pipe(pipe, X, y):
    if isinstance(pipe.named_steps["model"], lgb.LGBMClassifier):
        return pipe.fit(X, y, **lgbm_fit_kwargs())
    return pipe.fit(X, y)

def scores(model, X) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)

class CalibratedMargin(BaseEstimator, ClassifierMixin):

    def __init__(self, base, method="sigmoid"):
        self.base = base
        self.method = method

    def fit(self, X, y):
        s = self.base.decision_function(X)
        if self.method == "sigmoid":
            self.cal_ = LogisticRegression(C=1e6, max_iter=1000).fit(s.reshape(-1, 1), y)
        else:
            self.cal_ = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s, y)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        s = self.base.decision_function(X)
        p = self.cal_.predict_proba(s.reshape(-1, 1))[:, 1] if self.method == "sigmoid" else self.cal_.predict(s)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)

GRIDS = {
    "Logística Ridge (L2)": (lambda **p: make_logistic(penalty="l2", **p), {"C_reg": [1e-3, 1e-2, 1e-1, 1, 10]}),
    "Logística Lasso (L1)": (lambda **p: make_logistic(penalty="l1", **p), {"C_reg": [1e-3, 1e-2, 1e-1, 1, 10]}),
    "CART": (make_cart, {"max_depth": [4, 6, 8, 10, 14, None], "min_samples_leaf": [1, 20, 100, 400], "criterion": ["gini", "entropy"]}),
    "SVM linear": (make_svm, {"C_reg": [1e-3, 1e-2, 1e-1, 1]}),
    "Random Forest": (make_rf, {"max_features": ["sqrt", 0.5], "min_samples_leaf": [1, 5, 20]}),
}

LGBM_GRID = {"learning_rate": [0.03, 0.1], "num_leaves": [15, 63, 255], "min_child_samples": [20, 100]}


def _grid(params: dict):
    keys = list(params)
    for vals in itertools.product(*params.values()):
        yield dict(zip(keys, vals))


def search(name, Xtr, ytr, Xva, yva, log=print):
    factory, grid = GRIDS[name]
    rows, best = [], (-np.inf, None, None)
    for params in _grid(grid):
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = fit_pipe(factory(**params), Xtr, ytr)
        fit_s = time.perf_counter() - t0
        m = val_metrics(yva, scores(model, Xva), prob=hasattr(model, "predict_proba"))
        rows.append({"modelo": name, **{k: str(v) for k, v in params.items()}, **m, "fit_s": fit_s})
        log(f"  {name} {params} -> PR-AUC val {m['pr_auc']:.4f} ({fit_s:.1f}s)")
        if m["pr_auc"] > best[0]:
            best = (m["pr_auc"], params, model)
    return pd.DataFrame(rows), best[1], best[2]


def search_lgbm(Xtr, ytr, Xva, yva, log=print):
    prep = tree_preprocessor().fit(Xtr)
    Ztr, Zva = prep.transform(Xtr), prep.transform(Xva)
    rows, best = [], (-np.inf, None)
    for params in _grid(LGBM_GRID):
        clf = make_lgbm(n_estimators=3000, **params).named_steps["model"]
        clf.set_params(metric="average_precision")  # parada antecipada só pela PR-AUC
        t0 = time.perf_counter()
        clf.fit(Ztr, ytr, eval_set=[(Zva, yva)], eval_metric="average_precision", categorical_feature=CAT_IDX_TREE,
                callbacks=[lgb.early_stopping(150, verbose=False)])
        fit_s = time.perf_counter() - t0
        it = int(clf.best_iteration_ or clf.n_estimators)
        m = val_metrics(yva, clf.predict_proba(Zva, num_iteration=it)[:, 1])
        rows.append({"modelo": "LightGBM", **{k: str(v) for k, v in params.items()}, "n_estimators": it, **m, "fit_s": fit_s})
        log(f"  LightGBM {params} M*={it} -> PR-AUC val {m['pr_auc']:.4f} ({fit_s:.1f}s)")
        if m["pr_auc"] > best[0]:
            best = (m["pr_auc"], {**params, "n_estimators": it})
    params = best[1]
    model = fit_pipe(make_lgbm(**params), Xtr, ytr)
    return pd.DataFrame(rows), params, model
