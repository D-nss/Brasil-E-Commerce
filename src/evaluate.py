from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from . import config as C

EPS = 1e-6

def mean_cost(y, p, tau=C.TAU_STAR):
    y = np.asarray(y)
    yhat = np.asarray(p) > tau
    cost = np.where(yhat, np.where(y == 1, C.C_VP, C.C_FP), np.where(y == 1, C.C_FN, C.C_VN))
    return float(cost.mean())

def confusion_at(y, p, tau):
    y = np.asarray(y); yhat = np.asarray(p) > tau
    tp = int(((y == 1) & yhat).sum()); fp = int(((y == 0) & yhat).sum())
    fn = int(((y == 1) & ~yhat).sum()); tn = int(((y == 0) & ~yhat).sum())
    return {"VP": tp, "FP": fp, "FN": fn, "VN": tn,
            "precisao": tp / max(tp + fp, 1), "revocacao": tp / max(tp + fn, 1),
            "frac_intervencao": (tp + fp) / len(y)}

def val_metrics(y, s, prob=True) -> dict:
    out = {"pr_auc": average_precision_score(y, s), "roc_auc": roc_auc_score(y, s)}
    if prob:
        pc = np.clip(s, EPS, 1 - EPS)
        out.update(log_loss=log_loss(y, pc, labels=[0, 1]), brier=brier_score_loss(y, s), cost_tau=mean_cost(y, s))
    return out

def full_metrics(y, p) -> dict:
    pc = np.clip(p, EPS, 1 - EPS)
    return {
        "PR-AUC": average_precision_score(y, p),
        "ROC-AUC": roc_auc_score(y, p) if len(np.unique(p)) > 1 else 0.5,
        "Log-loss": log_loss(y, pc, labels=[0, 1]),
        "Brier": brier_score_loss(y, p),
        "C̄(τ*=0,20)": mean_cost(y, p, C.TAU_STAR),
        "C̄(τ=0,50)": mean_cost(y, p, C.TAU_NAIVE),
    }

def bootstrap(y, preds: dict[str, np.ndarray], n_boot=C.N_BOOT, seed=C.SEED, ref: str | None = None):
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    n = len(y)
    stats = {k: [] for k in preds}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        for k, p in preds.items():
            pb = p[idx]
            stats[k].append((
                average_precision_score(yb, pb),
                roc_auc_score(yb, pb) if len(np.unique(pb)) > 1 else 0.5,
                brier_score_loss(yb, pb),
                mean_cost(yb, pb, C.TAU_STAR),
            ))
    names = ["PR-AUC", "ROC-AUC", "Brier", "C̄(τ*=0,20)"]
    rows, diffs = [], []
    arr = {k: np.array(v) for k, v in stats.items()}
    for k, a in arr.items():
        r = {"modelo": k}
        for j, nm in enumerate(names):
            lo, hi = np.percentile(a[:, j], [2.5, 97.5])
            r[f"{nm} IC95"] = f"[{lo:.4f}, {hi:.4f}]"
            r[f"{nm} lo"], r[f"{nm} hi"] = lo, hi
        rows.append(r)
        if ref is not None and k != ref:
            d_pr = arr[ref][:, 0] - a[:, 0]
            d_c = arr[ref][:, 3] - a[:, 3]
            diffs.append({
                "comparacao": f"{ref} − {k}",
                "ΔPR-AUC": float(np.mean(d_pr)),
                "ΔPR-AUC IC95": "[{:.4f}, {:.4f}]".format(*np.percentile(d_pr, [2.5, 97.5])),
                "P(ΔPR-AUC ≤ 0)": float(np.mean(d_pr <= 0)),
                "ΔC̄": float(np.mean(d_c)),
                "ΔC̄ IC95": "[{:.4f}, {:.4f}]".format(*np.percentile(d_c, [2.5, 97.5])),
            })
    return pd.DataFrame(rows), pd.DataFrame(diffs)
