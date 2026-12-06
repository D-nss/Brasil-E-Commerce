import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from . import config as C

LOG_LOSS_EPS = 1e-6
BOOT_METRICS = ["PR-AUC", "ROC-AUC", "Brier", "C̄(τ*=0,20)"]


def mean_cost(y, p, tau=C.TAU_STAR) -> float:
    y = np.asarray(y)
    intervene = np.asarray(p) > tau
    cost = np.where(intervene, np.where(y == 1, C.C_VP, C.C_FP), np.where(y == 1, C.C_FN, C.C_VN))
    return float(cost.mean())


def confusion_at(y, p, tau) -> dict:
    y = np.asarray(y)
    intervene = np.asarray(p) > tau
    tp = int(((y == 1) & intervene).sum())
    fp = int(((y == 0) & intervene).sum())
    fn = int(((y == 1) & ~intervene).sum())
    tn = int(((y == 0) & ~intervene).sum())
    return {"VP": tp, "FP": fp, "FN": fn, "VN": tn,
            "precisao": tp / max(tp + fp, 1), "revocacao": tp / max(tp + fn, 1),
            "frac_intervencao": (tp + fp) / len(y)}


def _clipped_log_loss(y, p) -> float:
    return log_loss(y, np.clip(p, LOG_LOSS_EPS, 1 - LOG_LOSS_EPS), labels=[0, 1])


def val_metrics(y, scores, prob=True) -> dict:
    # Margens do SVM nao sao probabilidades: so as metricas de ordenacao se aplicam
    metrics = {"pr_auc": average_precision_score(y, scores), "roc_auc": roc_auc_score(y, scores)}
    if prob:
        metrics.update(log_loss=_clipped_log_loss(y, scores), brier=brier_score_loss(y, scores),
                       cost_tau=mean_cost(y, scores))
    return metrics


def full_metrics(y, p) -> dict:
    return {
        "PR-AUC": average_precision_score(y, p),
        "ROC-AUC": roc_auc_score(y, p),
        "Log-loss": _clipped_log_loss(y, p),
        "Brier": brier_score_loss(y, p),
        "C̄(τ*=0,20)": mean_cost(y, p, C.TAU_STAR),
        "C̄(τ=0,50)": mean_cost(y, p, C.TAU_NAIVE),
    }


def bootstrap_metrics(y, preds: dict[str, np.ndarray], n_boot=C.N_BOOT, seed=C.SEED) -> dict[str, np.ndarray]:
    # Mesmas reamostras para todos os modelos, para as diferencas entre eles serem pareadas
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    per_model = {name: [] for name in preds}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        y_boot = y[idx]
        for name, p in preds.items():
            p_boot = p[idx]
            per_model[name].append((
                average_precision_score(y_boot, p_boot),
                roc_auc_score(y_boot, p_boot),
                brier_score_loss(y_boot, p_boot),
                mean_cost(y_boot, p_boot, C.TAU_STAR),
            ))
    return {name: np.array(rows) for name, rows in per_model.items()}


def _ci95(values) -> tuple[float, float]:
    return tuple(np.percentile(values, [2.5, 97.5]))


def confidence_intervals(boot: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for name, metrics in boot.items():
        row = {"modelo": name}
        for j, metric in enumerate(BOOT_METRICS):
            low, high = _ci95(metrics[:, j])
            row[f"{metric} IC95"] = f"[{low:.4f}, {high:.4f}]"
            row[f"{metric} lo"], row[f"{metric} hi"] = low, high
        rows.append(row)
    return pd.DataFrame(rows)


def paired_differences(boot: dict[str, np.ndarray], pairs: list[tuple[str, str]]) -> pd.DataFrame:
    pr_auc, cost = BOOT_METRICS.index("PR-AUC"), BOOT_METRICS.index("C̄(τ*=0,20)")
    rows = []
    for a, b in pairs:
        d_pr_auc = boot[a][:, pr_auc] - boot[b][:, pr_auc]
        d_cost = boot[a][:, cost] - boot[b][:, cost]
        rows.append({
            "comparacao": f"{a} − {b}",
            "ΔPR-AUC": float(np.mean(d_pr_auc)),
            "ΔPR-AUC IC95": "[{:.4f}, {:.4f}]".format(*_ci95(d_pr_auc)),
            "P(ΔPR-AUC ≤ 0)": float(np.mean(d_pr_auc <= 0)),
            "ΔC̄": float(np.mean(d_cost)),
            "ΔC̄ IC95": "[{:.4f}, {:.4f}]".format(*_ci95(d_cost)),
        })
    return pd.DataFrame(rows)
