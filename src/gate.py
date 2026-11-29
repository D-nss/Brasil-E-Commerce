import io
from contextlib import redirect_stdout
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TOY_DATASETS_BLACKLIST = [
    "iris", "titanic", "boston", "boston_housing",
    "wine", "wine_quality", "breast_cancer", "cancer", "diabetes_simple"
]

def check_dataset_gate(
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray,
    dataset_name: str = "Meu_Dataset",
    task_type: str = "classification",
    max_metric_threshold: float = 0.92,
    min_samples: int = 1000,
    min_features: int = 8,
) -> dict:
    N = len(X)
    d = X.shape[1] if hasattr(X, "shape") else len(X[0])

    failures = []

    if N < min_samples:
        failures.append(f"Volume amostral insuficiente: N = {N:,} (mínimo exigido: {min_samples:,}).")
    if d < min_features:
        failures.append(f"Dimensionalidade insuficiente: d = {d} atributos (mínimo exigido: {min_features}).")

    normalized_name = dataset_name.lower().replace(" ", "_").replace("-", "_")
    for blacklisted in TOY_DATASETS_BLACKLIST:
        if blacklisted in normalized_name:
            failures.append(f"Base de brinquedo/clássica proibida identificada: '{dataset_name}'.")
            break

    if task_type == "classification":
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(penalty="l2", C=1.0, max_iter=1000, random_state=42))
        ])
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_res = cross_validate(pipe, X, y, cv=cv, scoring=["accuracy", "f1_weighted", "roc_auc"])

        acc = float(np.mean(cv_res["test_accuracy"]))
        f1 = float(np.mean(cv_res["test_f1_weighted"]))
        auc = float(np.mean(cv_res["test_roc_auc"])) if not np.isnan(cv_res["test_roc_auc"]).any() else acc

        max_metric = max(acc, f1, auc)
        metric_name = "ROC-AUC" if max_metric == auc else ("F1" if max_metric == f1 else "Acurácia")

        if max_metric > max_metric_threshold:
            failures.append(
                f"Problema estatisticamente trivial: Baseline linear atingiu {metric_name} = {max_metric:.3f} "
                f"(limite máximo permitido: {max_metric_threshold:.2f})."
            )
    else:
        from sklearn.linear_model import Ridge
        pipe = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))])
        cv_res = cross_validate(pipe, X, y, cv=5, scoring=["r2"])
        r2 = float(np.mean(cv_res["test_r2"]))
        max_metric = r2
        metric_name = "R²"
        if r2 > max_metric_threshold:
            failures.append(
                f"Problema trivial: Baseline linear atingiu R² = {r2:.3f} "
                f"(limite máximo permitido: {max_metric_threshold:.2f})."
            )

    print("=" * 72)
    print(f"RELATÓRIO DE AUDITORIA — GATE DE SANIDADE: {dataset_name}")
    print("=" * 72)
    print(f"• Dimensões observadas : N = {N:,} amostras, d = {d} atributos")
    if task_type == "classification":
        print(f"• Desempenho Baseline  : Acurácia = {acc:.3f} | F1 = {f1:.3f} | ROC-AUC = {auc:.3f}")
    else:
        print(f"• Desempenho Baseline  : R² = {r2:.3f}")
    print("-" * 72)

    passed = len(failures) == 0
    if passed:
        print("APROVADO NO GATE DE SANIDADE!")
        print("O conjunto de dados é perfeitamente elegível para o Projeto Final.")
        print("Ele apresenta dimensões adequadas e desafio estatístico suficiente.")
    else:
        print("REPROVADO NO GATE DE SANIDADE! (ESTA BASE NÃO PASSA NO TESTE)")
        print("\nMotivos formais da reprovação:")
        for idx, fail in enumerate(failures, 1):
            print(f"  {idx}. [FALHA] {fail}")
    print("=" * 72)

    return {
        "passed": passed,
        "N": N,
        "d": d,
        "failures": failures,
        "max_metric": max_metric
    }

def run_gate(X, y, dataset_name: str):
    buf = io.StringIO()
    with redirect_stdout(buf):
        res = check_dataset_gate(X=X, y=y, dataset_name=dataset_name, task_type="classification")
    text = buf.getvalue()
    print(text)
    return res, text
