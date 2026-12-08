"""Educational binary classification experiments; all examples generated locally."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


@dataclass
class Result:
    table: pd.DataFrame
    matrix: list
    curves: dict
    importance: list | None
    features: list
    class_mapping: list
    selected_model: str


def synthetic(seed=42):
    x, y = make_classification(
        n_samples=400, n_features=6, n_informative=4, n_redundant=0, random_state=seed
    )
    data = pd.DataFrame(x, columns=[f"feature_{i + 1}" for i in range(6)])
    data["target"] = y
    return data


def validate(data, target):
    if (
        not isinstance(data, pd.DataFrame)
        or not data.columns.is_unique
        or target not in data
    ):
        raise ValueError("Select a target from a table with unique columns.")
    if not 20 <= len(data) <= 2000 or not 2 <= len(data.columns) <= 51:
        raise ValueError("Use 20–2,000 rows and 1–50 features.")
    if data.isna().any().any() or data.drop(columns=[target]).duplicated().any():
        raise ValueError("Remove missing rows and duplicates before evaluation.")
    x = data.drop(columns=[target])
    labels = data[target]
    try:
        x = x.apply(pd.to_numeric, errors="raise")
    except (ValueError, TypeError) as exc:
        raise ValueError("Features must be numeric.") from exc
    if not np.isfinite(x.to_numpy(dtype=float)).all():
        raise ValueError("Features must be finite.")
    if labels.nunique() != 2 or labels.value_counts().min() < 8:
        raise ValueError("Provide two classes with at least eight examples each.")
    # sklearn uses 1 as positive class for curves and binary metrics.
    y = pd.Series(pd.factorize(labels, sort=True)[0], index=labels.index)
    return x, y


def run(data, target="target", seed=42, folds=3, trees=100, c=1.0):
    x, y = validate(data, target)
    if folds not in (2, 3, 4, 5) or not 10 <= trees <= 300 or not 0.01 <= c <= 10:
        raise ValueError("Invalid hyperparameter.")
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, stratify=y, test_size=0.25, random_state=seed
    )
    if y_train.value_counts().min() < folds or y_test.nunique() != 2:
        raise ValueError(
            "Not enough examples per class for this split and cross-validation."
        )
    models = {
        "Logistic Regression": LogisticRegression(
            C=c, max_iter=1000, random_state=seed
        ),
        "SVM": SVC(C=c, random_state=seed),
        "Random Forest": RandomForestClassifier(
            n_estimators=trees, random_state=seed, n_jobs=1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=trees, random_state=seed
        ),
    }
    rows, curves, matrices, fitted = [], {}, {}, {}
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for name, estimator in models.items():
        model = make_pipeline(StandardScaler(), estimator)
        cv_mean = float(
            cross_val_score(
                model, x_train, y_train, cv=cv, scoring="accuracy", n_jobs=1
            ).mean()
        )
        model.fit(x_train, y_train)
        predicted = model.predict(x_test)
        scores = (
            model.decision_function(x_test)
            if name == "SVM"
            else model.predict_proba(x_test)[:, 1]
        )
        fpr, tpr, _ = roc_curve(y_test, scores)
        precision, recall, _ = precision_recall_curve(y_test, scores)
        rows.append(
            {
                "model": name,
                "accuracy": accuracy_score(y_test, predicted),
                "precision": precision_score(y_test, predicted, zero_division=0),
                "recall": recall_score(y_test, predicted, zero_division=0),
                "f1": f1_score(y_test, predicted, zero_division=0),
                "auc": roc_auc_score(y_test, scores),
                "cv_accuracy_train_only": cv_mean,
            }
        )
        curves[name] = {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "precision": precision.tolist(),
            "recall": recall.tolist(),
        }
        matrices[name] = confusion_matrix(y_test, predicted, labels=[0, 1]).tolist()
        fitted[name] = estimator
    best = max(rows, key=lambda row: row["cv_accuracy_train_only"])["model"]
    estimator = fitted[best]
    importance = getattr(estimator, "feature_importances_", None)
    if importance is None and hasattr(estimator, "coef_"):
        importance = np.abs(estimator.coef_[0])
    return Result(
        pd.DataFrame(rows),
        matrices[best],
        curves,
        None if importance is None else importance.tolist(),
        list(x.columns),
        sorted(data[target].unique().tolist()),
        best,
    )
