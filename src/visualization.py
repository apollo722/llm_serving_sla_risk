"""Visualization utilities for experiment outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_feature_importance(model, feature_names, output_path: str | Path) -> None:
    """Plot random forest feature importances."""

    classifier = model.named_steps["classifier"]
    importances = pd.Series(classifier.feature_importances_, index=feature_names).sort_values(ascending=True).tail(12)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    importances.plot(kind="barh")
    plt.title("Top SLA-Risk Feature Importances")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def plot_risk_score_distribution(y_true, risk_scores, output_path: str | Path) -> None:
    """Plot predicted risk-score distribution by actual class."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.hist(risk_scores[y_true == 0], bins=25, alpha=0.65, label="acceptable risk")
    plt.hist(risk_scores[y_true == 1], bins=25, alpha=0.65, label="high SLA risk")
    plt.title("Predicted Risk Score Distribution")
    plt.xlabel("Predicted probability of high SLA risk")
    plt.ylabel("Count")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
