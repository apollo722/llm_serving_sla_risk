"""Improved lightweight model for SLA-risk prediction."""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_improved_model(random_state: int = 42) -> Pipeline:
    """Build a compact scikit-learn model.

    Random forests handle nonlinear feature interactions well while remaining
    lightweight enough for a laptop-scale research prototype.
    """

    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=160,
                    max_depth=8,
                    min_samples_leaf=8,
                    random_state=random_state,
                    n_jobs=-1,
                    class_weight="balanced_subsample",
                ),
            ),
        ]
    )
