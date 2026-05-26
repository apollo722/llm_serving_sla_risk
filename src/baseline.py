"""Baseline threshold method for SLA-risk classification."""

from __future__ import annotations

import numpy as np
import pandas as pd


class CapacityRuleBaseline:
    """A simple interpretable threshold baseline.

    The rule combines token load, memory pressure, and KV-cache pressure. The
    threshold is selected on the training set as the percentile matching the
    observed positive-label rate.
    """

    def __init__(self) -> None:
        self.threshold_: float | None = None

    @staticmethod
    def risk_score(X: pd.DataFrame) -> np.ndarray:
        return (
            0.00042 * X["estimated_token_load"].to_numpy()
            + 1.25 * X["memory_pressure"].to_numpy()
            + 1.10 * X["kv_cache_pressure"].to_numpy()
            - 0.20 * X["serving_optimization_count"].to_numpy()
            - 0.45 * X["autoscale_headroom"].to_numpy()
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "CapacityRuleBaseline":
        positive_rate = float(y.mean())
        scores = self.risk_score(X)
        self.threshold_ = float(np.quantile(scores, 1.0 - positive_rate))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.threshold_ is None:
            raise RuntimeError("Baseline must be fitted before prediction.")
        return (self.risk_score(X) >= self.threshold_).astype(int)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        scores = self.risk_score(X)
        scaled = 1.0 / (1.0 + np.exp(-(scores - np.median(scores))))
        return np.column_stack([1.0 - scaled, scaled])
