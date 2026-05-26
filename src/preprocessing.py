"""Preprocessing utilities for LLM serving SLA-risk modeling."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "high_sla_risk"


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add interpretable capacity and load proxy features."""

    out = df.copy()
    out["estimated_token_load"] = out["request_qps"] * (0.35 * out["prompt_tokens"] + out["output_tokens"])
    out["memory_pressure"] = (
        out["model_params_b"] * (1.0 - 0.35 * out["quantized"])
    ) / (out["gpu_memory_gb"] * out["tensor_parallelism"])
    out["kv_cache_pressure"] = (
        (out["prompt_tokens"] + out["output_tokens"]) * out["batch_size"]
    ) / (out["gpu_memory_gb"] * 1200)
    out["serving_optimization_count"] = (
        out["quantized"] + out["speculative_decoding"] + out["continuous_batching"]
    )
    return out


def split_features_target(df: pd.DataFrame):
    """Return feature matrix X and target vector y."""

    if TARGET not in df.columns:
        raise ValueError(f"Missing target column: {TARGET}")
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return X, y


def make_train_test_split(df: pd.DataFrame, test_size: float = 0.25, random_state: int = 42):
    """Create a stratified train/test split after feature engineering."""

    engineered = add_engineered_features(df)
    X, y = split_features_target(engineered)
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
