"""Synthetic data generator for LLM serving SLA-risk experiments."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GenerationConfig:
    """Configuration for synthetic serving data generation."""

    n_samples: int = 3000
    random_seed: int = 42


def generate_synthetic_data(config: GenerationConfig = GenerationConfig()) -> pd.DataFrame:
    """Generate synthetic LLM serving configuration records.

    The generated records are not production measurements. They encode plausible
    relationships between workload intensity, model size, GPU capacity, batching,
    quantization, and SLA-risk labels.
    """

    rng = np.random.default_rng(config.random_seed)
    n = config.n_samples

    model_params_b = rng.choice([7, 13, 34, 70], size=n, p=[0.35, 0.30, 0.22, 0.13])
    prompt_tokens = rng.lognormal(mean=6.4, sigma=0.65, size=n).clip(80, 6000).round()
    output_tokens = rng.lognormal(mean=4.8, sigma=0.55, size=n).clip(20, 1600).round()
    request_qps = rng.gamma(shape=2.0, scale=7.0, size=n).clip(0.5, 80)
    gpu_memory_gb = rng.choice([24, 40, 80], size=n, p=[0.25, 0.35, 0.40])
    tensor_parallelism = rng.choice([1, 2, 4, 8], size=n, p=[0.40, 0.30, 0.22, 0.08])
    batch_size = rng.choice([1, 2, 4, 8, 16, 32], size=n, p=[0.10, 0.15, 0.25, 0.25, 0.18, 0.07])
    quantized = rng.binomial(1, 0.42, size=n)
    kv_cache_reuse = rng.beta(2.0, 3.0, size=n)
    autoscale_headroom = rng.uniform(0.0, 0.65, size=n)
    speculative_decoding = rng.binomial(1, 0.28, size=n)
    continuous_batching = rng.binomial(1, 0.55, size=n)

    token_load = request_qps * (prompt_tokens * 0.35 + output_tokens)
    model_memory_pressure = (model_params_b * (1.0 - 0.35 * quantized)) / (gpu_memory_gb * tensor_parallelism)
    kv_cache_pressure = (prompt_tokens + output_tokens) * batch_size / (gpu_memory_gb * 1200)
    serving_efficiency = (
        1.0
        + 0.20 * continuous_batching
        + 0.18 * speculative_decoding
        + 0.16 * quantized
        + 0.10 * kv_cache_reuse
        + 0.12 * autoscale_headroom
    )

    latent_risk = (
        0.00042 * token_load
        + 1.35 * model_memory_pressure
        + 1.20 * kv_cache_pressure
        + 0.20 * (batch_size >= 16)
        - 1.05 * serving_efficiency
        + rng.normal(0, 0.38, size=n)
    )

    threshold = np.quantile(latent_risk, 0.62)
    high_sla_risk = (latent_risk > threshold).astype(int)

    return pd.DataFrame(
        {
            "model_params_b": model_params_b,
            "prompt_tokens": prompt_tokens.astype(int),
            "output_tokens": output_tokens.astype(int),
            "request_qps": request_qps.round(3),
            "gpu_memory_gb": gpu_memory_gb,
            "tensor_parallelism": tensor_parallelism,
            "batch_size": batch_size,
            "quantized": quantized,
            "kv_cache_reuse": kv_cache_reuse.round(3),
            "autoscale_headroom": autoscale_headroom.round(3),
            "speculative_decoding": speculative_decoding,
            "continuous_batching": continuous_batching,
            "high_sla_risk": high_sla_risk,
        }
    )
