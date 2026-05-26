# Methodology

## Research objective

The prototype studies a narrow question in LLM serving infrastructure: can a lightweight model identify candidate deployments that are more likely to violate a time-per-output-token SLA before full load testing?

## Data design

The dataset is synthetic. Each row describes a candidate serving configuration with workload, model, and infrastructure features:

- model size in billions of parameters;
- prompt and output token lengths;
- request rate;
- GPU memory;
- tensor parallelism;
- batch size;
- quantization status;
- KV-cache reuse;
- autoscaling headroom;
- speculative decoding and continuous batching flags.

The label is generated from a noisy latent-risk process that increases with token load, memory pressure, and KV-cache pressure, and decreases with serving optimizations and autoscaling headroom.

## Baseline method

The baseline is a deterministic capacity rule. It computes a risk score from engineered features and chooses a threshold based on the positive rate in the training split. This represents a simple engineering heuristic.

## Improved method

The improved method is a random forest classifier. It is used because it can model nonlinear interactions between workload, model size, hardware capacity, and serving optimizations while remaining lightweight and easy to run locally.

## Evaluation

The experiment reports:

- accuracy;
- precision;
- recall;
- F1 score;
- ROC-AUC;
- confusion matrix.

The experiment also saves feature-importance and predicted-risk distribution plots.

## Reproducibility

The generator and model use fixed random seeds. Running `python experiments/run_experiment.py` from the repository root regenerates the data, trains both methods, evaluates them, and writes all outputs under `outputs/`.
