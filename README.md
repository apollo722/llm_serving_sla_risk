# LLM Serving SLA Risk Prototype

## Project overview

This repository is a small research prototype for predicting whether a proposed LLM inference deployment is likely to violate a latency-oriented service-level target before full load testing. It uses synthetic but realistic tabular data that describes model, workload, and hardware-serving configurations.

The prototype compares:

- a simple baseline risk rule using token generation load and GPU capacity proxies;
- an improved lightweight machine learning model using scikit-learn.

The goal is not to replace production benchmarking. The goal is to demonstrate how a narrow research idea in AI infrastructure can be translated into a reproducible, inspectable technical implementation.

## Research problem

**Narrow problem:** Given a candidate LLM inference service configuration, predict whether the deployment has elevated risk of violating a target time-per-output-token SLA.

The target variable is binary:

- `1`: high SLA risk;
- `0`: acceptable SLA risk.

The synthetic dataset includes features such as model size, prompt length, output length, request rate, GPU memory, KV-cache pressure, batching strategy, tensor parallelism, quantization, and autoscaling headroom.

## Why the topic matters

LLM serving teams often need to decide whether a candidate deployment configuration is safe enough for an initial rollout. Full load testing can be expensive and slow. A small predictive model can help researchers and platform engineers explore which features are associated with higher serving risk and compare simple rules against data-driven methods.

## Repository structure

```text
llm_serving_sla_risk/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
    data_generator.py
    preprocessing.py
    baseline.py
    model.py
    evaluation.py
    visualization.py
  experiments/
    run_experiment.py
  docs/
    methodology.md
    limitations.md
    research_positioning.md
  tests/
    test_basic.py
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

## Quick start

Run the full reproducible experiment from the repository root:

```bash
python experiments/run_experiment.py
```

Expected generated outputs:

```text
outputs/synthetic_llm_serving_data.csv
outputs/metrics.json
outputs/risk_feature_importance.png
outputs/risk_score_distribution.png
```

Run tests:

```bash
pytest
```

## Methodology summary

1. Generate a synthetic inference-serving dataset with a fixed random seed.
2. Construct interpretable system-load features such as estimated token load, memory pressure, and KV-cache pressure.
3. Train/test split the data.
4. Evaluate a baseline threshold rule.
5. Train an improved random forest classifier.
6. Compare accuracy, precision, recall, F1 score, ROC-AUC, and confusion matrix values.
7. Save plots for inspection.

## Example output

A typical run prints metrics similar to:

```text
Baseline F1: 0.73
Improved model F1: 0.87
Baseline ROC-AUC: 0.78
Improved model ROC-AUC: 0.93
```

Exact values may vary slightly depending on library versions, but the random seed is fixed.

## Limitations

- The data is synthetic and should not be interpreted as production benchmark results.
- The label-generation mechanism is simplified and only approximates SLA risk.
- The model does not include real hardware counters, kernel-level traces, or production scheduler logs.
- The prototype focuses on binary risk classification, not full throughput or latency simulation.

See `docs/limitations.md` for more detail.

## Future work

- Validate the approach against real benchmark logs where available.
- Extend the target from binary risk to regression on TTFT, TPOT, or throughput.
- Add calibration analysis to estimate whether predicted risk probabilities are reliable.
- Add scenario analysis for heterogeneous GPU clusters.
- Compare additional interpretable models such as logistic regression with monotonic constraints.

## Disclaimer

This repository is a research prototype. It is designed for reproducible experimentation and portfolio demonstration. It is not a production monitoring, benchmarking, or deployment-approval system.
