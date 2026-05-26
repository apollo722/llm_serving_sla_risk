# Research Positioning

## Relation to the person’s field

This prototype fits a background in AI infrastructure, LLM inference systems, model serving, performance simulation, and production ML platforms. The project focuses on a narrow infrastructure question: predicting SLA-risk for LLM inference configurations using lightweight, reproducible analytics.

The project is aligned with work involving high-performance inference frameworks, batching strategies, KV-cache behavior, autoscaling, and model-serving optimization. Instead of presenting a broad platform, it isolates one concrete prediction task that can be implemented and evaluated on a laptop.

## Practical relevance

Before deploying an inference service, platform teams often need an early signal about whether a configuration may create latency or throughput risk. A small predictive prototype can support offline experimentation, scenario comparison, and discussion of which system features are associated with higher risk.

This type of analysis is relevant to model-serving research because it connects system configuration choices to measurable service-quality outcomes. It also creates a bridge between engineering heuristics and data-driven evaluation.

## Technical implementation ability demonstrated

The repository demonstrates the ability to:

- define a narrow infrastructure research question;
- design a synthetic data-generating process that reflects domain logic;
- implement feature engineering for serving-capacity proxies;
- compare a transparent baseline against a stronger machine learning method;
- evaluate results with standard metrics;
- produce reproducible outputs and clear documentation.

The prototype avoids inflated claims. It is not described as a production service or a proven performance optimizer. Its value is in showing how a focused AI infrastructure idea can be implemented, evaluated, documented, and extended.
