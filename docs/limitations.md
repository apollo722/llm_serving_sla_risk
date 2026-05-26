# Limitations

This repository is intentionally limited in scope.

1. The data is synthetic. It is useful for reproducible experimentation but cannot validate real production performance.
2. The label-generation process is simplified and does not represent the full complexity of LLM serving systems.
3. The prototype does not include GPU-level traces, kernel profiling, network overhead, queueing theory, or scheduler internals.
4. The evaluation measures classification quality, not direct improvements in real latency, throughput, or GPU utilization.
5. The random forest model is not calibrated for deployment approval decisions.
6. The prototype assumes a fixed feature schema and does not handle live telemetry streams.

The project should therefore be read as a research implementation exercise rather than an operational decision system.
