"""Run the full reproducible SLA-risk experiment."""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.baseline import CapacityRuleBaseline
from src.data_generator import GenerationConfig, generate_synthetic_data
from src.evaluation import evaluate_predictions, save_metrics
from src.model import build_improved_model
from src.preprocessing import make_train_test_split
from src.visualization import plot_feature_importance, plot_risk_score_distribution


def main() -> None:
    output_dir = REPO_ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    df = generate_synthetic_data(GenerationConfig(n_samples=3000, random_seed=42))
    df.to_csv(output_dir / "synthetic_llm_serving_data.csv", index=False)

    X_train, X_test, y_train, y_test = make_train_test_split(df)

    baseline = CapacityRuleBaseline().fit(X_train, y_train)
    baseline_pred = baseline.predict(X_test)
    baseline_proba = baseline.predict_proba(X_test)[:, 1]

    improved = build_improved_model(random_state=42)
    improved.fit(X_train, y_train)
    improved_pred = improved.predict(X_test)
    improved_proba = improved.predict_proba(X_test)[:, 1]

    metrics = {
        "baseline_capacity_rule": evaluate_predictions(y_test, baseline_pred, baseline_proba),
        "improved_random_forest": evaluate_predictions(y_test, improved_pred, improved_proba),
    }
    save_metrics(metrics, output_dir / "metrics.json")

    plot_feature_importance(improved, X_train.columns, output_dir / "risk_feature_importance.png")
    plot_risk_score_distribution(y_test.to_numpy(), improved_proba, output_dir / "risk_score_distribution.png")

    print("Experiment complete.")
    print(f"Baseline F1: {metrics['baseline_capacity_rule']['f1']}")
    print(f"Improved model F1: {metrics['improved_random_forest']['f1']}")
    print(f"Baseline ROC-AUC: {metrics['baseline_capacity_rule']['roc_auc']}")
    print(f"Improved model ROC-AUC: {metrics['improved_random_forest']['roc_auc']}")
    print(f"Outputs written to: {output_dir}")


if __name__ == "__main__":
    main()
