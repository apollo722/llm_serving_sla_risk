from src.data_generator import GenerationConfig, generate_synthetic_data
from src.preprocessing import add_engineered_features, make_train_test_split
from src.baseline import CapacityRuleBaseline
from src.model import build_improved_model


def test_data_generator_shape_and_target():
    df = generate_synthetic_data(GenerationConfig(n_samples=100, random_seed=7))
    assert len(df) == 100
    assert "high_sla_risk" in df.columns
    assert set(df["high_sla_risk"].unique()).issubset({0, 1})


def test_feature_engineering_adds_expected_columns():
    df = generate_synthetic_data(GenerationConfig(n_samples=50, random_seed=7))
    engineered = add_engineered_features(df)
    for col in ["estimated_token_load", "memory_pressure", "kv_cache_pressure", "serving_optimization_count"]:
        assert col in engineered.columns


def test_models_can_fit_and_predict():
    df = generate_synthetic_data(GenerationConfig(n_samples=200, random_seed=8))
    X_train, X_test, y_train, _ = make_train_test_split(df, test_size=0.2, random_state=8)

    baseline = CapacityRuleBaseline().fit(X_train, y_train)
    assert len(baseline.predict(X_test)) == len(X_test)

    model = build_improved_model(random_state=8)
    model.fit(X_train, y_train)
    assert len(model.predict(X_test)) == len(X_test)
