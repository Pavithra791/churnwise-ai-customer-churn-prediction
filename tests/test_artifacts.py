import json
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from churn_prediction.artifacts import load_artifacts, save_artifacts


def test_save_and_load_sklearn_artifacts(tmp_path):
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])
    preprocessor = StandardScaler().fit(X)
    model = LogisticRegression(random_state=42).fit(preprocessor.transform(X), y)

    save_artifacts(
        model=model,
        preprocessor=preprocessor,
        threshold=0.33,
        feature_columns=["tenure"],
        output_dir=tmp_path,
        model_type="sklearn",
        metadata={"model": "Logistic Regression"},
    )

    loaded_model, loaded_preprocessor, metadata = load_artifacts(tmp_path)
    assert metadata["model"] == "Logistic Regression"
    assert metadata["model_type"] == "sklearn"
    assert metadata["threshold"] == 0.33
    assert metadata["input_features"] == ["tenure"]
    assert hasattr(loaded_model, "predict_proba")
    assert hasattr(loaded_preprocessor, "transform")


def test_save_artifacts_rejects_invalid_threshold(tmp_path):
    with pytest.raises(ValueError, match="threshold must be"):
        save_artifacts(
            model=LogisticRegression(),
            preprocessor=StandardScaler(),
            threshold=1.0,
            feature_columns=["tenure"],
            output_dir=tmp_path,
            model_type="sklearn",
        )


def test_load_artifacts_raises_when_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="Required model artifacts are missing"):
        load_artifacts(tmp_path)


def test_load_artifacts_raises_when_sklearn_model_missing(tmp_path):
    import joblib

    joblib.dump(StandardScaler(), tmp_path / "preprocessor.joblib")
    (tmp_path / "metadata.json").write_text(
        json.dumps({"threshold": 0.5, "model_type": "sklearn"}),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="selected_baseline.joblib"):
        load_artifacts(tmp_path)


def test_load_artifacts_rejects_corrupt_or_incomplete_metadata(tmp_path):
    import joblib

    joblib.dump(StandardScaler(), tmp_path / "preprocessor.joblib")
    (tmp_path / "metadata.json").write_text("{not-valid-json", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt metadata.json"):
        load_artifacts(tmp_path)

    (tmp_path / "metadata.json").write_text(json.dumps({"model_type": "sklearn"}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required 'threshold'"):
        load_artifacts(tmp_path)
