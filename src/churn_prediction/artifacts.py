"""Persistence for trained model and preprocessing artifacts."""
import json
import math
from pathlib import Path
import joblib


def _validate_threshold(threshold: float) -> float:
    value = float(threshold)
    if not math.isfinite(value) or not 0 < value < 1:
        raise ValueError("threshold must be a finite value between 0 and 1.")
    return value


def save_artifacts(
    *,
    model,
    preprocessor,
    threshold,
    feature_columns,
    output_dir,
    model_type=None,
    metadata=None,
):
    """Save trained model, fitted preprocessor, and metadata to output_dir."""
    validated_threshold = _validate_threshold(threshold)
    resolved_type = model_type or (
        "sklearn" if callable(getattr(model, "predict_proba", None)) else "ann"
    )
    if resolved_type not in {"ann", "sklearn"}:
        raise ValueError("model_type must be 'ann' or 'sklearn'.")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if resolved_type == "sklearn":
        joblib.dump(model, output / "selected_baseline.joblib")
    else:
        model.save(output / "churn_ann.keras")
    joblib.dump(preprocessor, output / "preprocessor.joblib")
    payload = {
        "threshold": validated_threshold,
        "target": "Churn Value",
        "model": "Artificial Neural Network" if resolved_type == "ann" else type(model).__name__,
        "model_type": resolved_type,
        "input_features": list(feature_columns),
        "random_seed": 42,
        **(metadata or {}),
    }
    (output / "metadata.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output


def load_artifacts(model_dir):
    """Load only artifacts from a trusted source; joblib files can execute code."""
    folder = Path(model_dir)
    preprocessor_path = folder / "preprocessor.joblib"
    metadata_path = folder / "metadata.json"
    missing = [str(p) for p in (preprocessor_path, metadata_path) if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Required model artifacts are missing: {missing}")

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError("Corrupt metadata.json: file is not valid JSON.") from exc
    if not isinstance(metadata, dict) or "threshold" not in metadata:
        raise ValueError("Invalid metadata.json: missing required 'threshold' field.")
    _validate_threshold(metadata["threshold"])
    model_type = metadata.get("model_type", "ann")
    if model_type == "sklearn":
        model_path = folder / "selected_baseline.joblib"
        if not model_path.is_file():
            raise FileNotFoundError(f"Required model artifacts are missing: {[str(model_path)]}")
        model = joblib.load(model_path)
    elif model_type == "ann":
        model_path = folder / "churn_ann.keras"
        if not model_path.is_file():
            raise FileNotFoundError(f"Required model artifacts are missing: {[str(model_path)]}")
        import tensorflow as tf
        model = tf.keras.models.load_model(model_path)
    else:
        raise ValueError(f"Unsupported model_type in metadata.json: {model_type!r}")

    preprocessor = joblib.load(preprocessor_path)
    return model, preprocessor, metadata
