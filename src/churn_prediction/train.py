"""Train ANN and baselines; select using validation data, then test once."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_class_weight
from .config import MODELS_DIR, RANDOM_SEED, RESULTS_DIR
from .data_loader import load_dataset
from .preprocessing import split_and_preprocess
from .model import build_ann
from .evaluate import (
    choose_f1_threshold, classification_metrics, validation_comparison,
    save_evaluation_plots, save_training_history_plot,
)
from .artifacts import save_artifacts


def train(dataset_path, output_dir=MODELS_DIR, results_dir=RESULTS_DIR, epochs=100, batch_size=32):
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be at least 1.")
    frame = load_dataset(dataset_path)
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("TensorFlow is required for ANN training. Install requirements.txt in the project environment.") from exc
    tf.keras.utils.set_random_seed(RANDOM_SEED)
    parts = split_and_preprocess(frame)
    xtr, xval = parts["X_train_processed"], parts["X_val_processed"]
    ytr, yval, ytest = parts["y_train"], parts["y_val"], parts["y_test"]
    xte = parts["X_test_processed"]

    classes = np.unique(ytr)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=ytr)
    class_weights = {int(k): float(v) for k, v in zip(classes, weights)}

    ann = build_ann(xtr.shape[1])
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=10, restore_best_weights=True
    )
    history = ann.fit(
        xtr, ytr, validation_data=(xval, yval), epochs=epochs,
        batch_size=batch_size, class_weight=class_weights,
        callbacks=[early_stopping], verbose=1,
    )

    candidates = {
        "ANN": (ann, ann.predict(xval, verbose=0).ravel(), "ann"),
    }
    baselines = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_SEED),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_SEED),
    }
    for name, estimator in baselines.items():
        estimator.fit(xtr, ytr)
        candidates[name] = (estimator, estimator.predict_proba(xval)[:, 1], "sklearn")

    comparison = validation_comparison(yval, {name: item[1] for name, item in candidates.items()})
    selected_name = str(comparison.iloc[0]["Model"])
    selected_model, selected_val_prob, selected_kind = candidates[selected_name]
    threshold, validation_f1 = choose_f1_threshold(yval, selected_val_prob)

    # The test split is used only after model and threshold selection are frozen.
    if selected_kind == "ann":
        test_prob = selected_model.predict(xte, verbose=0).ravel()
    else:
        test_prob = selected_model.predict_proba(xte)[:, 1]
    test_metrics = classification_metrics(ytest, test_prob, threshold=threshold)

    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(results_path / "validation_model_comparison.csv", index=False)
    report = {
        "selected_model": selected_name,
        "selected_model_type": selected_kind,
        "validation_best_f1_threshold": threshold,
        "validation_f1_at_selected_threshold": validation_f1,
        "test_metrics": test_metrics,
        "split_sizes": {"train": len(ytr), "validation": len(yval), "test": len(ytest)},
        "note": "Model selection and threshold tuning used validation data. Test metrics are final evaluation only.",
    }
    (results_path / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    save_evaluation_plots(ytest, test_prob, threshold, results_path, selected_name)
    save_training_history_plot(history, results_path)

    schema = {}
    for column in parts["X_train"].columns:
        series = parts["X_train"][column]
        is_categorical = (str(series.dtype) in {"object", "category", "bool"})
        schema[column] = {
            "kind": "categorical" if is_categorical else "numeric",
            "dtype": str(series.dtype),
            "choices": [str(v) for v in series.dropna().unique().tolist()] if is_categorical else [],
            "default": (str(series.dropna().mode().iloc[0]) if is_categorical and not series.dropna().mode().empty else (float(series.median()) if not is_categorical else "")),
        }

    save_artifacts(
        model=selected_model,
        preprocessor=parts["preprocessor"],
        threshold=threshold,
        feature_columns=parts["X_train"].columns.tolist(),
        output_dir=output_dir,
        model_type=selected_kind,
        metadata={
            "model": selected_name,
            "random_seed": RANDOM_SEED,
            "validation_f1": validation_f1,
        },
    )
    (Path(output_dir) / "input_schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")
    if selected_kind == "ann":
        pd.DataFrame(history.history).to_csv(results_path / "ann_training_history.csv", index=False)
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Path to Telco Excel/CSV file or ZIP archive")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    train(args.data, epochs=args.epochs, batch_size=args.batch_size)

if __name__ == "__main__":
    main()
