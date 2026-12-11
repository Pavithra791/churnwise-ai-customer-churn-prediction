"""Validation-only model selection and final classification metrics."""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, f1_score, precision_score,
    recall_score, roc_auc_score,
)


def choose_f1_threshold(y_true, probabilities):
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities, dtype=float)
    if len(y_true) != len(probabilities) or len(y_true) == 0:
        raise ValueError("Labels and probabilities must be non-empty and have equal lengths.")
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Probabilities must be finite values between 0 and 1.")
    if not set(np.unique(y_true)).issubset({0, 1}):
        raise ValueError("Labels must contain only binary values 0 and 1.")
    thresholds = np.arange(0.10, 0.91, 0.01)
    scores = [f1_score(y_true, probabilities >= t, zero_division=0) for t in thresholds]
    best_index = int(np.argmax(scores))
    return float(thresholds[best_index]), float(scores[best_index])


def classification_metrics(y_true, probabilities, threshold=0.5):
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities, dtype=float)
    if len(y_true) != len(probabilities) or len(y_true) == 0:
        raise ValueError("Labels and probabilities must be non-empty and have equal lengths.")
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Probabilities must be finite values between 0 and 1.")
    if not np.isfinite(threshold) or not 0 < float(threshold) < 1:
        raise ValueError("threshold must be a finite value between 0 and 1.")
    if not set(np.unique(y_true)).issubset({0, 1}):
        raise ValueError("Labels must contain only binary values 0 and 1.")
    predictions = (probabilities >= threshold).astype(int)
    return {
        "Accuracy": float(accuracy_score(y_true, predictions)),
        "Precision": float(precision_score(y_true, predictions, zero_division=0)),
        "Recall": float(recall_score(y_true, predictions, zero_division=0)),
        "F1-score": float(f1_score(y_true, predictions, zero_division=0)),
        "ROC-AUC": float(roc_auc_score(y_true, probabilities)),
        "PR-AUC": float(average_precision_score(y_true, probabilities)),
    }


def validation_comparison(y_val, probability_by_model):
    """Rank candidates using validation PR-AUC only; never pass test data here."""
    rows = []
    for name, probabilities in probability_by_model.items():
        metrics = classification_metrics(y_val, probabilities, threshold=0.5)
        rows.append({"Model": name, **metrics})
    return pd.DataFrame(rows).sort_values("PR-AUC", ascending=False).reset_index(drop=True)


def save_evaluation_plots(y_true, probabilities, threshold, output_dir, model_name):
    """Save confusion-matrix, ROC, and precision-recall plots for final test results."""
    from pathlib import Path
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    predictions = (np.asarray(probabilities) >= threshold).astype(int)
    plots = [
        ("confusion_matrix.png", lambda ax: ConfusionMatrixDisplay.from_predictions(
            y_true, predictions, display_labels=["Stayed", "Churned"], ax=ax
        ), "Confusion Matrix"),
        ("roc_curve.png", lambda ax: RocCurveDisplay.from_predictions(
            y_true, probabilities, ax=ax, name=model_name
        ), "ROC Curve"),
        ("precision_recall_curve.png", lambda ax: PrecisionRecallDisplay.from_predictions(
            y_true, probabilities, ax=ax, name=model_name
        ), "Precision-Recall Curve"),
    ]
    for filename, draw, title in plots:
        fig, ax = plt.subplots(figsize=(6, 5))
        draw(ax)
        ax.set_title(f"{model_name} {title}")
        fig.tight_layout()
        fig.savefig(output / filename, dpi=200, bbox_inches="tight")
        plt.close(fig)


def save_training_history_plot(history, output_dir):
    """Save ANN loss and ROC-AUC learning curves."""
    from pathlib import Path
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    metrics = [("loss", "val_loss", "Loss"), ("roc_auc", "val_roc_auc", "ROC-AUC")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, (train_key, val_key, label) in zip(axes, metrics):
        if train_key in history.history:
            ax.plot(history.history[train_key], label=f"Training {label}")
        if val_key in history.history:
            ax.plot(history.history[val_key], label=f"Validation {label}")
        ax.set_title(f"ANN {label}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "ann_training_history.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
