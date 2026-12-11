import numpy as np
import pytest
from churn_prediction.evaluate import choose_f1_threshold, classification_metrics, validation_comparison


def test_threshold_is_selected_from_grid():
    threshold, score = choose_f1_threshold([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert 0.10 <= threshold <= 0.90
    assert score == 1.0


def test_metrics_return_expected_keys():
    result = classification_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], 0.5)
    assert result["Accuracy"] == 1.0
    assert result["PR-AUC"] == 1.0


def test_metrics_reject_invalid_probability():
    with pytest.raises(ValueError, match="between 0 and 1"):
        classification_metrics([0, 1], [0.2, 1.2])


def test_validation_comparison_ranks_by_validation_pr_auc():
    result = validation_comparison([0, 1, 0, 1], {"A": [0.1, 0.9, 0.2, 0.8], "B": [0.8, 0.2, 0.7, 0.3]})
    assert result.iloc[0]["Model"] == "A"


def test_threshold_selection_rejects_non_finite_probabilities():
    with pytest.raises(ValueError, match="finite values"):
        choose_f1_threshold([0, 1], [0.2, np.nan])


def test_metrics_reject_invalid_threshold():
    with pytest.raises(ValueError, match="threshold must be"):
        classification_metrics([0, 1], [0.2, 0.8], threshold=1.0)


def test_save_evaluation_plots_writes_three_pngs(tmp_path):
    from churn_prediction.evaluate import save_evaluation_plots

    save_evaluation_plots([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], 0.5, tmp_path, "Gradient Boosting")
    for name in ("confusion_matrix.png", "roc_curve.png", "precision_recall_curve.png"):
        assert (tmp_path / name).is_file()
        assert (tmp_path / name).stat().st_size > 0
