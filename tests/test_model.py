import pytest
from churn_prediction.model import build_ann


def test_build_ann_rejects_non_positive_input_features():
    with pytest.raises(ValueError, match="positive integer"):
        build_ann(0)


def test_build_ann_constructs_compiled_binary_classifier():
    model = build_ann(8)
    assert model.input_shape == (None, 8)
    assert model.output_shape == (None, 1)
