# Code Coverage Report — ChurnWise AI

**Generated:** 2026-12-11
**Environment:** Windows 11 · Python 3.11.9 (`.venv`) · `pytest 9.2.0` · `pytest-cov 7.1.0` · `coverage 7.18.0`

## Execution Command

```powershell
.\.venv\Scripts\python.exe -m pytest --cov=src/churn_prediction --cov-report=term-missing --cov-report=html --cov-report=xml -v
```

## Summary

- **Tests Collected / Passed / Failed / Skipped:** 80 / 80 / 0 / 0
- **Warnings:** 1 (`scipy.optimize` L-BFGS-B `disp`/`iprint` deprecation warning from `scikit-learn`)
- **Total Statement Coverage:** **78%** (619 statements, 135 missed)
- **HTML Report:** [`htmlcov/index.html`](../htmlcov/index.html)
- **XML Report:** [`coverage.xml`](../coverage.xml)

## Per-Module Coverage

| Module | Stmts | Miss | Cover | Uncovered Lines |
| :--- | ---: | ---: | ---: | :--- |
| `src/churn_prediction/__init__.py` | 2 | 0 | **100%** | — |
| `src/churn_prediction/config.py` | 8 | 0 | **100%** | — |
| `src/churn_prediction/preprocessing.py` | 34 | 0 | **100%** | — |
| `src/churn_prediction/reporting.py` | 49 | 1 | **98%** | 87 |
| `src/churn_prediction/batch_predict.py` | 30 | 1 | **97%** | 31 |
| `src/churn_prediction/data_loader.py` | 40 | 3 | **92%** | 18, 35, 41 |
| `src/churn_prediction/predict.py` | 73 | 6 | **92%** | 37, 40, 42, 121, 127, 130 |
| `src/churn_prediction/upload.py` | 133 | 12 | **91%** | 49-50, 52, 61-63, 66, 70, 92, 94, 119, 123, 156 |
| `src/churn_prediction/segmentation.py` | 41 | 4 | **90%** | 15-16, 38, 43 |
| `src/churn_prediction/artifacts.py` | 52 | 9 | **83%** | 31, 38, 75-82 |
| `src/churn_prediction/model.py` | 11 | 2 | **82%** | 9-10 |
| `src/churn_prediction/evaluate.py` | 73 | 24 | **67%** | 14, 18, 29, 35, 89-109 |
| `src/churn_prediction/train.py` | 73 | 73 | **0%** | 2-128 |
| **TOTAL** | **619** | **135** | **78%** | — |

## Critical Uncovered Paths & Limitations

1. **`train.py` (0%):** The end-to-end training CLI (`train()`) is intentionally not executed in unit tests so production model artifacts (`models/`) and evaluation reports (`results/`) are never overwritten and TensorFlow training does not slow down CI. CLI `--help` is verified separately.
2. **`evaluate.py` (67%, lines 89–109):** `save_training_history_plot()` requires a Keras `History` object from full ANN training.
3. **`artifacts.py` (83%, lines 31, 38, 75–82):** `ann` Keras `.keras` save/load branches are not exercised in unit tests because the selected production model is `sklearn` (`Gradient Boosting`).
4. **`app/streamlit_app.py`:** Excluded from `--cov=src/churn_prediction` scope by design; UI flows are tested via `streamlit.testing.v1.AppTest` in `tests/test_streamlit_app.py` and real-browser Playwright verification.

## Coverage Improvements Made

Added 5 targeted regression tests (raising total tests from 75 to 80 and coverage from 72% to 78%):
- `tests/test_model.py`: Added `test_build_ann_rejects_non_positive_input_features` and `test_build_ann_constructs_compiled_binary_classifier` (`model.py` 0% -> 82%).
- `tests/test_preprocessing.py`: Added `test_split_and_preprocess_rejects_empty_features_and_unsupported_dtypes` (`preprocessing.py` 94% -> 100%).
- `tests/test_evaluate.py`: Added `test_save_evaluation_plots_writes_three_pngs` (`evaluate.py` 45% -> 67%).
- `tests/test_predict.py`: Added `test_predict_batch_validates_inputs_columns_and_threshold` (`predict.py` 79% -> 92%).

## Final Coverage Status

**PASS** — 80/80 tests passed with 78% statement coverage across `src/churn_prediction/`.
