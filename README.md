# Customer Churn Prediction Using Deep Learning

**ChurnWise AI** is a reproducible Python project for predicting customer churn using the Telco Customer Churn dataset. It combines an Artificial Neural Network (ANN), classical machine learning models, leakage-aware preprocessing, model evaluation, and a local Streamlit dashboard.

The original academic Jupyter notebook is preserved under `notebooks/`. Its saved cell outputs were cleared before publication to avoid embedding customer rows and temporary runtime links.

The modular Python implementation under `src/churn_prediction/` and the Streamlit application under `app/streamlit_app.py` form the primary workflow.

## Problem Statement

Customer churn reduces recurring revenue and increases customer-acquisition costs. Identifying customers who are likely to leave enables businesses to prioritize retention activities.

Churn prediction is an imbalanced classification problem. Therefore, evaluating a model using accuracy alone can be misleading. Precision, recall, F1-score, ROC-AUC, and PR-AUC provide a more informative assessment of predictive performance.

## Solution

This project implements an end-to-end customer churn prediction pipeline.

The pipeline:

1. Loads and validates the Telco Customer Churn dataset.
2. Performs a stratified 70% / 15% / 15% train, validation, and test split.
3. Fits numeric and categorical preprocessing only on the training split to prevent data leakage.
4. Trains an Artificial Neural Network alongside Logistic Regression and Gradient Boosting models.
5. Compares candidate models using validation PR-AUC.
6. Tunes the classification threshold using validation F1-score.
7. Evaluates the selected model once on the held-out test split.
8. Saves model artifacts, metadata, and input schema information.
9. Provides validated Python inference and a local Streamlit dashboard.

The deployment model is selected based on validation performance rather than assuming that the neural network must be the best-performing model.

## Features

- Excel (`.xlsx`, `.xls`), CSV, and ZIP dataset loading with schema and binary-target validation.
- Stratified 70% / 15% / 15% train, validation, and test split using `random_state=42`.
- Leakage-aware preprocessing fitted only on the training split.
- Median imputation and standard scaling for numeric features.
- Most-frequent imputation and one-hot encoding for categorical features.
- TensorFlow/Keras Artificial Neural Network with dropout and early stopping.
- Logistic Regression and Gradient Boosting baseline comparisons.
- Validation-only model selection ranked by PR-AUC.
- Validation-only F1-based decision threshold tuning.
- Final evaluation on the held-out test dataset.
- Saved evaluation reports and confusion matrix, ROC, precision-recall, and ANN training-history plots.
- Model artifact persistence and input schema validation.
- Validated single-customer Python inference.
- Local Streamlit dashboard with individual predictions, bulk analysis, risk segmentation, model performance, and report downloads.
- Automated unit and regression tests.

## Technology Stack

| Category | Technology |
|---|---|
| Programming language | Python 3.11 |
| Deep learning | TensorFlow / Keras 2.16.1 |
| Machine learning | scikit-learn 1.5.2 |
| Data processing | pandas, NumPy |
| Data loading | openpyxl |
| Model persistence | joblib |
| Visualization | matplotlib |
| Web application | Streamlit 1.44.1 |
| Testing | pytest |
| Version control | Git and GitHub |

## System Architecture

```mermaid
flowchart TD
    A[Telco Churn Dataset] --> B[Dataset Validation]
    B --> C[Stratified Train / Validation / Test Split]
    C --> D[Training-Only Preprocessing]
    D --> E[ANN, Logistic Regression, Gradient Boosting]
    E --> F[Validation PR-AUC Model Selection]
    F --> G[Validation F1 Threshold Tuning]
    G --> H[Final Test Evaluation]
    F --> I[Selected Model and Preprocessing Artifacts]
    I --> J[Python Inference API]
    I --> K[Local Streamlit Dashboard]
```

## Repository Structure

```text
customer-churn-prediction-deep-learning/
├── app/
│   └── streamlit_app.py
├── data/
│   └── README.md
├── docs/
│   ├── CODE_COVERAGE_REPORT.md
│   ├── FINAL_TECHNICAL_AUDIT.md
│   ├── FINAL_VERIFICATION_REPORT.md
│   ├── audit_summary.json
│   └── verification/
│       └── browser/
│           ├── 01_dashboard.png
│           ├── 02_customer_prediction_form.png
│           ├── 03_customer_prediction_result.png
│           ├── 04_bulk_customer_analysis.png
│           ├── 05_bulk_upload_results.png
│           ├── 06_customer_segmentation.png
│           ├── 07_model_performance.png
│           ├── 08_about_project.png
│           └── 09_downloads_verified.png
├── models/
│   ├── input_schema.json
│   ├── metadata.json
│   ├── preprocessor.joblib
│   ├── selected_baseline.joblib
│   └── .gitkeep
├── notebooks/
│   └── Customer_Churn_Prediction_Deep_Learning.ipynb
├── results/
│   └── .gitkeep
├── src/
│   └── churn_prediction/
│       ├── __init__.py
│       ├── artifacts.py
│       ├── batch_predict.py
│       ├── config.py
│       ├── data_loader.py
│       ├── evaluate.py
│       ├── model.py
│       ├── predict.py
│       ├── preprocessing.py
│       ├── reporting.py
│       ├── segmentation.py
│       ├── train.py
│       └── upload.py
├── tests/
│   ├── test_artifacts.py
│   ├── test_batch_predict.py
│   ├── test_data_loader.py
│   ├── test_evaluate.py
│   ├── test_model.py
│   ├── test_predict.py
│   ├── test_preprocessing.py
│   ├── test_reporting.py
│   ├── test_segmentation.py
│   ├── test_streamlit_app.py
│   └── test_upload.py
├── .streamlit/
│   └── config.toml
├── .gitignore
├── LICENSE
├── pyproject.toml
├── README.md
└── requirements.txt
```

## Installation

### Requirements

- Windows 11 or another supported Python environment.
- Python 3.11 (recommended).
- Git.
- The project dataset, obtained separately.

Python 3.11 is recommended for compatibility with TensorFlow 2.16.1.

### 1. Clone the repository

```powershell
git clone https://github.com/Pavithra791/churnwise-ai-customer-churn-prediction.git

cd churnwise-ai-customer-churn-prediction
```

### 2. Create a virtual environment

```powershell
py -3.11 -m venv .venv
```

### 3. Activate the environment

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again.

### 4. Install dependencies

```powershell
python -m pip install --upgrade pip

pip install -r requirements.txt

pip install -e .
```

## Dataset Setup

The dataset is not included in this repository. This avoids redistributing third-party data and committing unnecessary dataset files.

1. Obtain the Telco Customer Churn dataset (`Telco_customer_churn.xlsx`) from its original source.
2. Review the dataset's license and usage terms.
3. Place the dataset inside the `data/` directory.
4. Alternatively, provide the dataset path directly through the training command.

Example:

```text
data/
└── Telco_customer_churn.xlsx
```

Supported training dataset formats include `.xlsx`, `.xls`, `.csv`, and `.zip`.

See [`data/README.md`](data/README.md) for dataset setup details.

## Model Training

Run the training pipeline from the project root:

```powershell
python -m churn_prediction.train --data .\data\Telco_customer_churn.xlsx
```

Optional training parameters:

```powershell
python -m churn_prediction.train --data .\data\Telco_customer_churn.xlsx --epochs 100 --batch-size 32
```

The pipeline performs preprocessing, model training, validation-based model selection, threshold tuning, and final test evaluation.

### Model Selection Strategy

The candidate models are:

- Artificial Neural Network (ANN).
- Logistic Regression.
- Gradient Boosting.

The selected model is determined using validation PR-AUC. The classification threshold is tuned using validation F1-score.

The test dataset is reserved for the final evaluation after model selection and threshold tuning.

### Model Artifacts

Training generates model artifacts in `models/` and evaluation outputs in `results/`.

The repository intentionally tracks the approved production inference artifacts:

- `selected_baseline.joblib`
- `preprocessor.joblib`
- `metadata.json`
- `input_schema.json`

Other generated training artifacts, temporary files, and evaluation plots are excluded through `.gitignore`.

## Python Prediction API

The project provides validated single-customer inference through `predict_customer_churn`.

After training, use the following example:

```powershell
python -c "import json, pandas as pd; from pathlib import Path; from churn_prediction.artifacts import load_artifacts; from churn_prediction.predict import predict_customer_churn; model, prep, meta = load_artifacts('models'); schema = json.loads(Path('models/input_schema.json').read_text(encoding='utf-8')); row = {k: v['default'] for k, v in schema.items()}; print(predict_customer_churn(pd.DataFrame([row]), preprocessor=prep, model=model, threshold=meta['threshold']))"
```

The inference helper validates input data and uses the saved preprocessing pipeline and selected model.

## Run the Streamlit Dashboard

The local ChurnWise AI dashboard provides an interactive interface for customer churn prediction and analysis.

Start the application from the project root:

```powershell
python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

Open the application:

```text
http://127.0.0.1:8501
```

To use an alternative port, such as 8502:

```powershell
python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port 8502
```

Then open:

```text
http://127.0.0.1:8502
```

The dashboard includes the following sections.

### 1. Dashboard

Displays key evaluation metrics and an overview of the churn prediction model.

### 2. Customer Prediction

Provides a form for entering individual customer details and obtaining:

- Predicted churn status.
- Churn probability.
- Saved classification threshold.
- Selected model information.

### 3. Bulk Customer Analysis

Supports CSV and XLSX uploads for batch prediction.

Features include:

- File validation and preview.
- Input schema validation.
- Duplicate customer ID handling.
- Batch churn prediction.
- Customer risk classification.
- CSV and Excel report downloads.

### 4. Customer Segmentation

Groups customers into High, Medium, and Low churn-risk categories using configurable probability boundaries.

### 5. Model Performance

Displays saved test metrics, validation model comparisons, and evaluation plots.

### 6. About Project

Provides an overview of the project architecture, preprocessing workflow, technology stack, and security configuration.

## Bulk Upload Dataset Contract

Bulk uploads must contain the following 19 model input features with the exact column names and allowed categories defined in `models/input_schema.json`.

```text
Gender
Senior Citizen
Partner
Dependents
Tenure Months
Phone Service
Multiple Lines
Internet Service
Online Security
Online Backup
Device Protection
Tech Support
Streaming TV
Streaming Movies
Contract
Paperless Billing
Payment Method
Monthly Charges
Total Charges
```

`CustomerID` and `CustomerName` are optional identifiers.

If neither identifier is present, the application adds a generated `Row Reference`.

Additional columns and identifiers are retained in the output but are not passed to the model.

Numeric values must be finite and non-negative. `Tenure Months` must be a whole number.

Required values and categorical choices are validated row by row. Missing customer values are not imputed during upload analysis, and the saved preprocessing pipeline is never refitted.

### Upload Formats and Limits

- CSV: UTF-8, UTF-8 with BOM, or Windows-1252 fallback.
- Excel: `.xlsx`.
- Default maximum upload size: 20 MB.
- Default maximum row count: 50,000 rows.

Upload limits can be configured using `server.maxUploadSize` in `.streamlit/config.toml` and the `CHURN_MAX_UPLOAD_MB` / `CHURN_MAX_ROWS` environment variables.

Uploaded data and generated reports remain in memory for the active local Streamlit session. They are not written to project files.

## Prediction Threshold and Business Risk Bands

The saved model classification threshold is currently approximately `0.33`, read from `models/metadata.json`.

This threshold determines whether a customer is classified as:

- Likely to Churn.
- Likely to Stay.

Business risk segmentation uses separate configurable probability boundaries:

| Risk Category | Probability |
|---|---|
| Low Risk | Below 0.30 |
| Medium Risk | 0.30 to below 0.70 |
| High Risk | 0.70 or above |

These are initial operational risk bands, not statistically optimized business cutoffs.

The Excel export includes:

- Summary.
- All Customers.
- High Risk.
- Medium Risk.
- Low Risk.
- Invalid Records.

Duplicate rows are also included in a separate audit worksheet when present.

CSV downloads are available for complete results, individual risk segments, validation failures, and summary information.

## Evaluation Results

The local training and evaluation workflow was executed on the Telco Customer Churn dataset containing 7,043 records.

### Dataset Split

| Dataset | Records | Percentage |
|---|---:|---:|
| Training | 4,930 | 70% |
| Validation | 1,056 | 15% |
| Testing | 1,057 | 15% |
| **Total** | **7,043** | **100%** |

### Validation Model Comparison

Candidate models were compared using the validation split. Model selection was ranked by validation PR-AUC.

The following results use the default classification threshold of 0.50.

| Model | Validation Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **Gradient Boosting (Selected)** | **78.98%** | **61.79%** | 54.29% | 57.79% | **84.97%** | **64.59%** |
| Logistic Regression | 73.77% | 50.33% | **81.43%** | 62.21% | 84.88% | 63.61% |
| ANN | 75.00% | 51.85% | 80.00% | **62.92%** | 84.93% | 63.23% |

### Why Gradient Boosting Was Selected

Although the project includes an Artificial Neural Network, Gradient Boosting achieved the highest validation PR-AUC among the evaluated candidates.

The deployment model was therefore selected using the predefined validation-based model selection strategy rather than assuming the ANN would perform best.

This is an important distinction: the project explores deep learning while also evaluating whether a classical machine learning model is more suitable for the available structured tabular data.

### Final Held-Out Test Evaluation

After selecting Gradient Boosting using validation PR-AUC, the classification threshold was tuned on the validation split to maximize F1-score.

- Selected model: Gradient Boosting.
- Selected threshold: `0.33`.
- Validation F1-score at selected threshold: `65.36%`.

The frozen model and threshold were then evaluated once on the held-out test split.

| Metric | Final Test Result |
|---|---:|
| Accuracy | **79.38%** |
| Precision | **59.13%** |
| Recall | **72.60%** |
| F1-score | **65.18%** |
| ROC-AUC | **85.25%** |
| PR-AUC | **67.68%** |

These results represent the reported evaluation of this dataset and experimental setup. They should not be interpreted as guaranteed performance on new customer populations.

### Notebook and Modular Pipeline

The original academic notebook under `notebooks/` is preserved as an academic record.

Its earlier exploratory comparison evaluated models on the test split. Therefore, the modular implementation under `src/churn_prediction/` should be treated as the authoritative implementation for the validation-based model selection and final evaluation workflow.

## Testing

Run the automated test suite from the repository root:

```powershell
python -m pytest -v
```

Verify the training CLI:

```powershell
python -m churn_prediction.train --help
```

Verify the package import:

```powershell
python -c "import churn_prediction; print('Package import successful')"
```

The test suite covers:

- Dataset loading and validation.
- Stratified data splitting.
- Preprocessing.
- Model evaluation and metric calculation.
- Threshold tuning.
- Model artifact saving and loading.
- Prediction input and output validation.
- Batch prediction.
- Customer segmentation.
- Report generation.
- Streamlit dashboard and upload functionality.

See `docs/FINAL_VERIFICATION_REPORT.md` and `docs/CODE_COVERAGE_REPORT.md` for the project verification and coverage reports.

## Security and Responsible Use

- Never commit `.env` files, credentials, private customer data, unapproved model binaries, or unlicensed datasets.
- Only the approved production inference artifacts listed in this README are intentionally tracked.
- Treat serialized `.joblib` and `.keras` artifacts as trusted code. Loading an untrusted serialized artifact can execute arbitrary code.
- The Streamlit application binds to `127.0.0.1` by default.
- Anonymous Streamlit usage statistics are disabled in `.streamlit/config.toml`.
- Bulk uploads are processed locally and retained in Streamlit session memory. The application does not write uploaded customer files or generated reports to disk or send customer data to external APIs.
- Clear the browser session when finished, and do not use shared or untrusted machines for sensitive customer data.
- The local application does not include authentication. Do not expose it to a public or shared network without a separate security and privacy design.
- Churn probability is an estimate, not a certainty. Validate model calibration, fairness, and business thresholds before real-world use.

## Limitations

- Bulk analysis is local-session processing, not a multi-user database-backed service.
- The project does not include a database, authentication system, or production API server.
- Threshold tuning optimizes F1-score uniformly. Real retention campaigns may require a different objective based on recall, intervention cost, or expected customer lifetime value.
- Model performance depends on dataset provenance, feature schema consistency, and dependency versions.
- Evaluation results on one dataset do not guarantee generalization to other customer populations.

## Future Improvements

Potential extensions include:

- Local and global model explainability using SHAP feature attributions.
- K-fold cross-validation.
- Probability calibration analysis.
- Data-drift monitoring.
- Subgroup fairness evaluation.
- A FastAPI inference service with structured logging.
- Automated model monitoring and retraining workflows.

## Author

**Pavithra**

GitHub: [Pavithra791](https://github.com/Pavithra791)

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
