"""Leakage-aware split and preprocessing pipeline."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .config import DROP_COLUMNS, RANDOM_SEED, TARGET_COLUMN


def split_and_preprocess(frame: pd.DataFrame):
    """Return raw splits, labels, fitted preprocessor, and transformed arrays."""
    data = frame.copy()
    if "Total Charges" in data.columns:
        data["Total Charges"] = pd.to_numeric(data["Total Charges"], errors="coerce")
    y = pd.to_numeric(data[TARGET_COLUMN], errors="raise").astype("int32")
    X = data.drop(columns=DROP_COLUMNS, errors="ignore")
    if X.empty:
        raise ValueError("No usable input features remain after dropping identifiers/leakage columns.")

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=RANDOM_SEED, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=RANDOM_SEED, stratify=y_temp
    )

    numeric_cols = X_train.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = X_train.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    unsupported = [c for c in X_train.columns if c not in numeric_cols + categorical_cols]
    if unsupported:
        raise TypeError(f"Unsupported feature data types in columns: {unsupported}")

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    transformers = []
    if numeric_cols:
        transformers.append(("num", numeric_pipeline, numeric_cols))
    if categorical_cols:
        transformers.append(("cat", categorical_pipeline, categorical_cols))
    preprocessor = ColumnTransformer(transformers, remainder="drop")

    train_array = preprocessor.fit_transform(X_train).astype("float32")
    val_array = preprocessor.transform(X_val).astype("float32")
    test_array = preprocessor.transform(X_test).astype("float32")
    return {
        "X_train": X_train, "X_val": X_val, "X_test": X_test,
        "y_train": y_train, "y_val": y_val, "y_test": y_test,
        "preprocessor": preprocessor,
        "X_train_processed": train_array,
        "X_val_processed": val_array,
        "X_test_processed": test_array,
    }
