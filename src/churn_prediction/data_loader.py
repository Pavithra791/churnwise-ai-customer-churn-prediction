"""Local dataset loading and validation."""
from pathlib import Path
import zipfile
import pandas as pd
from .config import TARGET_COLUMN


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load an Excel/CSV file, or locate the expected Excel file in a ZIP."""
    source = Path(path).expanduser()
    if not source.exists():
        raise FileNotFoundError(f"Dataset not found: {source}. See data/README.md.")
    suffix = source.suffix.lower()
    if suffix == ".zip":
        with zipfile.ZipFile(source) as archive:
            matches = [n for n in archive.namelist() if Path(n).name.lower() == "telco_customer_churn.xlsx"]
            if not matches:
                raise ValueError("ZIP does not contain Telco_customer_churn.xlsx.")
            if len(matches) > 1:
                raise ValueError("ZIP archive contains multiple Telco_customer_churn.xlsx files.")
            import io
            frame = pd.read_excel(io.BytesIO(archive.read(matches[0])))
    elif suffix in {".xlsx", ".xls"}:
        frame = pd.read_excel(source)
    elif suffix == ".csv":
        frame = pd.read_csv(source)
    else:
        raise ValueError("Unsupported dataset format. Use .xlsx, .xls, .csv, or .zip.")
    validate_dataset(frame)
    return frame


def validate_dataset(frame: pd.DataFrame) -> None:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Dataset is empty or is not a pandas DataFrame.")
    required = {TARGET_COLUMN}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing required target column(s): {sorted(missing)}")
    if frame[TARGET_COLUMN].isna().any():
        raise ValueError(f"Target column '{TARGET_COLUMN}' contains missing values.")
    numeric_target = pd.to_numeric(frame[TARGET_COLUMN], errors="coerce")
    if numeric_target.isna().any():
        raise ValueError(f"'{TARGET_COLUMN}' must contain only numeric binary labels 0 and 1.")
    values = set(numeric_target.unique())
    if values != {0, 1}:
        raise ValueError(f"'{TARGET_COLUMN}' must contain both binary labels 0 and 1; found {values}.")
