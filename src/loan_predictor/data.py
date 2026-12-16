import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from loan_predictor import config

RAW_DTYPES = {config.DEPENDENTS: "str", config.CREDIT_HISTORY: "float64"}


def load_raw_data(path: Path = config.RAW_DATA_PATH) -> pd.DataFrame:
    """Read the original loan applications CSV; the file itself is never modified."""
    return pd.read_csv(path, dtype=RAW_DTYPES)


def encode_target(status: pd.Series) -> pd.Series:
    """Map Loan_Status to 1 for high-risk (rejected) and 0 for approved applications."""
    return (status == config.REJECTED_LABEL).astype(int).rename("is_high_risk")


def create_split_indices(
    frame: pd.DataFrame,
    test_size: float = config.TEST_SIZE,
    seed: int = config.RANDOM_SEED,
) -> dict[str, list[int]]:
    """Return sorted row positions of a stratified train and test split."""
    positions = np.arange(len(frame))
    train_positions, test_positions = train_test_split(
        positions,
        test_size=test_size,
        random_state=seed,
        stratify=frame[config.TARGET_COLUMN],
    )
    return {"train": sorted(train_positions.tolist()), "test": sorted(test_positions.tolist())}


def save_split_indices(indices: dict[str, list[int]], path: Path) -> None:
    """Persist split positions as JSON so every later step reuses the identical split."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": config.RANDOM_SEED,
        "test_size": config.TEST_SIZE,
        "stratified_on": config.TARGET_COLUMN,
        **indices,
    }
    path.write_text(json.dumps(payload))


def load_split_indices(path: Path = config.SPLIT_INDICES_PATH) -> dict[str, list[int]]:
    """Load previously saved split positions."""
    payload = json.loads(path.read_text())
    return {"train": payload["train"], "test": payload["test"]}


def ensure_split_indices(
    frame: pd.DataFrame, path: Path = config.SPLIT_INDICES_PATH
) -> dict[str, list[int]]:
    """Load the saved split, creating it only if it does not exist yet."""
    if not path.exists():
        save_split_indices(create_split_indices(frame), path)
    indices = load_split_indices(path)
    if len(indices["train"]) + len(indices["test"]) != len(frame):
        raise ValueError(f"Split file {path} does not match a dataset of {len(frame)} rows.")
    if set(indices["train"]) & set(indices["test"]):
        raise ValueError(f"Split file {path} has rows in both train and test.")
    return indices


def drop_duplicate_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Remove exact duplicate rows, keeping the first occurrence."""
    return frame.drop_duplicates(keep="first")


def split_features_target(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate model inputs from the encoded target."""
    return frame[config.FEATURE_COLUMNS].copy(), encode_target(frame[config.TARGET_COLUMN])


def load_training_frame(raw_path: Path = config.RAW_DATA_PATH) -> pd.DataFrame:
    """Return the deduplicated training rows; the test rows are never loaded here."""
    raw = load_raw_data(raw_path)
    indices = ensure_split_indices(raw)
    return drop_duplicate_rows(raw.iloc[indices["train"]])


def sample_applicants(rows: int = config.SAMPLE_APPLICANT_ROWS) -> pd.DataFrame:
    """Example applicants for demos and batch scoring, drawn from the training split only."""
    training = load_training_frame()
    sample = training.sample(rows, random_state=config.RANDOM_SEED)
    return sample[config.FEATURE_COLUMNS].reset_index(drop=True)


def load_test_frame(raw_path: Path = config.RAW_DATA_PATH) -> pd.DataFrame:
    """Return the held-out test rows; only final evaluation should call this."""
    raw = load_raw_data(raw_path)
    indices = ensure_split_indices(raw)
    return raw.iloc[indices["test"]]
