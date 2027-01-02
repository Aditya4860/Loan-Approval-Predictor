import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from loan_predictor import config
from loan_predictor.features import safe_ratio

TARGET = "default payment next month"
CREDIT_LIMIT = "LIMIT_BAL"
EDUCATION = "EDUCATION"
SEX = "SEX"
SEX_LABELS = {1: "Male", 2: "Female"}
DELAY_COLUMNS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLUMNS = [f"BILL_AMT{month}" for month in range(1, 7)]
PAYMENT_COLUMNS = [f"PAY_AMT{month}" for month in range(1, 7)]
MODEL_COLUMNS = [CREDIT_LIMIT, EDUCATION, *DELAY_COLUMNS, *BILL_COLUMNS, *PAYMENT_COLUMNS]
EXCLUDED_COLUMNS = [SEX, "MARRIAGE", "AGE"]
ALL_COLUMNS = ["ID", *MODEL_COLUMNS, *EXCLUDED_COLUMNS, TARGET]
DOCUMENTED_EDUCATION = [1, 2, 3, 4]
OTHER_EDUCATION = 4

LATEST_UTILISATION = "latest_utilisation"
MEAN_UTILISATION = "mean_utilisation"
PAID_SHARE = "paid_share"
MONTHS_LATE = "months_late"
WORST_DELAY = "worst_delay"
AMOUNT_COLUMNS = [CREDIT_LIMIT, *BILL_COLUMNS, *PAYMENT_COLUMNS]
RATIO_COLUMNS = [LATEST_UTILISATION, MEAN_UTILISATION, PAID_SHARE]
BEHAVIOUR_COLUMNS = [*DELAY_COLUMNS, *RATIO_COLUMNS, MONTHS_LATE, WORST_DELAY]
RATIO_CAP = 10.0


def verified(content: bytes, expected_sha256: str) -> bytes:
    """Return the content unchanged, or fail when it is not the file the results came from."""
    actual = hashlib.sha256(content).hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"Unexpected dataset content: SHA-256 {actual}, not {expected_sha256}.")
    return content


def fetch_archive(
    path: Path = config.CREDIT_CARD_ARCHIVE_PATH,
    url: str = config.CREDIT_CARD_URL,
    expected_sha256: str = config.CREDIT_CARD_SHA256,
) -> Path:
    """Download the UCI archive once and check its content on every use."""
    if path.exists():
        verified(path.read_bytes(), expected_sha256)
        return path
    with urllib.request.urlopen(url, timeout=config.DOWNLOAD_TIMEOUT_SECONDS) as response:
        content = verified(response.read(), expected_sha256)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def read_archive(path: Path) -> pd.DataFrame:
    """Read the single Excel sheet inside the UCI archive."""
    with zipfile.ZipFile(path) as archive:
        workbook = next(name for name in archive.namelist() if name.endswith(".xls"))
        frame = pd.read_excel(io.BytesIO(archive.read(workbook)), header=1)
    missing = sorted(set(ALL_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"The dataset is missing the columns {missing}.")
    return frame


def drop_repeated_clients(frame: pd.DataFrame) -> pd.DataFrame:
    """Remove clients identical in every column but the ID, so none can sit on both split sides."""
    return frame.drop(columns="ID").drop_duplicates(ignore_index=True)


def split_clients(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified training and test clients, with the project's test size and seed."""
    train, test = train_test_split(
        frame,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_SEED,
        stratify=frame[TARGET],
    )
    return train, test


def model_inputs(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Inputs without sex, marital status or age, and the default indicator."""
    return frame[MODEL_COLUMNS].copy(), frame[TARGET].astype(int).rename("is_high_risk")


def add_repayment_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Group undocumented education codes and add utilisation, repayment and lateness features."""
    featured = frame.copy()
    documented = featured[EDUCATION].isin(DOCUMENTED_EDUCATION)
    featured[EDUCATION] = featured[EDUCATION].where(documented, OTHER_EDUCATION)
    owed = featured[BILL_COLUMNS].clip(lower=0)
    limit = featured[CREDIT_LIMIT]
    featured[LATEST_UTILISATION] = safe_ratio(owed[BILL_COLUMNS[0]], limit, RATIO_CAP)
    featured[MEAN_UTILISATION] = safe_ratio(owed.mean(axis=1), limit, RATIO_CAP)
    featured[PAID_SHARE] = safe_ratio(
        featured[PAYMENT_COLUMNS].sum(axis=1), owed.sum(axis=1), RATIO_CAP
    )
    featured[MONTHS_LATE] = (featured[DELAY_COLUMNS] > 0).sum(axis=1)
    featured[WORST_DELAY] = featured[DELAY_COLUMNS].max(axis=1)
    return featured


def signed_log(values: pd.DataFrame) -> pd.DataFrame:
    """Log scale that keeps the sign, because overpaid bills are negative."""
    return np.sign(values) * np.log1p(np.abs(values))


def build_credit_card_preprocessor() -> Pipeline:
    """Feature engineering and encoding for the credit card data, fitted on training rows only."""
    amounts = Pipeline(
        [
            ("log", FunctionTransformer(signed_log, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]
    )
    encoder = ColumnTransformer(
        [
            ("amounts", amounts, AMOUNT_COLUMNS),
            ("behaviour", StandardScaler(), BEHAVIOUR_COLUMNS),
            (
                "education",
                OneHotEncoder(categories=[DOCUMENTED_EDUCATION], sparse_output=False),
                [EDUCATION],
            ),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline(
        [("engineer", FunctionTransformer(add_repayment_features)), ("encode", encoder)]
    ).set_output(transform="pandas")
