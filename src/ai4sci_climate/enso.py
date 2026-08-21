"""Data and evaluation helpers for the Nino 3.4 forecasting notebook."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

NOAA_NINO34_PAGE = "https://psl.noaa.gov/data/timeseries/month/Nino34/"
NOAA_NINO34_URL = (
    "https://psl.noaa.gov/data/timeseries/month/data/nino34.long.anom.csv"
)
DEFAULT_CACHE_PATH = Path("data/raw/nino34.long.anom.csv")


def parse_nino34_csv(text: str) -> pd.DataFrame:
    """Parse and validate NOAA's two-column Nino 3.4 anomaly CSV.

    NOAA's descriptive header documents -99.99 as missing, while the file can
    also contain -9999 future placeholders. Values below -90 C are therefore
    treated as missing before validating the observed monthly record.
    """
    frame = pd.read_csv(
        StringIO(text),
        skiprows=1,
        names=["date", "nino34"],
        skipinitialspace=True,
    )
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["nino34"] = pd.to_numeric(frame["nino34"], errors="coerce")
    frame.loc[frame["nino34"] <= -90, "nino34"] = np.nan
    frame = frame.dropna().sort_values("date").reset_index(drop=True)

    if frame.empty:
        raise ValueError("NOAA CSV contained no valid observations.")
    if frame["date"].duplicated().any():
        raise ValueError("NOAA CSV contains duplicate months.")
    if not frame["date"].dt.is_month_start.all():
        raise ValueError("NOAA dates must be the first day of each month.")

    observed_months = frame["date"].dt.to_period("M")
    expected_months = pd.period_range(
        observed_months.iloc[0], observed_months.iloc[-1], freq="M"
    )
    if not observed_months.reset_index(drop=True).equals(pd.Series(expected_months)):
        raise ValueError("NOAA observations are not a continuous monthly series.")

    return frame


def load_nino34(
    cache_path: str | Path = DEFAULT_CACHE_PATH,
    *,
    refresh: bool = False,
    timeout: int = 30,
) -> pd.DataFrame:
    """Load Nino 3.4 anomalies, downloading and caching them when necessary."""
    path = Path(cache_path)
    if refresh or not path.exists():
        try:
            with urlopen(NOAA_NINO34_URL, timeout=timeout) as response:  # noqa: S310
                text = response.read().decode("utf-8")
        except (OSError, URLError) as error:
            raise RuntimeError(
                "Could not download NOAA Nino 3.4 data. Check your network, or "
                f"place the CSV at {path}."
            ) from error

        # Validate the response before saving it as the local cache.
        frame = parse_nino34_csv(text)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        metadata = {
            "source_page": NOAA_NINO34_PAGE,
            "download_url": NOAA_NINO34_URL,
            "retrieved_at_utc": datetime.now(UTC).isoformat(),
            "first_observation": frame["date"].min().date().isoformat(),
            "last_observation": frame["date"].max().date().isoformat(),
        }
        path.with_suffix(".metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        return frame

    return parse_nino34_csv(path.read_text(encoding="utf-8"))


def make_supervised(
    observations: pd.DataFrame,
    *,
    n_lags: int = 12,
    horizon: int = 3,
    start: str = "1950-01-01",
) -> pd.DataFrame:
    """Build a leakage-safe table for forecasting ``horizon`` months ahead.

    ``issue_date`` is the latest month known to the model. ``lag_0`` is the
    anomaly on that date, and ``target_date`` is exactly ``horizon`` months
    later. Target-month sine and cosine are known calendar features.
    """
    if n_lags < 1:
        raise ValueError("n_lags must be at least 1.")
    if horizon < 1:
        raise ValueError("horizon must be at least 1.")
    required = {"date", "nino34"}
    if not required.issubset(observations.columns):
        raise ValueError("observations must contain date and nino34 columns.")

    series = observations.copy().sort_values("date").reset_index(drop=True)
    series["date"] = pd.to_datetime(series["date"])
    samples = pd.DataFrame({"issue_date": series["date"]})
    for lag in range(n_lags):
        samples[f"lag_{lag}"] = series["nino34"].shift(lag)

    samples["target_date"] = series["date"].shift(-horizon)
    samples["target"] = series["nino34"].shift(-horizon)
    angle = 2 * np.pi * samples["target_date"].dt.month / 12
    samples["target_month_sin"] = np.sin(angle)
    samples["target_month_cos"] = np.cos(angle)

    samples = samples.loc[samples["issue_date"] >= pd.Timestamp(start)]
    return samples.dropna().reset_index(drop=True)


def split_by_target_date(
    samples: pd.DataFrame,
    *,
    train_end: str = "2005-12-01",
    validation_end: str = "2015-12-01",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create chronological train, validation, and untouched test splits."""
    train_end_date = pd.Timestamp(train_end)
    validation_end_date = pd.Timestamp(validation_end)
    if train_end_date >= validation_end_date:
        raise ValueError("train_end must be earlier than validation_end.")

    train = samples.loc[samples["target_date"] <= train_end_date].copy()
    validation = samples.loc[
        (samples["target_date"] > train_end_date)
        & (samples["target_date"] <= validation_end_date)
    ].copy()
    test = samples.loc[samples["target_date"] > validation_end_date].copy()

    if train.empty or validation.empty or test.empty:
        raise ValueError("Each chronological split must contain observations.")
    return train, validation, test


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Return complementary regression metrics for a forecast."""
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    if actual.shape != predicted.shape:
        raise ValueError("y_true and y_pred must have identical shapes.")
    if actual.size < 2:
        raise ValueError("At least two predictions are required.")

    if np.isclose(np.std(actual), 0) or np.isclose(np.std(predicted), 0):
        # Correlation is mathematically undefined for a constant series.
        correlation = float("nan")
    else:
        correlation = float(np.corrcoef(actual, predicted)[0, 1])
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "Correlation": correlation,
    }
