from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ai4sci_climate.enso import (
    evaluate_predictions,
    make_supervised,
    parse_nino34_csv,
    split_by_target_date,
)


def test_parser_removes_both_missing_value_conventions() -> None:
    text = """Date, NINA34 missing value -99.99
2000-01-01, 0.1
2000-02-01, -99.99
2000-02-01, 0.2
2000-03-01, -9999
2000-03-01, 0.3
"""

    frame = parse_nino34_csv(text)

    assert frame["nino34"].tolist() == [0.1, 0.2, 0.3]
    assert frame["date"].dt.strftime("%Y-%m").tolist() == [
        "2000-01",
        "2000-02",
        "2000-03",
    ]


def test_parser_rejects_a_gap_in_observed_months() -> None:
    text = """Date, NINA34 missing value -99.99
2000-01-01, 0.1
2000-03-01, 0.3
"""

    with pytest.raises(ValueError, match="continuous monthly"):
        parse_nino34_csv(text)


def test_feature_target_alignment_has_no_future_input() -> None:
    dates = pd.date_range("1999-01-01", periods=30, freq="MS")
    observations = pd.DataFrame(
        {"date": dates, "nino34": np.arange(30, dtype=float)}
    )

    samples = make_supervised(
        observations, n_lags=4, horizon=3, start="1999-01-01"
    )
    first = samples.iloc[0]

    assert first["issue_date"] == pd.Timestamp("1999-04-01")
    assert first["target_date"] == pd.Timestamp("1999-07-01")
    assert first[["lag_0", "lag_1", "lag_2", "lag_3"]].tolist() == [
        3.0,
        2.0,
        1.0,
        0.0,
    ]
    assert first["target"] == 6.0


def test_chronological_splits_use_target_dates() -> None:
    target_dates = pd.date_range("2004-01-01", "2017-12-01", freq="MS")
    samples = pd.DataFrame({"target_date": target_dates, "target": 0.0})

    train, validation, test = split_by_target_date(samples)

    assert train["target_date"].max() == pd.Timestamp("2005-12-01")
    assert validation["target_date"].min() == pd.Timestamp("2006-01-01")
    assert validation["target_date"].max() == pd.Timestamp("2015-12-01")
    assert test["target_date"].min() == pd.Timestamp("2016-01-01")


def test_evaluation_metrics_are_numerically_correct() -> None:
    metrics = evaluate_predictions(
        pd.Series([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 2.0])
    )

    assert metrics == {"MAE": 0.0, "RMSE": 0.0, "Correlation": 1.0}


def test_constant_forecast_has_undefined_correlation_without_warning() -> None:
    metrics = evaluate_predictions(
        pd.Series([-1.0, 0.0, 1.0]), np.zeros(3)
    )

    assert np.isnan(metrics["Correlation"])
