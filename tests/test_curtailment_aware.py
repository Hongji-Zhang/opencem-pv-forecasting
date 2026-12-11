"""核对限发特征、组合公式，以及训练与预测的时间边界。

运行：.venv/bin/python -m pytest tests/test_curtailment_aware.py -q
"""

import numpy as np
import pandas as pd
import pytest

from src.config import TIMEZONE
from src.curtailment_aware import (
    add_state_features,
    combine_predictions,
    fit_curtailment_offset,
    make_masked_features,
    predict_recent_output,
)
from src.dataset import INTERVAL
from src.features import LAG_COLUMNS, make_features


@pytest.fixture
def data() -> pd.DataFrame:
    times = pd.date_range("2026-06-21 11:00", periods=24, freq=INTERVAL, tz=TIMEZONE)
    return pd.DataFrame({
        "pv1power": 100.0 + np.arange(len(times)),
        "battsoc": 80.0,
        "outsumw": 70.0,
        "battery_power_w": 0.0,
        "solar_elevation": 40.0,
        "split": "validation",
        "is_day": True,
        "regime": "offgrid",
        "curtailment": "free",
    }, index=times)


def make_state_table(data: pd.DataFrame, horizon: int) -> pd.DataFrame:
    table = add_state_features(make_features(data, horizon), data, horizon)
    # 晴空辐照不依赖 SOC，这里用固定值专门测试掩码。
    table["cs_target"] = 600.0
    return table


def test_masked_lags_count_and_latest_free_lag(data: pd.DataFrame) -> None:
    horizon = 3
    prediction_time = data.index[11]
    target_time = prediction_time + horizon * INTERVAL
    for k, soc in ((0, 95.0), (1, 99.0), (2, np.nan), (3, 94.9), (11, 96.0)):
        data.loc[prediction_time - k * INTERVAL, "battsoc"] = soc

    table = make_state_table(data, horizon)
    masked = make_masked_features(table).loc[target_time]

    assert masked[["lag_0", "lag_1", "lag_11"]].isna().all()
    assert masked["lag_3"] == data.loc[prediction_time - 3 * INTERVAL, "pv1power"]
    assert masked["n_curtailed_lags"] == 3
    # SOC 缺失的 lag_2 不能当作已知不限发，最近的不限发值来自 lag_3。
    assert masked["last_free_lag"] == masked["lag_3"]
    assert masked["cs_target"] == 600.0
    # 掩码只用于可发功率模型，分类器仍使用当前实测功率。
    assert table.loc[target_time, "lag_0"] == data.loc[prediction_time, "pv1power"]
    assert table.loc[target_time, "soc_lag_0"] == 95.0
    assert table.loc[target_time, "soc_slope"] == 15.0
    assert table.loc[target_time, "pv_minus_load_0"] == 41.0

    data.loc[:prediction_time, "battsoc"] = 100.0
    all_curtailed = make_masked_features(make_state_table(data, horizon)).loc[target_time]
    assert all_curtailed[LAG_COLUMNS].isna().all()
    assert all_curtailed["n_curtailed_lags"] == 12
    assert pd.isna(all_curtailed["last_free_lag"])


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        ("structured_expect", [100.0, 40.0, 70.0, 69.994, 100.0]),
        ("structured_hard", [100.0, 40.0, 100.0, 40.0, 100.0]),
    ],
)
def test_combination_formula(method: str, expected: list[float]) -> None:
    a_hat = np.array([100.0, 100.0, 100.0, 100.0, 100.0])
    # 硬切换在 0.5 时不限发，刚超过 0.5 就切到限发输出。
    p_hat = np.array([0.0, 1.0, 0.5, 0.5001, 1.0])
    c_hat = np.array([40.0, 40.0, 40.0, 40.0, 150.0])
    np.testing.assert_allclose(combine_predictions(a_hat, p_hat, c_hat, method), expected)


def test_offset_uses_only_curtailed_daytime_training_rows() -> None:
    table = pd.DataFrame({
        "split": ["train"] * 5 + ["validation", "test"],
        "is_day": [True, True, True, True, False, True, True],
        "curtailment": ["curtailed"] * 3 + ["free"] + ["curtailed"] * 3,
        "actual": [230.0, 290.0, 185.0, 999.0, 999.0, 999.0, 999.0],
        "load_0": 200.0,
    })
    assert fit_curtailment_offset(table) == 30.0  # 中位数取自 30、90、-15 W。

    heldout = table["split"].isin(["validation", "test"])
    table.loc[heldout, ["actual", "load_0"]] = [-2000.0, 5000.0]
    assert fit_curtailment_offset(table) == 30.0


@pytest.mark.parametrize(("most_recent_lag", "expected_offset"), [(0, -88.0), (2, -15.0)])
def test_recent_output_uses_latest_observed_curtailed_offset(
    data: pd.DataFrame, most_recent_lag: int, expected_offset: float,
) -> None:
    horizon = 3
    prediction_time = data.index[12]
    target_time = prediction_time + horizon * INTERVAL
    latest = prediction_time - most_recent_lag * INTERVAL
    older = prediction_time - 11 * INTERVAL
    data.loc[older, ["battsoc", "outsumw", "curtailment"]] = [99.0, 300.0, "curtailed"]
    data.loc[latest, ["battsoc", "outsumw", "curtailment"]] = [95.0, 125.0, "curtailed"]
    data.loc[prediction_time, "outsumw"] = 200.0

    before = make_state_table(data, horizon).loc[[target_time]]
    changed = data.copy()
    future = changed.index > prediction_time
    changed.loc[future, ["pv1power", "outsumw", "battsoc", "curtailment"]] = [
        999.0, 123.0, 100.0, "curtailed",
    ]
    after = make_state_table(changed, horizon).loc[[target_time]]

    # 最近一次限发要用那一刻的负载算偏移，再加到发出预测时的负载上。
    assert before.at[target_time, "last_curtailed_offset"] == expected_offset
    assert before.at[target_time, "n_curtailed_lags"] == 2
    expected = 200.0 + expected_offset
    assert predict_recent_output(before, -54.0).at[target_time] == expected
    assert after.at[target_time, "actual"] != before.at[target_time, "actual"]
    columns = ["last_curtailed_offset", "n_curtailed_lags"]
    pd.testing.assert_frame_equal(before[columns], after[columns], check_exact=True)
    assert predict_recent_output(after, -54.0).at[target_time] == expected


def test_recent_output_falls_back_when_no_curtailed_lag(data: pd.DataFrame) -> None:
    horizon = 3
    prediction_time = data.index[12]
    target_time = prediction_time + horizon * INTERVAL
    data.loc[prediction_time, "outsumw"] = 180.0
    # lag_12 已经太旧，目标时刻则还没到，两笔限发都不能用。
    outside = [prediction_time - 12 * INTERVAL, target_time]
    data.loc[outside, ["battsoc", "curtailment"]] = [100.0, "curtailed"]

    table = make_state_table(data, horizon).loc[[target_time]]
    assert table.at[target_time, "n_curtailed_lags"] == 0
    assert pd.isna(table.at[target_time, "last_curtailed_offset"])
    assert predict_recent_output(table, -27.5).at[target_time] == 152.5


@pytest.mark.parametrize("horizon", [1, 3, 6, 12])
def test_future_soc_does_not_affect_model_features(data: pd.DataFrame, horizon: int) -> None:
    prediction_time = data.index[11]
    target_time = prediction_time + horizon * INTERVAL
    before = make_state_table(data, horizon)

    changed = data.copy()
    future = changed.index > prediction_time
    changed.loc[future, "battsoc"] = 100.0
    changed.loc[future, "curtailment"] = "curtailed"
    after = make_state_table(changed, horizon)

    assert before.loc[target_time, "curtailment"] != after.loc[target_time, "curtailment"]
    pd.testing.assert_series_equal(
        make_masked_features(before).loc[target_time],
        make_masked_features(after).loc[target_time],
        check_exact=True,
    )
    classifier_features = [f"soc_lag_{k}" for k in range(6)] + ["soc_slope", "pv_minus_load_0"]
    pd.testing.assert_series_equal(
        before.loc[target_time, classifier_features], after.loc[target_time, classifier_features],
        check_exact=True,
    )
