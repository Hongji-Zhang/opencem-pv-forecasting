"""用小数据集核对历史特征的对齐和可用时刻。

运行：.venv/bin/python -m pytest tests/test_features.py -q
"""

import pandas as pd
import pytest

from src.config import TIMEZONE
from src.features import FEATURE_COLUMNS, make_features


def make_dataset(times: pd.DatetimeIndex, power: list[int]) -> pd.DataFrame:
    """每个时刻用不同的读数，便于判断特征从哪一行取值。"""
    return pd.DataFrame(
        {
            "pv1power": power,
            "battsoc": [60 + i for i in range(len(times))],
            "outsumw": [200 + i for i in range(len(times))],
            "battery_power_w": [300 + i for i in range(len(times))],
            "solar_elevation": [30 + i for i in range(len(times))],
            "split": "train",
            "is_day": True,
            "regime": "grid",
            "curtailment": "free",
        },
        index=times,
    )


@pytest.mark.parametrize("horizon", [1, 3, 6, 12])
def test_lags_use_only_history_available_at_prediction_time(horizon: int) -> None:
    # 第 12 个时刻发出预测，前面恰有 11 格历史，后面留出预测目标。
    times = pd.date_range("2026-05-12 17:25", periods=12 + horizon, freq="5min", tz=TIMEZONE)
    data = make_dataset(times, list(range(100, 100 + len(times))))
    prediction_time = times[11]
    target_time = times[-1]
    features = make_features(data, horizon)

    for k in range(12):
        assert features.loc[target_time, f"lag_{k}"] == 111 - k

    # 改掉预测发出后的现场读数和模式，目标的模型输入应保持相同。
    updated = data.copy()
    future = updated.index > prediction_time
    measured = ["pv1power", "battsoc", "outsumw", "battery_power_w"]
    updated.loc[future, measured] = 999
    updated.loc[future, "regime"] = "offgrid"
    after = make_features(updated, horizon)

    pd.testing.assert_series_equal(
        features[FEATURE_COLUMNS].loc[target_time], after[FEATURE_COLUMNS].loc[target_time]
    )
    assert after.loc[target_time, "actual"] == 999
    assert after.loc[target_time, "regime"] == "offgrid"
    assert after.loc[target_time, "is_offgrid"] == 0
    assert after.loc[target_time, "soc_0"] == 71
    assert after.loc[target_time, "load_0"] == 211
    assert after.loc[target_time, "batt_power_0"] == 311
    assert after.loc[target_time, "elev_now"] == 41
    assert after.loc[target_time, "elev_target"] == 41 + horizon


def test_lags_leave_gaps_at_the_missing_timestamp() -> None:
    times = pd.DatetimeIndex(
        ["2026-06-21 11:40", "2026-06-21 11:45", "2026-06-21 11:55", "2026-06-21 12:00"],
        tz=TIMEZONE,
    )
    data = make_dataset(times, [100, 200, 300, 400])
    features = make_features(data, horizon=1)

    assert features.loc[times[-1], "lag_0"] == 300
    assert pd.isna(features.loc[times[-1], "lag_1"])
    assert features.loc[times[-1], "lag_2"] == 200


def test_yesterday_matches_the_target_clock_time() -> None:
    times = pd.DatetimeIndex(
        ["2026-06-20 11:45", "2026-06-20 12:00", "2026-06-21 11:45", "2026-06-21 12:00"],
        tz=TIMEZONE,
    )
    data = make_dataset(times, [100, 200, 300, 400])
    features = make_features(data, horizon=3)

    assert features.loc[times[-1], "yesterday"] == 200
    assert features.loc[times[-1], "hour_sin"] == pytest.approx(0)
    assert features.loc[times[-1], "hour_cos"] == pytest.approx(-1)
