"""核对晴空特征的时间对齐、低太阳保护和历史统计。

运行：.venv/bin/python -m pytest tests/test_clearsky_features.py -q
"""

import numpy as np
import pandas as pd
import pytest

from src.clearsky import interval_clearsky_ghi
from src.clearsky_features import CLEARSKY_FEATURE_COLUMNS, CSI_COLUMNS, add_clearsky_features
from src.config import TIMEZONE
from src.dataset import INTERVAL
from src.features import make_features
from src.smart_persistence import MIN_CLEARSKY_GHI, add_smart_persistence


@pytest.fixture
def data() -> pd.DataFrame:
    times = pd.date_range("2026-06-29 00:00", "2026-06-29 14:00", freq=INTERVAL, tz=TIMEZONE)
    return pd.DataFrame({
        "pv1power": 100.0 + np.arange(len(times)),
        "battsoc": 60,
        "outsumw": 200,
        "battery_power_w": 300,
        "solar_elevation": 30,
        "split": "validation",
        "is_day": True,
        "regime": "offgrid",
        "curtailment": "free",
    }, index=times)


@pytest.mark.parametrize("horizon", [1, 3, 6, 12])
def test_future_power_changes_do_not_change_clearsky_features(data, horizon):
    before = add_clearsky_features(make_features(data, horizon), data, horizon)
    cutoff = pd.Timestamp("2026-06-29 10:00", tz=TIMEZONE)
    changed = data.copy()
    changed.loc[changed.index > cutoff, "pv1power"] = 99999.0
    after = add_clearsky_features(make_features(changed, horizon), changed, horizon)

    prediction_times = before.index - horizon * INTERVAL
    keep = prediction_times <= cutoff
    pd.testing.assert_frame_equal(
        before.loc[keep, CLEARSKY_FEATURE_COLUMNS], after.loc[keep, CLEARSKY_FEATURE_COLUMNS],
        check_exact=True,
    )
    # 确认改动发生在部分保留样本的目标时刻，也会影响更晚发出的预测。
    assert after.loc[cutoff + horizon * INTERVAL, "actual"] == 99999.0
    assert not before.loc[~keep, "csi_0"].equals(after.loc[~keep, "csi_0"])


def test_csi_is_missing_for_low_sun_and_uses_aligned_history_in_daylight(data):
    horizon = 3
    features = add_clearsky_features(make_features(data, horizon), data, horizon)
    night = features.loc["2026-06-29 02:00"]
    assert night["cs_now"] < MIN_CLEARSKY_GHI
    assert night[CSI_COLUMNS].isna().all()
    dawn = features["cs_now"].between(0, MIN_CLEARSKY_GHI, inclusive="neither")
    assert dawn.any()
    assert features.loc[dawn, "csi_0"].isna().all()

    target = pd.Timestamp("2026-06-29 12:15", tz=TIMEZONE)
    day = features.loc[target]
    history = pd.date_range(start=target - horizon * INTERVAL, periods=12, freq=-INTERVAL)
    historical_ghi = interval_clearsky_ghi(history)
    assert day["cs_now"] >= MIN_CLEARSKY_GHI
    assert day["cs_target"] == pytest.approx(interval_clearsky_ghi(pd.DatetimeIndex([target])).iloc[0])
    assert day["csi_0"] == day["lag_0"] / day["cs_now"]
    for lag, ghi in enumerate(historical_ghi):
        assert day[f"csi_{lag}"] == pytest.approx(day[f"lag_{lag}"] / ghi)


def test_csi_statistics_require_at_least_six_values(data):
    horizon = 3
    prediction_time = pd.Timestamp("2026-06-29 12:00", tz=TIMEZONE)
    data.loc[prediction_time - 11 * INTERVAL:prediction_time - 5 * INTERVAL, "pv1power"] = np.nan
    features = add_clearsky_features(make_features(data, horizon), data, horizon)
    five = features.loc[prediction_time + horizon * INTERVAL]
    six = features.loc[prediction_time + (horizon + 1) * INTERVAL]

    assert five[CSI_COLUMNS].count() == 5
    assert five[["csi_mean_12", "csi_std_12"]].isna().all()
    assert six[CSI_COLUMNS].count() == 6
    assert six["csi_mean_12"] == pytest.approx(six[CSI_COLUMNS].mean())
    assert six["csi_std_12"] == pytest.approx(six[CSI_COLUMNS].std(ddof=1))


def test_smart_persistence_feature_matches_existing_baseline(data):
    horizon = 3
    features = add_clearsky_features(make_features(data, horizon), data, horizon)
    baseline_input = pd.DataFrame({
        "target_time": features.index,
        "horizon": horizon,
        "persistence": features["lag_0"].to_numpy(),
    })
    expected = add_smart_persistence(baseline_input).set_index("target_time")

    pd.testing.assert_series_equal(
        features["smart_persistence"], expected["smart_persistence"],
        check_freq=False, check_exact=True,
    )
    assert expected["low_sun_fallback"].any()
