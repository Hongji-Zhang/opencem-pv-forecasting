"""晴空模型与晴空持续性基线的测试。

覆盖：夜间为 0、正午时间、5 分钟区间对齐、只用 t 时刻的功率、低太阳保护。
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import config  # noqa: E402
from clearsky import clearsky_ghi, interval_clearsky_ghi  # noqa: E402
from smart_persistence import MIN_CLEARSKY_GHI, add_smart_persistence, smart_persistence  # noqa: E402

TZ = config.TIMEZONE


def one_day(freq: str = "5min") -> pd.DatetimeIndex:
    return pd.date_range("2026-06-29 00:00", "2026-06-30 00:00", freq=freq, tz=TZ)


def test_clearsky_is_zero_at_night():
    ghi = clearsky_ghi(one_day())
    assert ghi.loc["2026-06-29 00:00":"2026-06-29 04:00"].eq(0).all()
    assert ghi.loc["2026-06-29 20:30":"2026-06-29 23:55"].eq(0).all()
    assert (ghi >= 0).all()


def test_clearsky_peak_is_near_local_solar_noon():
    # 经度约 114.2°E，比东八区中央经线 120°E 偏西，太阳正午约在 12:20 前后
    ghi = clearsky_ghi(one_day("1min"))
    peak = ghi.idxmax()
    assert pd.Timestamp("2026-06-29 12:00", tz=TZ) <= peak <= pd.Timestamp("2026-06-29 12:45", tz=TZ)


def test_interval_value_is_mean_of_minute_midpoints():
    # 时间戳 t 表示 [t−5min, t) 的区间，晴空值应是区间内 5 个分钟中点的平均
    end = pd.DatetimeIndex([pd.Timestamp("2026-06-29 07:00", tz=TZ)])
    midpoints = pd.DatetimeIndex(
        [end[0] - pd.Timedelta(minutes=k + 0.5) for k in range(5)]
    )
    expected = clearsky_ghi(midpoints).mean()
    assert interval_clearsky_ghi(end).iloc[0] == pytest.approx(expected)


def test_interval_value_lies_between_interval_edges_in_the_morning():
    # 早上晴空 GHI 单调上升：区间平均应在区间起点和终点的瞬时值之间，
    # 并且严格小于终点的值（证明没有直接取 t 时刻的值）
    end = pd.Timestamp("2026-06-29 07:00", tz=TZ)
    start_value = clearsky_ghi(pd.DatetimeIndex([end - pd.Timedelta(minutes=5)])).iloc[0]
    end_value = clearsky_ghi(pd.DatetimeIndex([end])).iloc[0]
    mean_value = interval_clearsky_ghi(pd.DatetimeIndex([end])).iloc[0]
    assert start_value < mean_value < end_value


def test_smart_persistence_formula_and_low_sun_fallback():
    y_now = pd.Series([600.0, 50.0, np.nan, 0.0])
    clearsky_now = pd.Series([400.0, MIN_CLEARSKY_GHI - 1, 300.0, 0.0])
    clearsky_target = pd.Series([500.0, 80.0, 400.0, 30.0])
    prediction, fallback = smart_persistence(y_now, clearsky_now, clearsky_target)
    assert prediction.iloc[0] == pytest.approx(600 * 500 / 400)
    # 分母太小：退回普通持续性
    assert prediction.iloc[1] == 50.0
    assert fallback.tolist() == [False, True, False, True]
    # 当前功率缺失时预测也缺失，不会凭空造值
    assert np.isnan(prediction.iloc[2])
    assert prediction.iloc[3] == 0.0


def make_prediction_table(power: pd.Series, horizon: int) -> pd.DataFrame:
    """模拟 rnn_model.py 保存的逐样本预测表：persistence 列就是 y(t)。"""
    targets = power.index[horizon:]
    issue = targets - horizon * pd.Timedelta(minutes=5)
    return pd.DataFrame({
        "target_time": targets,
        "horizon": horizon,
        "persistence": power.reindex(issue).to_numpy(),
        "actual": power.reindex(targets).to_numpy(),
    })


def test_smart_persistence_only_uses_power_at_issue_time():
    times = pd.date_range("2026-06-29 06:00", "2026-06-29 18:00", freq="5min", tz=TZ)
    rng = np.random.default_rng(0)
    power = pd.Series(rng.uniform(0, 3000, len(times)), index=times)
    horizon = 3
    before = add_smart_persistence(make_prediction_table(power, horizon))

    # 改动 10:00 之后的全部功率：发出时刻 ≤ 10:00 的预测必须完全不变
    cutoff = pd.Timestamp("2026-06-29 10:00", tz=TZ)
    tampered = power.copy()
    tampered.loc[tampered.index > cutoff] = 99999.0
    after = add_smart_persistence(make_prediction_table(tampered, horizon))

    issue = before["target_time"] - horizon * pd.Timedelta(minutes=5)
    keep = issue <= cutoff
    assert keep.sum() > 10
    np.testing.assert_array_equal(
        before.loc[keep, "smart_persistence"].to_numpy(),
        after.loc[keep, "smart_persistence"].to_numpy(),
    )
    # 而发出时刻在 cutoff 之后的预测应当改变（说明测试本身有效）
    assert not np.array_equal(
        before.loc[~keep, "smart_persistence"].to_numpy(),
        after.loc[~keep, "smart_persistence"].to_numpy(),
    )
