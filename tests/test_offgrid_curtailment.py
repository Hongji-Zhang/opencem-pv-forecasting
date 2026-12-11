"""核对假装限发的能量计算、当日系数和晴空包络的拟合范围。

运行：.venv/bin/python -m pytest tests/test_offgrid_curtailment.py -q
"""

import pandas as pd
import pytest

from src.config import TIMEZONE
from src.offgrid_curtailment import (
    clip_pv,
    daily_clear_sky_index,
    fake_curtailment_day,
    fit_clear_sky_envelope,
    lost_energy_kwh,
)


def test_fake_curtailment_clips_power_and_counts_removed_energy():
    pv = pd.Series([300.0, 1200.0, 1800.0, 600.0])
    cap = pd.Series([500.0, 600.0, 600.0, 600.0])

    clipped, was_clipped = clip_pv(pv, cap)

    assert clipped.tolist() == [300.0, 600.0, 600.0, 600.0]
    assert was_clipped.tolist() == [False, True, True, False]
    # 两分钟各少 600 W 和 1200 W，共 1800 W·分钟，即 0.03 kWh。
    assert lost_energy_kwh(pv[was_clipped], clipped[was_clipped]) == pytest.approx(0.03)


def test_low_estimate_cannot_cancel_loss_in_another_minute():
    observed = pd.Series([600.0, 600.0])
    available = pd.Series([500.0, 900.0])

    # 第一分估得过低，只能记作 0，不能抵消第二分的 300 W·分钟。
    assert lost_energy_kwh(available, observed) == pytest.approx(0.005)


def test_daily_clear_sky_index_recovers_known_ratio():
    envelope = pd.Series(range(200, 260), dtype=float)
    pv = 0.75 * envelope

    assert daily_clear_sky_index(pv, envelope) == 0.75


def test_daily_clear_sky_index_requires_60_valid_pairs():
    envelope = pd.Series([200.0] * 60)
    pv = 0.75 * envelope
    pv.iloc[0] = float("nan")

    # 共 60 行但只有 59 对有效观测，不能估算当天系数。
    assert pd.isna(daily_clear_sky_index(pv, envelope))


def test_envelope_only_fits_eligible_offgrid_training_rows():
    times = pd.DatetimeIndex([
        "2026-05-12 12:00",  # 并网训练
        "2026-05-13 07:00",  # 离网训练，GHI 恰好达到下限，功率比为 1
        "2026-05-13 12:00",  # 离网训练，功率比为 2
        "2026-05-13 12:01",  # SOC 恰好达到限发阈值
        "2026-05-13 12:02",  # 晴空辐照度不到下限
        "2026-05-13 22:00",  # 夜间（故意给一个非零 GHI，检验白天筛选）
        "2026-06-01 12:00",  # 验证
        "2026-06-21 12:00",  # 测试
    ], tz=TIMEZONE)
    minutes = pd.DataFrame({
        "pv1power": [9000.0, 20.0, 200.0, 9000.0, 9000.0, 9000.0, 9000.0, 9000.0],
        "ghi_clearsky": [100.0, 20.0, 100.0, 100.0, 19.0, 100.0, 100.0, 100.0],
        "battsoc": [90.0, 90.0, 90.0, 95.0, 90.0, 90.0, 90.0, 90.0],
        "is_day": [True, True, True, True, True, False, True, True],
    }, index=times)

    coefficient = fit_clear_sky_envelope(minutes)
    assert coefficient == pytest.approx(1.95)  # 1 和 2 的 95% 分位数

    minutes.loc[times[-2:], "pv1power"] = 100_000.0
    minutes.loc[times[-2:], "ghi_clearsky"] = 30.0
    assert fit_clear_sky_envelope(minutes) == coefficient


def test_fake_day_needs_complete_midday_and_uses_only_uncut_minutes_for_k():
    times = pd.date_range("2026-06-22 09:59", "2026-06-22 14:00", freq="min", tz=TIMEZONE)
    day = pd.DataFrame({
        "pv1power": 900.0,
        "outsumw": 200.0,
        "battsoc": 90.0,
        "is_day": True,
        "ghi_clearsky": 100.0,
        "envelope_w": 400.0,
    }, index=times)
    uncut_times = times[1:61]  # 10:00 至 10:59 的 60 分钟不被截断。
    day.loc[uncut_times, ["pv1power", "outsumw"]] = [300.0, 350.0]
    # 窗口外这两分钟虽高于负载，也没有可用的不限发真值。
    day.loc[times[0], "ghi_clearsky"] = 19.0
    day.loc[times[-1], "battsoc"] = 95.0

    case, k = fake_curtailment_day(day)

    pd.testing.assert_index_equal(case.index, times[1:-1])
    assert case["clipped"].sum() == 180
    assert k == 0.75  # 不能偷看被截掉的 900 W，也不能把 200 W 当作真实可发功率。

    day.loc[uncut_times[0], "outsumw"] = 299.0
    _, k = fake_curtailment_day(day)
    assert pd.isna(k)  # 只剩下 59 分钟未被截断。

    assert fake_curtailment_day(day.drop(uncut_times[0])) is None
    day.loc[uncut_times[0], "outsumw"] = float("nan")
    assert fake_curtailment_day(day) is None
