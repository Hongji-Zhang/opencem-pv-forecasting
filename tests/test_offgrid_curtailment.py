"""核对假装限发的窗口、能量计算、当日系数和晴空包络的拟合范围。

运行：.venv/bin/python -m pytest tests/test_offgrid_curtailment.py -q
"""

import pandas as pd
import pytest

from src.config import TIMEZONE
from src.offgrid_curtailment import (
    clip_pv,
    daily_clear_sky_index,
    fake_curtailment_day,
    fake_day_scores,
    fit_clear_sky_envelope,
    get_train_window_start_minute,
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


def test_window_start_uses_only_first_full_daylight_minute_of_offgrid_training_days():
    times = pd.DatetimeIndex([
        "2026-05-12 08:00",  # 并网训练，不参与 t0。
        "2026-05-13 11:00",  # 离网训练第一个限发日，从 11:00 开始。
        "2026-05-14 10:00",  # 白天，但还没达到 SOC 阈值。
        "2026-05-14 11:20",  # 第二个限发日。
        "2026-05-14 11:21",
        "2026-05-14 11:22",
        "2026-05-14 11:23",
        "2026-05-15 11:41",  # 第三个限发日。
        "2026-05-16 12:00",  # 第四个限发日。
        "2026-05-17 04:00",  # 夜间满电，不算白天限发日。
        "2026-06-01 13:00",  # 验证集开始。
        "2026-06-02 13:00",
        "2026-06-21 13:00",  # 测试集开始。
        "2026-06-22 13:00",
    ], tz=TIMEZONE)
    minutes = pd.DataFrame({
        "battsoc": [
            100.0, 95.0, 94.0, 95.0, 96.0, 97.0, 98.0, 95.0, 95.0, 100.0, 95.0, 95.0, 95.0, 95.0,
        ],
        "is_day": True,
    }, index=times)
    minutes.loc["2026-05-17 04:00", "is_day"] = False

    start_minute = get_train_window_start_minute(minutes)
    assert start_minute == 11 * 60 + 30.5  # 11:20 和 11:41 的中点是 11:30:30。

    # 把验证集和测试集的限发日全部改成不限发，不应影响 t0。
    changed = minutes.copy()
    changed.loc[times[-4:], "battsoc"] = 90.0
    assert get_train_window_start_minute(changed) == start_minute


def test_allday_cap_needs_complete_midday_and_uses_only_uncut_minutes_for_k():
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

    case, k = fake_curtailment_day(day, "allday_cap")

    pd.testing.assert_index_equal(case.index, times[1:-1])
    assert case["clipped"].sum() == 180
    assert k == 0.75  # 不能偷看被截掉的 900 W，也不能把 200 W 当作真实可发功率。

    day.loc[uncut_times[0], "outsumw"] = 299.0
    _, k = fake_curtailment_day(day, "allday_cap")
    assert pd.isna(k)  # 只剩下 59 分钟未被截断。

    assert fake_curtailment_day(day.drop(uncut_times[0]), "allday_cap") is None
    day.loc[uncut_times[0], "outsumw"] = float("nan")
    assert fake_curtailment_day(day, "allday_cap") is None


@pytest.mark.parametrize("start_minute", [11 * 60 + 17.5, 11 * 60 + 18])
def test_window_cap_clips_only_inside_window_and_checks_every_window_minute(start_minute):
    times = pd.date_range("2026-06-22 10:20", "2026-06-22 16:00", freq="min", tz=TIMEZONE)
    day = pd.DataFrame({
        "pv1power": 900.0,
        "outsumw": 200.0,
        "battsoc": 90.0,
        "is_day": True,
        "ghi_clearsky": 100.0,
        "envelope_w": 400.0,
    }, index=times)
    start = pd.Timestamp("2026-06-22 11:18", tz=TIMEZONE)
    mid = pd.Timestamp("2026-06-22 14:00", tz=TIMEZONE)
    end = times[-1]
    in_window = (times >= start) & (times < end)
    day.loc[~in_window, "pv1power"] = 300.0  # 窗口外即使超过负载也不截断。
    day.loc[times[0], "outsumw"] = float("nan")  # 窗口外不需要负载就能算 k_day。
    day.loc[mid, ["pv1power", "outsumw"]] = [300.0, 350.0]

    # t0 为 11:17:30 或 11:18:00 时，首个入窗的分钟标签都为 11:18。
    case, k = fake_curtailment_day(day, "window_cap", window_start_minute=start_minute)

    pd.testing.assert_index_equal(case.index[case["clipped"]], times[in_window & (times != mid)])
    assert case.loc[start, "observed_w"] == 200.0
    assert case.loc[end, "observed_w"] == 300.0
    assert k == 0.75  # 窗口外 59 分钟加窗口内一分，恰好够算 k_day。

    # 就算这一分钟不需要虚拟截断，它的读数仍必须齐全且真值不限发。
    assert fake_curtailment_day(day.drop(mid), "window_cap", window_start_minute=start_minute) is None
    for column, invalid_value in (
        ("pv1power", float("nan")),
        ("outsumw", float("nan")),
        ("battsoc", float("nan")),
        ("battsoc", 95.0),
    ):
        invalid = day.copy()
        invalid.loc[mid, column] = invalid_value
        assert fake_curtailment_day(invalid, "window_cap", window_start_minute=start_minute) is None


def test_window_faithful_scores_the_whole_window_and_fits_k_only_outside():
    times = pd.date_range("2026-06-22 14:57", "2026-06-22 16:00", freq="min", tz=TIMEZONE)
    day = pd.DataFrame({
        "pv1power": 500.0,
        "outsumw": 300.0,
        "battsoc": 90.0,
        "is_day": True,
        "ghi_clearsky": 100.0,
        "envelope_w": 1000.0,
    }, index=times)
    day.loc[times[0], "is_day"] = False
    window = times[-4:-1]  # 15:57 至 15:59。16:00 已出窗。
    day.loc[window, "pv1power"] = [900.0, 200.0, 600.0]
    day.loc[window, "outsumw"] = [300.0, 450.0, 700.0]

    case, k = fake_curtailment_day(day, "window_faithful", window_start_minute=15 * 60 + 57)

    # 只有窗外的 60 个白天分钟参与中位数，窗内两个没损失的分钟也不能参与。
    expected_for_k = times[1:-4].append(times[-1:])
    pd.testing.assert_index_equal(case.index[case["used_for_k"]], expected_for_k)
    pd.testing.assert_index_equal(case.index[case["marked_curtailed"]], window)
    assert k == 0.5
    assert case.loc[window, "observed_w"].tolist() == [300.0, 200.0, 600.0]
    assert case.loc[times[-1], "observed_w"] == 500.0  # 出窗后即使超过负载也不截断。

    scores = fake_day_scores(case, "daily_index", k)

    assert scores["clipped_minutes"] == 1
    assert scores["marked_minutes"] == scores["scored_minutes"] == 3
    # 真实损失为 [600, 0, 0]，估计损失为 [200, 300, 0]，单位 W·分钟。
    assert scores["true_clipped_kwh"] == pytest.approx(600 / 60_000)
    assert scores["estimated_clipped_kwh"] == pytest.approx(500 / 60_000)
    assert scores["energy_error_kwh"] == pytest.approx(-100 / 60_000)
    assert scores["energy_error_pct"] == pytest.approx(-100 / 600 * 100)
    # 观测功率加上估计损失后，功率误差为 [-400, +300, 0] W。
    assert scores["mae_w"] == pytest.approx((400 + 300) / 3)
    assert scores["rmse_w"] == pytest.approx(((400**2 + 300**2) / 3) ** 0.5)

    # 这一窗如果没有实际损失，仍需评分，但不能计算相对真实损失的百分比。
    day.loc[window, "outsumw"] = 1_000.0
    case, k = fake_curtailment_day(day, "window_faithful", window_start_minute=15 * 60 + 57)
    scores = fake_day_scores(case, "daily_index", k)
    assert scores["scored_minutes"] == 3
    assert scores["true_clipped_kwh"] == 0.0
    assert scores["energy_error_kwh"] == pytest.approx(300 / 60_000)
    assert pd.isna(scores["energy_error_pct"])
