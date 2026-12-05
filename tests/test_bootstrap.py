"""验证按天配对重抽的日期、共同样本、加权方式和可复现性。

运行：.venv/bin/python -m pytest tests/test_bootstrap.py -q
"""

import numpy as np
import pandas as pd
import pytest

from src.bootstrap import bootstrap_mae
from src.config import TIMEZONE


@pytest.fixture
def forecasts() -> pd.DataFrame:
    # 三天的样本数不一样，且每一天内部误差不变。
    return pd.DataFrame({
        "target_time": pd.DatetimeIndex([
            "2026-06-01 09:00", "2026-06-01 09:05", "2026-06-02 09:00",
            "2026-06-03 09:00", "2026-06-03 09:05", "2026-06-03 09:10",
        ], tz=TIMEZONE),
        "is_day": True,
        "curtailment": "free",
        "actual": [100., 200., 300., 400., 500., 600.],
        "a": [103., 203., 317., 411., 511., 611.],
        "b": [106., 206., 307., 415., 515., 615.],
    })


def test_identical_models_have_zero_difference(forecasts) -> None:
    forecasts["b"] = forecasts["a"]
    diff = bootstrap_mae(forecasts, ["a", "b"], "day", n_boot=50).difference("a", "b")
    assert diff.estimate == diff.ci_low == diff.ci_high == 0.0
    assert diff.p_less_zero == 0.0


def test_matrix_matches_naive_loop(forecasts) -> None:
    result = bootstrap_mae(forecasts, ["a", "b"], "day", n_boot=50)
    daily_frames = [day for _, day in forecasts.groupby(forecasts["target_time"].dt.date)]
    rng = np.random.default_rng(0)
    naive_draws = []
    for _ in range(50):
        selected_days = rng.integers(len(daily_frames), size=len(daily_frames))
        sample = pd.concat([daily_frames[day_idx] for day_idx in selected_days])
        abs_errors = sample[["a", "b"]].sub(sample["actual"], axis=0).abs()
        naive_draws.append(abs_errors.mean().to_numpy())

    expected_a, expected_b = np.array(naive_draws).T
    np.testing.assert_array_equal(result.draws["a"], expected_a)
    np.testing.assert_array_equal(result.draws["b"], expected_b)
    expected_diff = expected_a - expected_b
    interval = result.difference("a", "b")
    assert interval.p_less_zero == np.mean(expected_diff < 0)
    np.testing.assert_array_equal([interval.ci_low, interval.ci_high],
                                  np.percentile(expected_diff, [2.5, 97.5]))


def test_same_seed_produces_identical_draws(forecasts) -> None:
    first = bootstrap_mae(forecasts, ["a", "b"], "day", n_boot=50, seed=12)
    second = bootstrap_mae(forecasts, ["a", "b"], "day", n_boot=50, seed=12)
    assert first.point == second.point
    for model in ["a", "b"]:
        np.testing.assert_array_equal(first.draws[model], second.draws[model])


def test_resamples_are_weighted_whole_days(forecasts) -> None:
    # 穷举三个块的抽法：每个块的所有样本只能按整数倍一起进入。
    possible = set()
    for first in range(4):
        for second in range(4 - first):
            third = 3 - first - second
            total_error = first * 2 * 3 + second * 1 * 17 + third * 3 * 11
            total_samples = first * 2 + second * 1 + third * 3
            possible.add(total_error / total_samples)

    result = bootstrap_mae(forecasts, ["a"], "day", n_boot=100)
    assert set(result.draws["a"]) <= possible


def test_point_estimate_is_ordinary_sample_mae(forecasts) -> None:
    result = bootstrap_mae(forecasts, ["a", "b"], "day", n_boot=50)
    assert (result.n_days, result.n_samples) == (3, 6)
    for model in ["a", "b"]:
        expected = (forecasts[model] - forecasts["actual"]).abs().mean()
        assert result.mae(model).estimate == expected


@pytest.mark.parametrize(("subset", "n_days", "errors_a"), [
    ("day", 1, [3, 13, 17]),
    ("day_free", 1, [3]),
    ("day_curtailed", 1, [13, 17]),
])
def test_common_day_subset_and_local_midnight(subset, n_days, errors_a) -> None:
    forecasts = pd.DataFrame({
        "target_time": pd.to_datetime([
            "2026-06-01 15:55", "2026-06-01 16:00", "2026-06-01 16:05",
            "2026-06-02 00:00", "2026-06-01 12:00", "2026-06-01 10:00", "2026-06-01 11:00",
        ], utc=True),
        "is_day": [True, True, False, True, True, True, True],
        "curtailment": ["free", "curtailed", "free", "free", "curtailed", "free", "curtailed"],
        "actual": [10., 10., 10., np.nan, 10., 10., 10.],
        "a": [13., 23., 100., 49., 27., 53., np.nan],
        "b": [14., 25., 100., 51., 29., np.nan, 57.],
    })
    result = bootstrap_mae(forecasts, ["a", "b"], subset, n_boot=50)
    # UTC 16:00 是当地 00:00，减去五分钟后与 15:55 同属前一天。
    assert (result.n_days, result.n_samples) == (n_days, len(errors_a))
    assert result.point["a"] == np.mean(errors_a)
    np.testing.assert_array_equal(result.draws["a"], np.full(50, np.mean(errors_a)))


def test_gru_averages_seed_maes_and_statistics_are_paired(forecasts) -> None:
    seeds = [f"seed{index}" for index in range(5)]
    offsets = [5, -5, 7, -7, 0]
    for index, (seed, offset) in enumerate(zip(seeds, offsets)):
        # 种子预测若直接平均，会把正负误差抵消掉，三天各自的误差也不同。
        forecasts[seed] = forecasts["actual"] + offset
        forecasts.loc[2, seed] += 2 * index
    result = bootstrap_mae(forecasts, ["a", "b", *seeds], "day", groups={"gru": seeds}, n_boot=50)
    expected_gru = np.mean([result.draws[seed] for seed in seeds], axis=0)
    np.testing.assert_array_equal(result.draws["gru"], expected_gru)
    assert result.point["gru"] == np.mean([result.point[seed] for seed in seeds])
    assert result.point["gru"] > (forecasts[seeds].mean(axis=1) - forecasts["actual"]).abs().mean()

    expected_skill = 1 - expected_gru / result.draws["b"]
    skill = result.skill("gru", "b")
    np.testing.assert_array_equal([skill.ci_low, skill.ci_high], np.percentile(expected_skill, [2.5, 97.5]))

    expected_diff = (result.draws["a"] - expected_gru) - (result.draws["b"] - result.draws[seeds[0]])
    double_diff = result.difference_of_differences("a", "gru", "b", seeds[0])
    np.testing.assert_array_equal([double_diff.ci_low, double_diff.ci_high],
                                  np.percentile(expected_diff, [2.5, 97.5]))
    assert double_diff.p_less_zero == np.mean(expected_diff < 0)
