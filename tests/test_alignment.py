"""核对预测取值、5 分钟聚合和目标时刻划分。

运行：.venv/bin/python -m pytest tests -q
"""

import pandas as pd
import pytest

from src.baseline import make_baseline_predictions
from src.config import TIMEZONE
from src.dataset import aggregate_5min, assign_splits


def make_dataset(times: pd.DatetimeIndex, power: list[int]) -> pd.DataFrame:
    """用指定的区间结束时刻和功率构造一份小数据集。"""
    return pd.DataFrame(
        {
            "pv1power": power,
            "split": assign_splits(times),
            "is_day": False,
            "regime": "offgrid",
            "curtailment": "free",
        },
        index=times,
    )


@pytest.mark.parametrize("horizon", [1, 3, 6, 12])
def test_persistence_uses_power_known_at_issue_time(horizon: int) -> None:
    # 四种提前量都跨过同一个划分边界，且每个时刻的值都不同。
    times = pd.date_range("2026-06-20 23:00", periods=13, freq="5min", tz=TIMEZONE)
    dataset = make_dataset(times, list(range(100, 113)))

    target_time = times[-1]
    predictions = make_baseline_predictions(dataset, horizon)

    assert predictions.loc[target_time, "persistence"] == 112 - horizon
    assert predictions.loc[target_time, "actual"] == 112
    assert predictions.loc[target_time, "split"] == "test"
    assert dataset.loc[times[-1 - horizon], "split"] == "validation"


def test_yesterday_matches_target_clock_time() -> None:
    times = pd.DatetimeIndex(
        ["2026-06-20 11:45", "2026-06-20 12:00", "2026-06-21 11:45", "2026-06-21 12:00"],
        tz=TIMEZONE,
    )
    dataset = make_dataset(times, [100, 200, 300, 400])

    predictions = make_baseline_predictions(dataset, horizon=3)

    assert predictions.loc[times[-1], "yesterday"] == 200


def test_missing_history_stays_nan() -> None:
    # 上一天与当天都有相邻记录，但没有精确匹配的历史时刻。
    times = pd.DatetimeIndex(
        ["2026-06-20 11:55", "2026-06-21 11:50", "2026-06-21 12:00"], tz=TIMEZONE
    )
    dataset = make_dataset(times, [100, 200, 300])

    predictions = make_baseline_predictions(dataset, horizon=1)

    assert pd.isna(predictions.loc[times[-1], "persistence"])
    assert pd.isna(predictions.loc[times[-1], "yesterday"])


def test_aggregation_requires_four_valid_minutes_and_uses_end_labels() -> None:
    times = pd.date_range("2026-06-01 00:00", periods=10, freq="1min", tz=TIMEZONE)
    minutes = pd.DataFrame(
        {
            "pv1power": [10, 20, 30, None, None, 40, 50, 60, 70, None],
            "battsoc": 80,
            "outsumw": 100,
            "battvolt": 50,
            "battcurr": -2,
        },
        index=times,
    )

    intervals = aggregate_5min(minutes)

    assert list(intervals.index) == list(
        pd.DatetimeIndex(["2026-06-01 00:05", "2026-06-01 00:10"], tz=TIMEZONE)
    )
    assert intervals["n_valid"].tolist() == [3, 4]
    assert pd.isna(intervals["pv1power"].iloc[0])
    assert intervals["pv1power"].iloc[1] == 55


def test_splits_change_at_local_midnight_of_target_day() -> None:
    times = pd.DatetimeIndex(
        ["2026-05-31 23:55", "2026-06-01 00:00", "2026-06-20 23:55", "2026-06-21 00:00"],
        tz=TIMEZONE,
    )

    assert assign_splits(times).tolist() == ["train", "validation", "validation", "test"]
