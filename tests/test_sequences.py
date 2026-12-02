"""用小数据集核对 RNN 窗口、标准化和 CPU 训练的可复现性。

运行：.venv/bin/python -m pytest tests/test_sequences.py -q
"""

import numpy as np
import pandas as pd
import pytest

from src.config import GRID_OFF_TIME, TIMEZONE
from src.dataset import assign_splits
from src.rnn_model import RNNConfig, Windows, fit_rnn, predict_day
from src.sequences import make_windows

HORIZON = 3
LENGTH = 4
MEASURED_COLUMNS = ["pv1power", "battsoc", "outsumw", "battery_power_w"]


def make_window_data() -> pd.DataFrame:
    """最后一个目标有昨日同一时刻的功率，历史窗口跨过并网到离网的切换。"""
    today = pd.date_range(
        "2026-05-12 18:10", periods=LENGTH + HORIZON, freq="5min", tz=TIMEZONE,
    )
    times = today.insert(0, today[-1] - pd.Timedelta(days=1))
    readings = np.arange(len(times), dtype=float)
    grid_off = pd.Timestamp(GRID_OFF_TIME, tz=TIMEZONE)
    return pd.DataFrame({
        "pv1power": 100 + readings,
        "battsoc": 60 + readings,
        "outsumw": 200 + readings,
        "battery_power_w": 300 + readings,
        "solar_elevation": 20 + readings,
        "split": assign_splits(times),
        "is_day": True,
        "regime": np.where(times < grid_off, "grid", "offgrid"),
        "curtailment": "free",
    }, index=times)


def test_window_ends_at_the_prediction_time_and_ignores_later_readings() -> None:
    data = make_window_data()
    seq, known, y, targets, groups = make_windows(data, HORIZON, LENGTH)
    target_time = data.index[-1]
    prediction_time = data.index[-1 - HORIZON]
    history = data.loc[data.index[1]:prediction_time]

    assert targets.tolist() == [target_time]
    assert groups.index.equals(targets)
    assert groups.loc[target_time, "split"] == "train"
    assert seq.shape == (1, LENGTH, 8)
    np.testing.assert_array_equal(seq[0, :, :5], history[MEASURED_COLUMNS + ["solar_elevation"]])
    np.testing.assert_array_equal(seq[0, :, 7], [0, 0, 0, 1])
    minutes = history.index.hour * 60 + history.index.minute
    angle = 2 * np.pi * minutes / (24 * 60)
    np.testing.assert_allclose(seq[0, :, 5:7], np.column_stack([np.sin(angle), np.cos(angle)]))
    target_angle = 2 * np.pi * (target_time.hour * 60 + target_time.minute) / (24 * 60)
    np.testing.assert_allclose(known[0], [
        data.loc[target_time, "solar_elevation"], np.sin(target_angle), np.cos(target_angle),
        data["pv1power"].iloc[0],
    ])
    assert y[0] == data.loc[target_time, "pv1power"]

    # 目标太阳高度角可提前计算，所以只改预测之后的现场读数和中间各步的高度角。
    updated = data.copy()
    later = updated.index > prediction_time
    updated.loc[later, MEASURED_COLUMNS] = 9_999
    updated.loc[later, "regime"] = "grid"
    updated.loc[later & (updated.index < target_time), "solar_elevation"] = 80
    after_seq, after_known, after_y, after_targets, _ = make_windows(updated, HORIZON, LENGTH)
    pd.testing.assert_index_equal(targets, after_targets)
    np.testing.assert_array_equal(seq, after_seq)
    np.testing.assert_array_equal(known, after_known)
    assert after_y[0] == 9_999


@pytest.mark.parametrize("missing", ["timestamp", "historical_channel", "yesterday"])
def test_incomplete_windows_are_dropped(missing: str) -> None:
    data = make_window_data()
    _, _, _, complete_targets, _ = make_windows(data, HORIZON, LENGTH)
    assert len(complete_targets) == 1
    if missing == "timestamp":
        # 删除中间的一步，之后的读数和目标仍在，不能拿相邻的行补上这一步。
        data = data.drop(data.index[2])
    elif missing == "historical_channel":
        data.loc[data.index[2], "battsoc"] = np.nan
    else:
        data.loc[data.index[0], "pv1power"] = np.nan

    seq, known, y, targets, groups = make_windows(data, HORIZON, LENGTH)
    assert complete_targets[0] in data.index
    assert seq.shape == (0, LENGTH, 8)
    assert known.shape == (0, 4)
    assert len(y) == len(targets) == len(groups) == 0
    assert groups.attrs["n_dropped"] == len(data)


def make_training_windows() -> Windows:
    """只有两个白天离网训练样本应计入统计量，其余组用明显不同的值。"""
    times = pd.DatetimeIndex([
        "2026-05-12 18:20", "2026-05-31 10:00", "2026-05-31 10:05", "2026-05-31 23:00",
        "2026-06-01 10:00", "2026-06-01 10:05", "2026-06-21 10:00", "2026-06-21 10:05",
    ], tz=TIMEZONE, name="target_time")
    signal = np.array([1_000, -2, 2, 2_000, 3_000, 3_500, -1, 1], dtype=np.float32)
    seq = np.full((len(times), LENGTH, 8), 7, dtype=np.float32)
    seq[:, :, 0] = signal[:, None] + np.array([-1, -1, 1, 1])
    known = np.full((len(times), 4), 9, dtype=np.float32)
    known[:, 0] = signal + 10
    y = signal + 100
    groups = pd.DataFrame({
        "split": assign_splits(times),
        "is_day": [True, True, True, False, True, True, True, True],
        "regime": np.where(times < pd.Timestamp(GRID_OFF_TIME, tz=TIMEZONE), "grid", "offgrid"),
        "curtailment": "free",
    }, index=times)
    return seq, known, y, times, groups


def test_scaler_uses_only_selected_training_samples() -> None:
    windows = make_training_windows()
    fit = fit_rnn(windows, RNNConfig("GRU", LENGTH, "offgrid"), seed=0, max_epochs=2)
    scaler = fit.scaler

    assert fit.train_n_samples == 2
    np.testing.assert_array_equal(scaler.seq_mean, [0, 7, 7, 7, 7, 7, 7, 7])
    # 序列第一个通道每个训练窗口的四步都计入，其他通道是常量。
    np.testing.assert_allclose(scaler.seq_std, [np.sqrt(5), 1, 1, 1, 1, 1, 1, 1])
    np.testing.assert_array_equal(scaler.known_mean, [10, 9, 9, 9])
    np.testing.assert_array_equal(scaler.known_std, [2, 1, 1, 1])
    assert scaler.y_mean == 100
    assert scaler.y_std == 2


def test_cpu_training_gives_identical_predictions_with_the_same_seed() -> None:
    windows = make_training_windows()
    seq, known, _, _, groups = windows
    test = groups["split"].eq("test").to_numpy()
    params = RNNConfig("GRU", LENGTH, "offgrid")
    first = fit_rnn(windows, params, seed=0, max_epochs=3)
    second = fit_rnn(windows, params, seed=0, max_epochs=3)

    assert next(first.model.parameters()).device.type == "cpu"
    first_prediction = predict_day(first, seq[test], known[test])
    second_prediction = predict_day(second, seq[test], known[test])
    assert np.ptp(first_prediction) > 0
    np.testing.assert_array_equal(first_prediction, second_prediction)


def test_cpu_training_changes_predictions_with_different_seeds() -> None:
    windows = make_training_windows()
    seq, known, _, _, groups = windows
    test = groups["split"].eq("test").to_numpy()
    params = RNNConfig("GRU", LENGTH, "offgrid")
    first = fit_rnn(windows, params, seed=0, max_epochs=3)
    second = fit_rnn(windows, params, seed=1, max_epochs=3)

    first_prediction = predict_day(first, seq[test], known[test])
    second_prediction = predict_day(second, seq[test], known[test])
    assert not np.array_equal(first_prediction, second_prediction)
