"""核对 1 号逆变器的兼容性以及 2 号逆变器的目标时刻划分。

运行：.venv/bin/python -m pytest tests/test_inverter2.py -q
"""

import sqlite3
from contextlib import closing

import pandas as pd

from src import dataset, resample_system
from src.config import TIMEZONE
from src.features import make_features


def test_inv1_pipeline_matches_original_output(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "measurements.sqlite"
    monkeypatch.setattr(resample_system, "DB_PATH", db_path)
    start = pd.Timestamp("2025-12-01", tz=TIMEZONE)
    end = pd.Timestamp("2026-07-14", tz=TIMEZONE)
    # 四分钟有值、三分钟有值、四分钟有值，分别覆盖限发、未知、不限发。
    sample_readings = [
        (0, 10, 95), (30, 30, 95), (60, 40, 95), (180, 60, 95), (240, 80, 95),
        (300, 100, 97), (360, 200, 97), (480, 300, 97),
        (600, 200, 90), (660, 220, 90), (720, 240, 90), (780, 260, 90),
    ]
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            """CREATE TABLE analog_measurements (
                read_ts REAL, inverter INTEGER, pv1power REAL, battsoc REAL,
                battcurr REAL, battchgpower REAL, battvolt REAL, outsumw REAL, gridpowerw_a REAL
            )"""
        )
        rows = [
            (start.timestamp() + offset, 1, power, soc, -2, 100, 50, 150, 25)
            for offset, power, soc in sample_readings
        ]
        # 这些读数不属于 1 号查询结果，即使它们和正常读数位于同一分钟。
        rows.extend([
            (start.timestamp() - 1, 1, 999, 100, -2, 100, 50, 150, 25),
            (end.timestamp(), 1, 999, 100, -2, 100, 50, 150, 25),
            (start.timestamp() + 1, 2, 999, 100, -2, 100, 50, 150, 25),
        ])
        conn.executemany("INSERT INTO analog_measurements VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
        conn.commit()

    raw = resample_system.load_system()
    pd.testing.assert_frame_equal(raw, resample_system.load_system(inverter=1), check_exact=True)
    inv2_raw = resample_system.load_system(inverter=2, end_exclusive="2026-04-01")
    assert inv2_raw["pv1power"].tolist() == [999.0]
    minutes = resample_system.resample_minutes(raw)
    minute_times = pd.date_range(start, periods=14, freq="1min", name="time")
    nan = float("nan")
    expected_minutes = pd.DataFrame(
        {
            "pv1power": [20, 40, nan, 60, 80, 100, 200, nan, 300, nan, 200, 220, 240, 260],
            "battsoc": [95, 95, nan, 95, 95, 97, 97, nan, 97, nan, 90, 90, 90, 90],
            "battcurr": -2.0,
            "battchgpower": 100.0,
            "battvolt": 50.0,
            "outsumw": 150.0,
            "gridpowerw_a": 25.0,
        },
        index=minute_times,
    )
    expected_minutes.loc[minute_times[[2, 7, 9]]] = nan
    pd.testing.assert_frame_equal(minutes, expected_minutes, check_exact=True)

    # 固定太阳高度的输入，直接核对原版的分组阈值和完整的 5 分钟输出。
    target_times = pd.date_range(
        start + pd.Timedelta(minutes=5), end, freq="5min", inclusive="left", name="time"
    )
    elevation = pd.Series(0.0, index=target_times, name="elevation")
    elevation.iloc[:3] = [6.0, 5.0, 6.0]
    monkeypatch.setattr(dataset, "get_solarposition", lambda *_: elevation.to_frame())
    expected_dataset = pd.DataFrame(
        {
            "pv1power": nan,
            "battsoc": nan,
            "outsumw": nan,
            "battery_power_w": nan,
            "n_valid": 0,
            "solar_elevation": elevation,
            "is_day": False,
            "regime": "grid",
            "split": pd.Series("train", index=target_times, dtype="string"),
            "curtailment": pd.Series(pd.NA, index=target_times, dtype="string"),
        },
        index=target_times,
    )
    first, second, third = target_times[:3]
    measured_columns = ["pv1power", "battsoc", "outsumw", "battery_power_w"]
    expected_dataset.loc[first, measured_columns] = [50.0, 95.0, 150.0, 100.0]
    expected_dataset.loc[third, measured_columns] = [230.0, 90.0, 150.0, 100.0]
    expected_dataset.loc[[first, second, third], "n_valid"] = [4, 3, 4]
    expected_dataset.loc[[first, third], "is_day"] = True
    expected_dataset.loc["2026-05-12 18:25":, "regime"] = "offgrid"
    expected_dataset.loc["2026-06-01 00:00":, "split"] = "validation"
    expected_dataset.loc["2026-06-21 00:00":, "split"] = "test"
    expected_dataset.loc[[first, third], "curtailment"] = ["curtailed", "free"]

    pd.testing.assert_frame_equal(dataset.build_dataset(minutes), expected_dataset, check_exact=True)
    pd.testing.assert_frame_equal(
        dataset.build_dataset(minutes, inverter=1), expected_dataset, check_exact=True
    )


def test_inv2_splits_are_disjoint_and_follow_target_time() -> None:
    minute_times = pd.date_range("2026-02-28 23:40", periods=20, freq="1min", tz=TIMEZONE)
    minutes = pd.DataFrame(
        {
            "pv1power": range(100, 120),
            "battsoc": 85.0,
            "outsumw": 500.0,
            "battvolt": 50.0,
            "battcurr": 2.0,
        },
        index=minute_times,
    )
    table = dataset.build_dataset(minutes, inverter=2)
    features = make_features(table, horizon=3)
    # 目标时间恰好落在测试集开头，但它的预测时间还在验证集。
    test_start = pd.Timestamp("2026-03-01 00:00", tz=TIMEZONE)
    assert table.loc[test_start - pd.Timedelta(minutes=15), "split"] == "validation"
    assert features.loc[test_start, "lag_0"] == 102.0
    assert features.loc[test_start, "actual"] == 117.0
    assert features.loc[test_start, "split"] == "test"

    train = features.index[features["split"].eq("train")]
    validation = features.index[features["split"].eq("validation")]
    test = features.index[features["split"].eq("test")]
    assert table["regime"].eq("grid").all()
    assert features.index.is_unique and features.index.is_monotonic_increasing
    assert len(train) + len(validation) + len(test) == len(features)
    assert train.max() < validation.min() < validation.max() < test.min()
    expected_ranges = [
        ("2025-12-01 00:05", "2026-02-14 23:55"),
        ("2026-02-15 00:00", "2026-02-28 23:55"),
        ("2026-03-01 00:00", "2026-03-31 23:55"),
    ]
    for times, (first_target, last_target) in zip((train, validation, test), expected_ranges):
        assert times.min() == pd.Timestamp(first_target, tz=TIMEZONE)
        assert times.max() == pd.Timestamp(last_target, tz=TIMEZONE)
