"""将 1 号逆变器的分钟数据转换成按区间结束时刻标记的建模数据集。

运行：.venv/bin/python src/dataset.py
"""

import pandas as pd
from pvlib.solarposition import get_solarposition

if __package__:
    from . import config
else:
    import config

MINUTE_PATH = config.PROCESSED_DIR / "inv1_system_1min.parquet"
DATASET_PATH = config.PROCESSED_DIR / "inv1_5min.parquet"
INTERVAL = pd.Timedelta(minutes=5)
MIN_VALID_MINUTES = 4
SPLIT_RANGES = {
    "train": ("2025-12-01", "2026-06-01"),
    "validation": ("2026-06-01", "2026-06-21"),
    "test": ("2026-06-21", "2026-07-14"),
}
INV2_SPLIT_RANGES = {
    "train": ("2025-12-01", "2026-02-15"),
    "validation": ("2026-02-15", "2026-03-01"),
    "test": ("2026-03-01", "2026-04-01"),
}


def get_split_ranges(inverter: int) -> dict[str, tuple[str, str]]:
    """按逆变器选择固定的实验日期，保留 1 号的原划分。"""
    return {1: SPLIT_RANGES, 2: INV2_SPLIT_RANGES}[inverter]


def aggregate_5min(minutes: pd.DataFrame) -> pd.DataFrame:
    """对分钟起点标签做聚合，每列至少需要四个有效分钟。"""
    readings = minutes[["pv1power", "battsoc", "outsumw"]].copy()
    # 先逐分钟计算电池功率，再平均。字典定义电流为正表示放电，所以取负号。
    readings["battery_power_w"] = -minutes["battvolt"] * minutes["battcurr"]

    # 例如 00:00 到 00:04 的分钟读数到 00:05 才全部可用。
    windows = readings.resample(INTERVAL, closed="left", label="right")
    counts = windows.count()
    aggregated = windows.mean().where(counts >= MIN_VALID_MINUTES)
    aggregated["n_valid"] = counts["pv1power"]
    return aggregated


def assign_splits(times: pd.DatetimeIndex, inverter: int = 1) -> pd.Series:
    """按带时区的目标时刻划分，起始时间包含在内，结束时间排除。"""
    splits = pd.Series(pd.NA, index=times, dtype="string", name="split")
    for split, (start, end) in get_split_ranges(inverter).items():
        start_time = pd.Timestamp(start, tz=config.TIMEZONE)
        end_time = pd.Timestamp(end, tz=config.TIMEZONE)
        splits.loc[(times >= start_time) & (times < end_time)] = split
    return splits


def build_dataset(minutes: pd.DataFrame, inverter: int = 1) -> pd.DataFrame:
    """返回完整时间网格上的 5 分钟数据及目标时刻的评估分组。"""
    split_ranges = get_split_ranges(inverter)
    start = pd.Timestamp(split_ranges["train"][0], tz=config.TIMEZONE)
    end = pd.Timestamp(split_ranges["test"][1], tz=config.TIMEZONE)
    minute_grid = pd.date_range(start, end, freq="1min", inclusive="left", name="time")
    # 保留缺测分钟的位置，让完整日期范围都留在评估里。
    minutes = minutes.tz_convert(config.TIMEZONE).reindex(minute_grid)
    dataset = aggregate_5min(minutes)
    # 最后一个区间的结束时刻已越过测试边界，不能算进测试集。
    dataset = dataset.loc[dataset.index < end].copy()

    solar = get_solarposition(dataset.index, config.SITE_LATITUDE, config.SITE_LONGITUDE)
    dataset["solar_elevation"] = solar["elevation"]
    dataset["is_day"] = dataset["solar_elevation"] > 5

    grid_off = pd.Timestamp(config.GRID_OFF_TIME, tz=config.TIMEZONE)
    dataset["regime"] = "grid"
    dataset.loc[dataset.index >= grid_off, "regime"] = "offgrid"
    dataset["split"] = assign_splits(dataset.index, inverter=inverter)

    # 目标区间的 SOC 只用于评估分组。SOC 不足四个有效分钟时分组留空。
    dataset["curtailment"] = pd.Series(pd.NA, index=dataset.index, dtype="string")
    dataset.loc[dataset["battsoc"] >= 95, "curtailment"] = "curtailed"
    dataset.loc[dataset["battsoc"] < 95, "curtailment"] = "free"
    return dataset


def print_split_counts(dataset: pd.DataFrame) -> None:
    """打印各划分的时间点数与光伏实测可用数。"""
    for split in SPLIT_RANGES:
        rows = dataset.loc[dataset["split"] == split]
        day = rows["is_day"]
        grid = rows["regime"] == "grid"
        offgrid = rows["regime"] == "offgrid"
        has_pv = rows["pv1power"].notna()
        print(
            f"{split}: 全部 {len(rows):,}，白天 {day.sum():,}，"
            f"并网 {grid.sum():,}（白天 {(day & grid).sum():,}），"
            f"离网 {offgrid.sum():,}（白天 {(day & offgrid).sum():,}），"
            f"光伏有效 {has_pv.sum():,}（白天 {(day & has_pv).sum():,}）"
        )


def main() -> None:
    dataset = build_dataset(pd.read_parquet(MINUTE_PATH))
    dataset.to_parquet(DATASET_PATH, engine="pyarrow")
    print(f"当地时间 {dataset.index.min()} 至 {dataset.index.max()}，共 {len(dataset):,} 行。")
    print_split_counts(dataset)
    print(f"已保存到 {DATASET_PATH}")


if __name__ == "__main__":
    main()
