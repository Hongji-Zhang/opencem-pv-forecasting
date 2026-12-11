"""将 1 号逆变器的光伏、电池、负载和电网读数按分钟取平均。

运行：.venv/bin/python src/resample_system.py
"""

import sqlite3
from contextlib import closing

import pandas as pd

if __package__:
    from .config import DB_PATH, PROCESSED_DIR, TIMEZONE
else:
    from config import DB_PATH, PROCESSED_DIR, TIMEZONE

START_DATE = "2025-12-01"
END_EXCLUSIVE = "2026-07-14"
OUTPUT_PATH = PROCESSED_DIR / "inv1_system_1min.parquet"


def load_system(
    inverter: int = 1,
    *,
    start_date: str = START_DATE,
    end_exclusive: str = END_EXCLUSIVE,
) -> pd.DataFrame:
    """只读查询目标时段的原始读数。"""
    # 起止日期按深圳时间解释，再换算成数据库使用的 Unix 秒。
    start_ts = pd.Timestamp(start_date, tz=TIMEZONE).timestamp()
    end_ts = pd.Timestamp(end_exclusive, tz=TIMEZONE).timestamp()
    with closing(sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)) as conn:
        return pd.read_sql_query(
            """SELECT read_ts, pv1power, battsoc, battcurr, battchgpower,
                      battvolt, outsumw, gridpowerw_a
               FROM analog_measurements
               WHERE inverter = ? AND read_ts >= ? AND read_ts < ?
               ORDER BY read_ts""",
            conn,
            params=(inverter, start_ts, end_ts),
        )


def resample_minutes(raw: pd.DataFrame) -> pd.DataFrame:
    """每行表示从索引时刻开始的一分钟。"""
    times = pd.to_datetime(raw["read_ts"], unit="s", utc=True).dt.tz_convert(TIMEZONE)
    measurements = raw.drop(columns="read_ts").set_index(times.rename("time"))
    # 每列独立计算平均值，没有有效读数的分钟保留为 NaN。
    return measurements.resample("1min", closed="left", label="left").mean()


def main() -> None:
    raw = load_system()
    minutes = resample_minutes(raw)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    minutes.to_parquet(OUTPUT_PATH, engine="pyarrow")
    print(f"原始记录 {len(raw):,} 条，生成 {len(minutes):,} 分钟。")
    print(f"当地时间：{minutes.index.min()} 至 {minutes.index.max()}")
    print(f"已保存到 {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
