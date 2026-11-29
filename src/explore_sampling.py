"""第 1 步-数据探索：统计 1 号逆变器的采样间隔和数据断档。

运行：.venv/bin/python src/explore_sampling.py
"""
import sqlite3

import pandas as pd

from config import DB_PATH as DB, TIMEZONE

GAP_THRESHOLD = pd.Timedelta(minutes=5)  # 相邻两条记录间隔超过 5 分钟，就算"断档"


def load_pv(inverter: int = 1) -> pd.DataFrame:
    """只读出时间戳和光伏功率两列，并把 UTC 时间转成深圳当地时间。"""
    # mode=ro：只读打开，避免误改数据库
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    df = pd.read_sql_query(
        "SELECT read_ts, pv1power FROM analog_measurements "
        "WHERE inverter = ? ORDER BY read_ts",
        con,
        params=(inverter,),
    )
    con.close()
    df["time"] = (
        pd.to_datetime(df["read_ts"], unit="s", utc=True)
        .dt.tz_convert(TIMEZONE)
    )
    return df


def main() -> None:
    df = load_pv(inverter=1)
    print(f"总行数: {len(df):,}")
    print(f"时间范围（当地时间）: {df['time'].min()}  →  {df['time'].max()}")

    # 1) 采样间隔：相邻两条记录的时间差
    dt = df["time"].diff().dropna()
    print("\n=== 采样间隔（秒）分布 ===")
    print(dt.dt.total_seconds().describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).round(1))

    # 2) 断档：时间差 > 5 分钟的地方
    gaps = df.loc[dt.index[dt > GAP_THRESHOLD], "time"].to_frame("gap_end")
    gaps["gap_start"] = df["time"].shift(1).loc[gaps.index]
    gaps["length"] = gaps["gap_end"] - gaps["gap_start"]
    gaps = gaps.sort_values("length", ascending=False)

    span = df["time"].max() - df["time"].min()
    print(f"\n=== 断档（间隔 > {GAP_THRESHOLD}）===")
    print(f"断档次数: {len(gaps)}")
    print(f"断档总时长: {gaps['length'].sum()}  （占全部时间跨度 {gaps['length'].sum() / span:.1%}）")
    print("\n最长的 10 次断档：")
    print(gaps[["gap_start", "gap_end", "length"]].head(10).to_string(index=False))

    # 3) 光伏功率本身的缺失（SQL NULL）和基本统计
    print("\n=== pv1power（单位 W）===")
    print(f"NULL 缺失: {df['pv1power'].isna().sum():,} 行")
    print(f"等于 0 的比例: {(df['pv1power'] == 0).mean():.1%}  （主要是夜间）")
    print(df["pv1power"].describe().round(1))

    # 4) 每月的数据覆盖率：如果按 1 分钟一个点，实际有数据的分钟占多少
    minutes = df.set_index("time")["pv1power"].resample("1min").count()
    # 注意：resample 只覆盖从第一条到最后一条记录之间，所以首尾两个月是"相对已有区间"的覆盖率
    month = minutes.index.tz_localize(None).to_period("M")  # 去掉时区再按月分组，避免警告
    coverage = (minutes > 0).groupby(month).mean()
    print("\n=== 每月覆盖率（有数据的分钟 / 该月总分钟）===")
    print((coverage * 100).round(1).astype(str) + "%")


if __name__ == "__main__":
    main()
