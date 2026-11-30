"""把 1 号逆变器的光伏功率按深圳当地时间重采样到 1 分钟。

运行：.venv/bin/python src/resample.py
"""
import pandas as pd

from config import PROCESSED_DIR
from explore_sampling import load_pv

OUTPUT_PATH = PROCESSED_DIR / "pv_inv1_1min.parquet"


def resample_minutes(pv: pd.DataFrame) -> pd.DataFrame:
    """每一行表示从索引时刻开始的一分钟。"""
    by_minute = pv.set_index("time")["pv1power"].resample(
        "1min", closed="left", label="left"
    )
    # NULL 无法参与平均，所以 n_raw 只计有效读数。完全缺测的分钟保留为 NaN。
    return by_minute.agg(pv1power="mean", n_raw="count")


def main() -> None:
    pv = load_pv(inverter=1)
    minutes = resample_minutes(pv)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    minutes.to_parquet(OUTPUT_PATH, engine="pyarrow")

    missing_minutes = minutes["pv1power"].isna().sum()
    print(f"原始记录 {len(pv):,} 条，生成 {len(minutes):,} 分钟，其中 {missing_minutes:,} 分钟缺测。")
    print(f"已保存到 {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
