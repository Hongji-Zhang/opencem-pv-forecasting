"""为每个目标时刻构造 Ridge 模型的输入特征和评估分组。

使用方法：在模型脚本中导入 make_features，传入 5 分钟数据和提前步数。
"""

import numpy as np
import pandas as pd

if __package__:
    from .dataset import INTERVAL
else:
    from dataset import INTERVAL


LAG_COLUMNS = [f"lag_{k}" for k in range(12)]
FEATURE_COLUMNS = LAG_COLUMNS + [
    "yesterday", "elev_now", "elev_target", "hour_sin", "hour_cos",
    "soc_0", "load_0", "batt_power_0", "is_offgrid",
]


def make_features(data: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """以目标时刻为索引，返回特征、实测功率和目标时刻的分组。"""
    one_day = pd.Timedelta(days=1)
    if not 1 <= horizon < one_day // INTERVAL:
        raise ValueError("提前量必须在 1 到 287 步之间，保证昨日功率已经可用。")

    target_times = data.index
    prediction_times = target_times - horizon * INTERVAL
    power = data["pv1power"]
    features = pd.DataFrame(index=target_times.rename("target_time"))

    # 按时间戳取历史值，避免跨过断档误取相邻行。转成数组后按目标行写入。
    for lag, column in enumerate(LAG_COLUMNS):
        features[column] = power.reindex(prediction_times - lag * INTERVAL).to_numpy()
    features["yesterday"] = power.reindex(target_times - one_day).to_numpy()

    current = data.reindex(prediction_times)
    # 太阳高度角和钟表时间可提前确定，直接复用数据集中算好的太阳高度角。
    features["elev_now"] = current["solar_elevation"].to_numpy()
    features["elev_target"] = data["solar_elevation"].to_numpy()
    minutes = target_times.hour * 60 + target_times.minute
    angle = 2 * np.pi * minutes / (24 * 60)
    features["hour_sin"] = np.sin(angle)
    features["hour_cos"] = np.cos(angle)

    features["soc_0"] = current["battsoc"].to_numpy()
    features["load_0"] = current["outsumw"].to_numpy()
    features["batt_power_0"] = current["battery_power_w"].to_numpy()
    features["is_offgrid"] = current["regime"].map({"grid": 0, "offgrid": 1}).to_numpy()

    # 这些列用于训练标签、划分和评估，模型输入只取 FEATURE_COLUMNS。
    features["actual"] = power.to_numpy()
    for column in ["split", "is_day", "regime", "curtailment"]:
        features[column] = data[column]
    return features
