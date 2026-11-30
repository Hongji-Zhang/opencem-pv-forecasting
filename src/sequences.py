"""按目标时刻构造循环网络所用的历史窗口。

使用方法：导入 make_windows，传入 5 分钟数据、提前步数和窗口长度。
"""

import numpy as np
import pandas as pd

if __package__:
    from .dataset import INTERVAL
    from .features import make_features
else:
    from dataset import INTERVAL
    from features import make_features


HISTORY_COLUMNS = [
    "pv1power", "battsoc", "outsumw", "battery_power_w", "solar_elevation",
    "hour_sin", "hour_cos", "is_offgrid",
]
KNOWN_COLUMNS = ["elev_target", "hour_sin", "hour_cos", "yesterday"]
GROUP_COLUMNS = ["split", "is_day", "regime", "curtailment"]


def make_windows(
    data: pd.DataFrame, horizon: int, length: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DatetimeIndex, pd.DataFrame]:
    """返回完整样本的历史窗口、已知量、实测功率、目标时刻及目标分组。

    窗口形状为 [样本数, 步数, 8]，已知量形状为 [样本数, 4]。
    分组的 attrs 记录因输入或目标缺失而剔除的总数和各划分的数量。
    """
    if length < 1:
        raise ValueError("历史窗口至少需要一步。")

    # 与 Ridge 共用昨日功率、目标时刻已知量和评估分组的定义。
    targets = make_features(data, horizon)
    target_times = targets.index
    prediction_times = target_times - horizon * INTERVAL
    known = targets[KNOWN_COLUMNS].to_numpy(dtype=np.float32, na_value=np.nan)
    actual = targets["actual"].to_numpy(dtype=np.float32, na_value=np.nan)
    complete = np.isfinite(known).all(axis=1) & np.isfinite(actual)

    history = data[HISTORY_COLUMNS[:5]].copy()
    # 这些时钟特征按行自己的时间算好，再和实际读数一起按历史时间戳取值。
    for column in ("hour_sin", "hour_cos"):
        history[column] = targets[column].to_numpy()
    history["is_offgrid"] = data["regime"].map({"grid": 0, "offgrid": 1})

    sequence = np.empty((len(data), length, len(HISTORY_COLUMNS)), dtype=np.float32)
    for step, lag in enumerate(range(length - 1, -1, -1)):
        # 缺失的时间戳会得到 NaN，不能拿行号相邻的记录来补。
        step_times = prediction_times - lag * INTERVAL
        values = history.reindex(step_times).to_numpy(dtype=np.float32, na_value=np.nan)
        sequence[:, step, :] = values
        complete &= np.isfinite(values).all(axis=1)

    groups = targets.loc[complete, GROUP_COLUMNS].copy()
    groups.attrs["n_dropped"] = len(target_times) - len(groups)
    groups.attrs["n_dropped_by_split"] = targets.loc[~complete, "split"].value_counts().to_dict()
    return sequence[complete], known[complete], actual[complete], groups.index, groups
