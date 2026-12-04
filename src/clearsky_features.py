"""为 5 分钟光伏预测添加晴空特征。

用法：在模型脚本中调用 add_clearsky_features(make_features(data, h), data, h)。
功率（W）除以晴空 GHI（W/m²）所得的晴空指数带有系统容量的比例系数，
量纲为 m²，取值也不限定在 0 到 1。树模型可以直接使用这个比值。
"""

import pandas as pd

if __package__:
    from .clearsky import interval_clearsky_ghi
    from .dataset import INTERVAL
    from .features import LAG_COLUMNS
    from .smart_persistence import MIN_CLEARSKY_GHI, smart_persistence
else:
    from clearsky import interval_clearsky_ghi
    from dataset import INTERVAL
    from features import LAG_COLUMNS
    from smart_persistence import MIN_CLEARSKY_GHI, smart_persistence

CSI_COLUMNS = [f"csi_{k}" for k in range(len(LAG_COLUMNS))]
CLEARSKY_FEATURE_COLUMNS = ["cs_now", "cs_target"] + CSI_COLUMNS + [
    "csi_mean_12", "csi_std_12", "smart_persistence",
]


def add_clearsky_features(
    features: pd.DataFrame, data: pd.DataFrame, horizon: int,
) -> pd.DataFrame:
    """返回以目标时刻为索引的特征副本，功率只取预测发出时刻及之前。"""
    result = features.copy()
    target_times = result.index
    prediction_times = target_times - horizon * INTERVAL

    # 有实测功率的历史时刻都在 data.index。发出时刻即使缺测也能提前算晴空值。
    clearsky = interval_clearsky_ghi(data.index.union(prediction_times))
    result["cs_now"] = clearsky.reindex(prediction_times).to_numpy()
    result["cs_target"] = clearsky.reindex(target_times).to_numpy()

    for lag, lag_column in enumerate(LAG_COLUMNS):
        lag_ghi = clearsky.reindex(prediction_times - lag * INTERVAL)
        # 查表按历史时间，除法则按对应的目标行。低太阳时避免小分母放大误差。
        lag_ghi.index = target_times
        result[CSI_COLUMNS[lag]] = result[lag_column] / lag_ghi.where(lag_ghi >= MIN_CLEARSKY_GHI)

    csi = result[CSI_COLUMNS]
    enough_history = csi.count(axis=1) >= 6
    result["csi_mean_12"] = csi.mean(axis=1).where(enough_history)
    result["csi_std_12"] = csi.std(axis=1, ddof=1).where(enough_history)
    result["smart_persistence"], _ = smart_persistence(
        result["lag_0"], result["cs_now"], result["cs_target"],
    )
    return result
