"""晴空模型：计算"完全无云时"的理论水平面总辐照度（GHI，W/m²）。

使用 pvlib 的 Ineichen 晴空模型。它需要的大气浑浊度（Linke turbidity）
来自 pvlib 自带的月度气候值文件，所以**不需要联网，也不需要任何实测数据**。
晴空 GHI 只由时间和站点位置决定，可以提前算出来，用作特征或基线都不算泄漏。

用法：
    from clearsky import interval_clearsky_ghi
    ghi = interval_clearsky_ghi(data.index)   # 与 5 分钟数据的时间戳对齐
"""

import numpy as np
import pandas as pd
import pvlib

if __package__:
    from . import config
    from .dataset import INTERVAL
else:
    import config
    from dataset import INTERVAL

# 区间平均时使用的采样点数：每分钟取一个中点
POINTS_PER_INTERVAL = int(INTERVAL / pd.Timedelta(minutes=1))


def site_location() -> pvlib.location.Location:
    """站点位置。海拔未知，用 pvlib 默认值 0 m（对晴空 GHI 影响很小）。"""
    return pvlib.location.Location(
        config.SITE_LATITUDE, config.SITE_LONGITUDE, tz=config.TIMEZONE,
    )


def clearsky_ghi(times: pd.DatetimeIndex) -> pd.Series:
    """给定瞬时时刻，返回晴空 GHI（W/m²）。夜间为 0。"""
    clearsky = site_location().get_clearsky(times, model="ineichen")
    return clearsky["ghi"].clip(lower=0)


def interval_clearsky_ghi(end_times: pd.DatetimeIndex) -> pd.Series:
    """返回与 5 分钟数据对齐的**区间平均**晴空 GHI，索引就是传入的 end_times。

    为什么不直接用 end_times 时刻的值：数据集里时间戳 t 标的是区间**结束**时刻，
    功率是 [t−5min, t) 内的平均值。如果晴空值取在 t，就比功率晚了约 2.5 分钟，
    早晚太阳变化快的时候会带来系统偏差。

    做法：在区间内每分钟的中点（t−4.5min, t−3.5min, …, t−0.5min）计算晴空 GHI，
    再取平均。这和功率"先按分钟平均、再按 5 分钟平均"的做法一一对应。
    """
    offsets = [
        pd.Timedelta(minutes=k + 0.5) for k in range(POINTS_PER_INTERVAL)
    ]
    samples = [clearsky_ghi(end_times - offset).to_numpy() for offset in offsets]
    mean_ghi = np.mean(samples, axis=0)
    return pd.Series(mean_ghi, index=end_times, name="ghi_clearsky")
