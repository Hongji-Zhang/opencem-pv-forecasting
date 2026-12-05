"""按当地日期配对重抽白天预测，计算 MAE、技能分数和差值的 95% CI。

使用方法：导入 bootstrap_mae，传入一个 split 和提前量的逐样本预测表。
GRU 在每次重抽中先算各个种子的 MAE，再平均，不平均预测值。
种子之间的波动已单独报告，这里的 CI 只反映换一批天的波动，不再叠加种子波动。
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

if __package__:
    from . import config, dataset
else:
    import config
    import dataset


@dataclass
class Interval:
    """统计量的点估计、95% 置信区间和严格小于 0 的重抽比例。"""

    estimate: float
    ci_low: float
    ci_high: float
    p_less_zero: float


def summarize(estimate: float, draws: np.ndarray) -> Interval:
    """直接取重抽结果的 2.5% 和 97.5% 分位数。"""
    low, high = np.percentile(draws, [2.5, 97.5])
    return Interval(float(estimate), float(low), float(high), float(np.mean(draws < 0)))


@dataclass
class BootstrapMAE:
    """各模型的点估计和 MAE 重抽结果。同一重抽序号对应同一批天。"""

    point: dict[str, float]
    draws: dict[str, np.ndarray]
    n_days: int
    n_samples: int

    def mae(self, model: str) -> Interval:
        """给出模型的 MAE 和置信区间。"""
        return summarize(self.point[model], self.draws[model])

    def skill(self, model: str, baseline: str) -> Interval:
        """用每次配对重抽的两个 MAE 计算相对技能分数。"""
        base = self.point[baseline]
        base_draws = self.draws[baseline]
        if base == 0 or np.any(base_draws == 0):
            raise ValueError(f"{baseline} 有 MAE 为 0 的样本，技能分数无法定义")
        return summarize(1 - self.point[model] / base, 1 - self.draws[model] / base_draws)

    def difference(self, model_a: str, model_b: str) -> Interval:
        """计算 A 减 B。负值表示 A 的误差更小。"""
        return summarize(
            self.point[model_a] - self.point[model_b],
            self.draws[model_a] - self.draws[model_b],
        )

    def difference_of_differences(self, a: str, b: str, c: str, d: str) -> Interval:
        """计算 (A - B) - (C - D)，先按次配对求差，再取分位数。"""
        return summarize(
            (self.point[a] - self.point[b]) - (self.point[c] - self.point[d]),
            (self.draws[a] - self.draws[b]) - (self.draws[c] - self.draws[d]),
        )


def shared_day_rows(table: pd.DataFrame, model_columns: list[str], subset: str) -> pd.DataFrame:
    """与 evaluate.py 一样筛白天，再剔除任一模型或实测缺失的行。"""
    day = table["is_day"].fillna(False)
    if subset == "day_curtailed":
        day = day & table["curtailment"].eq("curtailed")
    elif subset == "day_free":
        day = day & table["curtailment"].eq("free")
    elif subset != "day":
        raise ValueError(f"未知白天子集：{subset}")

    selected = table.loc[day, ["target_time", "actual", *model_columns]]
    return selected.dropna(subset=["actual", *model_columns])


def block_dates(target_time: pd.Series) -> pd.Series:
    """用五分钟区间的起点归日，午夜整点归入前一天。"""
    times = pd.to_datetime(target_time)
    if times.isna().any():
        raise ValueError("共同样本中有缺失的 target_time，无法确定要重抽的日期")
    if times.dt.tz is None:
        times = times.dt.tz_localize(config.TIMEZONE)
    else:
        times = times.dt.tz_convert(config.TIMEZONE)
    return (times - dataset.INTERVAL).dt.normalize()


def bootstrap_mae(
    table: pd.DataFrame,
    model_columns: Sequence[str],
    subset: str,
    *,
    groups: dict[str, Sequence[str]] | None = None,
    n_boot: int = 2000,
    seed: int = 0,
) -> BootstrapMAE:
    """从共同样本有放回重抽整天，先累计误差和行数，再算样本加权 MAE。

    groups 可把多列合并为一种模型，例如 {"gru": ["rnn_seed0", ...]}。
    组内列仍必须列在 model_columns 中，以同一份共同样本计算 MAE。
    """
    if n_boot < 1:
        raise ValueError("n_boot 必须是正整数")
    model_columns = list(model_columns)
    if not model_columns:
        raise ValueError("至少需要一列模型预测")
    selected = shared_day_rows(table, model_columns, subset)
    if selected.empty:
        raise ValueError(f"{subset} 没有所有模型共有的有效样本")

    dates = block_dates(selected["target_time"])
    errors = selected[model_columns].astype(float).sub(selected["actual"].astype(float), axis=0).abs()
    by_day = errors.groupby(dates, sort=True)
    day_errors = by_day.sum().to_numpy()
    # 用共同样本，每天给各模型的样本数相同，因此只储存一列样本数。
    day_sizes = by_day.size().to_numpy()
    n_days = len(day_sizes)

    rng = np.random.default_rng(seed)
    sampled_days = rng.integers(n_days, size=(n_boot, n_days))
    draw_counts = np.zeros((n_boot, n_days), dtype=int)
    np.add.at(draw_counts, (np.arange(n_boot)[:, None], sampled_days), 1)

    # 不能先求各天的平均，否则 5 条样本的天会和 100 条样本的天等权。
    draw_mae = (draw_counts @ day_errors) / (draw_counts @ day_sizes)[:, None]
    point_mae = day_errors.sum(axis=0) / len(selected)
    point = dict(zip(model_columns, point_mae))
    draws = dict(zip(model_columns, draw_mae.T))
    for group, members in (groups or {}).items():
        if group in point or not members:
            raise ValueError(f"模型组名重复或无成员：{group}")
        point[group] = np.mean([point[member] for member in members])
        draws[group] = np.mean([draws[member] for member in members], axis=0)

    return BootstrapMAE(point, draws, n_days, len(selected))
