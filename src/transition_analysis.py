"""按"发出时刻 → 目标时刻"的电池状态，拆解 LightGBM 相对持续性模型少掉的误差。

为什么做这一步：
论文说 LightGBM 的提升"主要来自限发时段"。独立评审指出，"目标时刻电池满"
并不说明模型预测到了充满的那一刻。这里把测试集样本分成四类：
    没满→没满、没满→充满（转变）、满→满、满→没满（转变）
看每一类贡献了多少"相对持续性少掉的误差"，并给出按天重抽的 95% CI。

只读已保存的预测（data/processed/heldout_predictions.parquet），不重新训练。
样本和表 I 相同：测试集白天、所有模型（含 5 个 GRU 种子）都有预测的目标。

运行：.venv/bin/python src/transition_analysis.py
输出：results/transition/transition_decomposition.csv
      results/transition/threshold_sensitivity.csv
"""

import numpy as np
import pandas as pd

if __package__:
    from . import bootstrap, config, dataset
else:
    import bootstrap
    import config
    import dataset

PREDICTIONS_PATH = config.PROCESSED_DIR / "heldout_predictions.parquet"
DATASET_PATH = config.PROCESSED_DIR / "inv1_5min.parquet"
OUT_DIR = config.RESULTS_DIR / "transition"
# 和表 I 一样的共同样本：所有模型都有预测的行。
COMMON_COLUMNS = ["persistence", "ridge", "lightgbm"] + [f"rnn_seed{i}" for i in range(5)]
FULL_SOC = 95.0
STATES = ["free→free", "free→full", "full→full", "full→free"]
N_BOOT = 2000
SEED = 0


def state_pair(issue_soc: pd.Series, target_soc: pd.Series, threshold: float = FULL_SOC) -> pd.Series:
    """把发出时刻和目标时刻的 SOC 组合成四类状态；任一 SOC 缺失则留空。"""
    issue = np.where(issue_soc >= threshold, "full", "free")
    target = np.where(target_soc >= threshold, "full", "free")
    pairs = pd.Series([f"{a}→{b}" for a, b in zip(issue, target)], index=issue_soc.index)
    return pairs.where(issue_soc.notna() & target_soc.notna())


def load_common_rows(horizon: int) -> pd.DataFrame:
    """取测试集白天的共同样本，并接上发出时刻和目标时刻的 SOC。"""
    predictions = pd.read_parquet(PREDICTIONS_PATH)
    part = predictions.loc[predictions["split"].eq("test") & predictions["horizon"].eq(horizon)]
    rows = bootstrap.shared_day_rows(part, COMMON_COLUMNS, "day")
    soc = pd.read_parquet(DATASET_PATH)["battsoc"]
    target_time = pd.DatetimeIndex(rows["target_time"])
    # 发出时刻 = 目标时刻往前 h 个区间；这一刻的 SOC 在发出预测时已经知道。
    rows["issue_soc"] = soc.reindex(target_time - horizon * dataset.INTERVAL).to_numpy()
    rows["target_soc"] = soc.reindex(target_time).to_numpy()
    return rows


def error_reduction(rows: pd.DataFrame) -> pd.Series:
    """每个样本上 LightGBM 比持续性少掉的绝对误差（正值表示 LightGBM 更好）。"""
    actual = rows["actual"].astype(float)
    return (rows["persistence"] - actual).abs() - (rows["lightgbm"] - actual).abs()


def decompose(rows: pd.DataFrame, threshold: float = FULL_SOC) -> pd.DataFrame:
    """按四类状态汇总样本数、两种模型的 MAE、少掉的误差及其占比。"""
    pairs = state_pair(rows["issue_soc"], rows["target_soc"], threshold)
    reduction = error_reduction(rows)
    total = reduction.sum()
    actual = rows["actual"].astype(float)
    records = []
    for state in STATES:
        mask = pairs.eq(state)
        records.append({
            "state": state,
            "n_samples": int(mask.sum()),
            "persistence_mae_w": float((rows.loc[mask, "persistence"] - actual[mask]).abs().mean()),
            "lightgbm_mae_w": float((rows.loc[mask, "lightgbm"] - actual[mask]).abs().mean()),
            "reduction_share": float(reduction[mask].sum() / total),
        })
    return pd.DataFrame(records)


def bootstrap_shares(rows: pd.DataFrame, threshold: float = FULL_SOC) -> pd.DataFrame:
    """整天有放回重抽，每次重算各类状态占总减少量的比例，取 2.5% 和 97.5% 分位数。"""
    pairs = state_pair(rows["issue_soc"], rows["target_soc"], threshold)
    reduction = error_reduction(rows)
    dates = bootstrap.block_dates(rows["target_time"])
    # 每天、每类状态的减少量之和；状态缺失的样本只计入总量。
    per_state = pd.DataFrame({state: reduction.where(pairs.eq(state), 0.0) for state in STATES})
    day_state = per_state.groupby(dates.to_numpy()).sum().to_numpy()
    day_total = reduction.groupby(dates.to_numpy()).sum().to_numpy()

    rng = np.random.default_rng(SEED)
    n_days = len(day_total)
    counts = np.zeros((N_BOOT, n_days), dtype=int)
    np.add.at(counts, (np.arange(N_BOOT)[:, None], rng.integers(n_days, size=(N_BOOT, n_days))), 1)
    shares = (counts @ day_state) / (counts @ day_total)[:, None]
    low, high = np.percentile(shares, [2.5, 97.5], axis=0)
    return pd.DataFrame({"state": STATES, "share_ci_low": low, "share_ci_high": high, "n_days": n_days})


def build_decomposition() -> pd.DataFrame:
    """四个提前量各做一次拆解，并附上 CI。"""
    tables = []
    for horizon in (1, 3, 6, 12):
        rows = load_common_rows(horizon)
        table = decompose(rows).merge(bootstrap_shares(rows), on="state")
        table.insert(0, "horizon", horizon)
        table["n_common"] = len(rows)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def build_threshold_sensitivity(horizon: int = 3) -> pd.DataFrame:
    """把"满"的阈值换成 93% 和 97%，看结论是否依赖 95% 这个选择。"""
    rows = load_common_rows(horizon)
    tables = []
    for threshold in (93.0, 95.0, 97.0):
        table = decompose(rows, threshold)
        table.insert(0, "threshold_soc", threshold)
        tables.append(table)
    result = pd.concat(tables, ignore_index=True)
    result.insert(0, "horizon", horizon)
    return result


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    decomposition = build_decomposition()
    sensitivity = build_threshold_sensitivity()
    decomposition.to_csv(OUT_DIR / "transition_decomposition.csv", index=False, float_format="%.6f")
    sensitivity.to_csv(OUT_DIR / "threshold_sensitivity.csv", index=False, float_format="%.6f")
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(decomposition.round(3).to_string(index=False))
        print()
        print(sensitivity.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
