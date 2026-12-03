"""晴空持续性（smart persistence）基线，以及各模型相对两种基线的技能分数。

晴空持续性假设"被云挡掉的比例"在提前量内不变：
    ŷ(t+h) = y(t) × GHI_cs(t+h) / GHI_cs(t)
其中 GHI_cs 是晴空 GHI（见 clearsky.py），只由时间和位置决定，提前可知，不算泄漏。
板子的面积、朝向等未知量在比值里被约掉了，所以不需要光伏系统的参数。

低太阳保护：GHI_cs(t) < 20 W/m²（天还没亮或刚亮）时比值不可靠，退回普通持续性 y(t)。
这个阈值是事先定好的，没有在任何数据上调过。

本脚本**不训练任何模型**，只读取 rnn_model.py 保存的逐样本预测：
    data/processed/heldout_predictions.parquet

运行：
    .venv/bin/python src/rnn_model.py          # 先生成上面的文件（约 10 分钟）
    .venv/bin/python src/smart_persistence.py
输出：results/clearsky/ 下的 CSV 和 PNG
"""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __package__:
    from . import baseline, config, dataset, evaluate
    from .clearsky import interval_clearsky_ghi
else:
    import baseline
    import config
    import dataset
    import evaluate
    from clearsky import interval_clearsky_ghi

PREDICTIONS_PATH = config.PROCESSED_DIR / "heldout_predictions.parquet"
COMPARISON_PATH = config.RESULTS_DIR / "rnn" / "comparison.csv"
OUT_DIR = config.RESULTS_DIR / "clearsky"
MIN_CLEARSKY_GHI = 20.0  # W/m²，低于它就退回普通持续性
SEEDS = (0, 1, 2, 3, 4)
GRU_COLUMNS = [f"rnn_seed{seed}" for seed in SEEDS]
# 四方比较用的同样本：这四列都有值的行（与 results/rnn/comparison.csv 一致）
SHARED_COLUMNS = ["persistence", "ridge", "lightgbm", "rnn_seed0"]
EVAL_COLUMNS = ["actual", "split", "is_day", "regime", "curtailment", "horizon"]
REPORT_SUBSETS = ["day", "day_curtailed", "day_free"]


def smart_persistence(
    y_now: pd.Series, clearsky_now: pd.Series, clearsky_target: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    """返回（晴空持续性预测, 是否触发了低太阳保护）。三个输入要按行对齐。"""
    low_sun = clearsky_now < MIN_CLEARSKY_GHI
    # 低太阳时分母太小，比值会爆掉；先把分母换成 NaN，再用普通持续性补上
    ratio = clearsky_target / clearsky_now.where(~low_sun)
    prediction = (y_now * ratio).where(~low_sun, y_now)
    return prediction.clip(lower=0), low_sun & y_now.notna()


def add_smart_persistence(table: pd.DataFrame) -> pd.DataFrame:
    """给逐样本预测表加上晴空值和晴空持续性预测。"""
    table = table.copy()
    issue_time = table["target_time"] - table["horizon"] * dataset.INTERVAL
    # 在覆盖全部所需时刻的 5 分钟网格上算一次晴空值，再按时间查表
    grid = pd.date_range(issue_time.min(), table["target_time"].max(), freq=dataset.INTERVAL)
    clearsky = interval_clearsky_ghi(grid)
    table["clearsky_now"] = clearsky.reindex(issue_time).to_numpy()
    table["clearsky_target"] = clearsky.reindex(table["target_time"]).to_numpy()
    table["smart_persistence"], table["low_sun_fallback"] = smart_persistence(
        table["persistence"], table["clearsky_now"], table["clearsky_target"],
    )
    return table


def score_column(table: pd.DataFrame, column: str, shared: pd.Series) -> pd.DataFrame:
    """用统一的 evaluate 给某一列预测打分，只在同样本上计分。"""
    frame = table[EVAL_COLUMNS].copy()
    frame["prediction"] = table[column].where(shared)
    frame.index = table["target_time"]
    scores = evaluate.evaluate(frame)
    scores.insert(0, "model", column)
    return scores


def score_all(table: pd.DataFrame) -> pd.DataFrame:
    """持续性、晴空持续性、Ridge、LightGBM、GRU 5 个种子，在同一批样本上计分。"""
    shared = table[SHARED_COLUMNS].notna().all(axis=1)
    columns = ["persistence", "smart_persistence", "ridge", "lightgbm"] + GRU_COLUMNS
    return pd.concat([score_column(table, c, shared) for c in columns], ignore_index=True)


def check_matches_comparison(scores: pd.DataFrame) -> None:
    """自检：同样本上的持续性 / Ridge / LightGBM / GRU 种子 0 必须和 PR #12 的 comparison.csv 一致。"""
    reference = pd.read_csv(COMPARISON_PATH)
    reference["model"] = reference["model"].replace({"rnn": "rnn_seed0"})
    keys = ["model", "split", "horizon", "subset"]
    merged = scores.merge(reference, on=keys, suffixes=("", "_ref"), validate="one_to_one")
    for column in ("mae_w", "rmse_w", "n_samples"):
        gap = (merged[column] - merged[f"{column}_ref"]).abs().max()
        if not gap < 1e-4:
            raise ValueError(f"与 comparison.csv 不一致：{column} 最大差 {gap}")
    print(f"自检通过：{len(merged)} 行指标与 results/rnn/comparison.csv 一致。")


def build_skill_table(scores: pd.DataFrame) -> pd.DataFrame:
    """每个模型相对普通持续性和晴空持续性的 MAE 技能分数；GRU 汇总 5 个种子。"""
    scores = scores.loc[scores["subset"].isin(REPORT_SUBSETS)]
    keys = ["split", "horizon", "subset"]
    naive = scores.loc[scores["model"].eq("persistence")].set_index(keys)["mae_w"]
    smart = scores.loc[scores["model"].eq("smart_persistence")].set_index(keys)["mae_w"]

    scored = scores.set_index(keys).copy()
    scored["skill_naive"] = 1 - scored["mae_w"] / naive.reindex(scored.index)
    scored["skill_smart"] = 1 - scored["mae_w"] / smart.reindex(scored.index)
    scored = scored.reset_index()

    # GRU：先算每个种子的技能分数，再取均值和样本标准差
    is_gru = scored["model"].isin(GRU_COLUMNS)
    gru = scored.loc[is_gru].groupby(keys).agg(
        mae_w=("mae_w", "mean"), mae_std_w=("mae_w", "std"),
        skill_naive=("skill_naive", "mean"), skill_naive_std=("skill_naive", "std"),
        skill_smart=("skill_smart", "mean"), skill_smart_std=("skill_smart", "std"),
        n_samples=("n_samples", "first"),
    ).reset_index()
    gru["model"] = "gru"

    others = scored.loc[~is_gru, keys + ["model", "mae_w", "skill_naive", "skill_smart", "n_samples"]]
    table = pd.concat([others, gru], ignore_index=True)
    order = {"persistence": 0, "smart_persistence": 1, "ridge": 2, "lightgbm": 3, "gru": 4}
    table["_order"] = table["model"].map(order)
    table = table.sort_values(["split", "subset", "horizon", "_order"]).drop(columns="_order")
    columns = ["split", "subset", "horizon", "model", "n_samples", "mae_w", "mae_std_w",
               "skill_naive", "skill_naive_std", "skill_smart", "skill_smart_std"]
    return table[columns]


def plot_clearsky_check(table: pd.DataFrame, path) -> None:
    """健全性检查：测试集发电量最高的一天，实测功率与缩放后的晴空 GHI 叠画。"""
    test = table.loc[table["split"].eq("test") & table["horizon"].eq(1)].set_index("target_time")
    label, date, energy = baseline.select_test_days(test)[0]
    end = date + pd.Timedelta(days=1)
    day = test.loc[(test.index > date) & (test.index <= end)]
    # 只为比较"形状和时间"，把晴空曲线按当天最大值缩放到与实测同一高度
    scale = day["actual"].max() / day["clearsky_target"].max()
    fig, ax = plt.subplots(figsize=(10, 4.2), layout="constrained")
    ax.plot(day.index, day["actual"], color="#202631", lw=1.5, label="Actual PV power")
    ax.plot(day.index, day["clearsky_target"] * scale, color="#e69f00", lw=1.8,
            label=f"Clear-sky GHI x {scale:.2f} (scaled to the day's max)")
    ax.set_title(f"Clear-sky timing check: {date:%Y-%m-%d} (highest-energy test day, {energy:.2f} kWh)")
    ax.set_ylabel("PV power (W)")
    ax.set_xlabel(f"Local time ({config.TIMEZONE}), 5-min interval end")
    ax.set_xlim(date, end)
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 2), tz=config.TIMEZONE))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=config.TIMEZONE))
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_skill_two_baselines(skill: pd.DataFrame, path) -> None:
    """测试集白天，三个子集上各模型相对晴空持续性的技能分数。"""
    test = skill.loc[skill["split"].eq("test")]
    titles = {"day": "All daytime", "day_curtailed": "Curtailed (SOC >= 95%)",
              "day_free": "Not curtailed (SOC < 95%)"}
    styles = {"ridge": ("Ridge", "#d55e00"), "lightgbm": ("LightGBM", "#009e73"),
              "gru": ("GRU (5 seeds)", "#6a3d9a")}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True, layout="constrained")
    for ax, (subset, title) in zip(axes, titles.items()):
        part = test.loc[test["subset"].eq(subset)]
        for model, (label, color) in styles.items():
            rows = part.loc[part["model"].eq(model)].sort_values("horizon")
            yerr = rows["skill_smart_std"] if model == "gru" else None
            ax.errorbar(rows["horizon"] * 5, rows["skill_smart"], yerr=yerr, marker="o",
                        capsize=3, color=color, label=label)
        ax.axhline(0, color="black", lw=1, linestyle="--")
        ax.set_title(title)
        ax.set_xlabel("Forecast horizon (minutes)")
        ax.set_xticks([5, 15, 30, 60])
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("MAE skill vs smart persistence")
    axes[0].legend(loc="upper left")
    fig.suptitle("Test set, daytime: skill relative to clear-sky (smart) persistence")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_test_days(table: pd.DataFrame, path) -> None:
    """三个代表测试日，h=3：实测、普通持续性、晴空持续性、LightGBM。"""
    test = table.loc[table["split"].eq("test") & table["horizon"].eq(3)].set_index("target_time")
    days = baseline.select_test_days(test)
    fig, axes = plt.subplots(len(days), 1, figsize=(11, 9), sharey=True, layout="constrained")
    fig.suptitle("15-minute-ahead forecasts on three test days")
    for position, (ax, (label, date, energy)) in enumerate(zip(axes, days)):
        end = date + pd.Timedelta(days=1)
        day = test.loc[(test.index > date) & (test.index <= end)]
        ax.plot(day.index, day["actual"], color="#202631", lw=1.7, label="Actual")
        ax.plot(day.index, day["persistence"], color="#0072b2", lw=1.1, linestyle="--",
                label="Persistence")
        ax.plot(day.index, day["smart_persistence"], color="#e69f00", lw=1.1,
                label="Smart persistence")
        ax.plot(day.index, day["lightgbm"], color="#009e73", lw=1.3, label="LightGBM")
        ax.set_title(f"{date:%Y-%m-%d}  |  {label}  |  {energy:.2f} kWh")
        ax.set_ylabel("PV power (W)")
        ax.set_xlim(date, end)
        ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 4), tz=config.TIMEZONE))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=config.TIMEZONE))
        ax.grid(alpha=0.25)
        if position == 0:
            ax.legend(loc="upper right", ncols=4)
    fig.supxlabel(f"Local target time ({config.TIMEZONE})")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def print_report(scores: pd.DataFrame, skill: pd.DataFrame, table: pd.DataFrame) -> None:
    """终端摘要：两种持续性的 MAE 对比、技能分数对比、低太阳保护触发次数。"""
    shared = table[SHARED_COLUMNS].notna().all(axis=1)
    fallback = table.loc[shared & table["is_day"] & table["split"].eq("test")]
    print("低太阳保护触发次数（测试集、白天、同样本）：")
    print(fallback.groupby("horizon")["low_sun_fallback"].agg(["sum", "count"]).to_string())

    test = scores.loc[scores["split"].eq("test") & scores["subset"].isin(REPORT_SUBSETS)
                      & scores["model"].isin(["persistence", "smart_persistence"])]
    print("\n测试集 MAE（W）：普通持续性 vs 晴空持续性")
    print(test.pivot_table(index=["subset", "horizon"], columns="model", values="mae_w")
          .round(1).to_string())

    view = skill.loc[skill["split"].eq("test") & skill["model"].isin(["ridge", "lightgbm", "gru"])]
    print("\n测试集技能分数：skill_naive（相对普通持续性） / skill_smart（相对晴空持续性）")
    print(view.pivot_table(index=["subset", "horizon"], columns="model",
                           values=["skill_naive", "skill_smart"]).round(3).to_string())


def main() -> None:
    plt.switch_backend("Agg")
    table = add_smart_persistence(pd.read_parquet(PREDICTIONS_PATH))
    scores = score_all(table)
    check_matches_comparison(scores.loc[~scores["model"].isin(["smart_persistence"] + GRU_COLUMNS[1:])])
    skill = build_skill_table(scores)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics = scores.loc[scores["model"].eq("smart_persistence")]
    metrics.to_csv(OUT_DIR / "metrics.csv", index=False, float_format="%.6f")
    skill.to_csv(OUT_DIR / "skill_two_baselines.csv", index=False, float_format="%.6f")
    plot_clearsky_check(table, OUT_DIR / "clearsky_check.png")
    plot_skill_two_baselines(skill, OUT_DIR / "skill_two_baselines.png")
    plot_test_days(table, OUT_DIR / "test_days_h3.png")
    print_report(scores, skill, table)
    print(f"\n已保存到 {OUT_DIR}")


if __name__ == "__main__":
    main()
