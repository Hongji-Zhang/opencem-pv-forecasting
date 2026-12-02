"""汇总第 2–5 步的测试集结果，生成项目总结用的表和图。

只读取已经生成好的 CSV，不重新训练任何模型：
- results/rnn/comparison.csv：持续性、Ridge、LightGBM、GRU（种子 0）在相同样本上的指标
- results/rnn/seed_variation.csv：GRU 在每个提前量上 5 个种子的指标（与上面是同一批样本）

GRU 一律报告 5 个种子的均值 ± 样本标准差，避免只挑一次训练的结果。

运行：.venv/bin/python src/summarize_results.py
输出：results/summary/final_table.csv、skill_by_regime.png
"""

import matplotlib.pyplot as plt
import pandas as pd

import config

RNN_DIR = config.RESULTS_DIR / "rnn"
OUT_DIR = config.RESULTS_DIR / "summary"
SUBSETS = {
    "day": "All daytime",
    "day_curtailed": "Curtailed (SOC >= 95%)",
    "day_free": "Not curtailed (SOC < 95%)",
}
MODEL_COLORS = {"Ridge": "#d55e00", "LightGBM": "#009e73", "GRU (5 seeds)": "#6a3d9a"}


def load_test_scores() -> pd.DataFrame:
    """取测试集白天三个子集上，持续性 / Ridge / LightGBM 的指标。"""
    comparison = pd.read_csv(RNN_DIR / "comparison.csv")
    keep = comparison["split"].eq("test") & comparison["subset"].isin(SUBSETS)
    # GRU 改用 5 个种子的汇总，这里先不取种子 0 的那一行
    keep &= comparison["model"].isin(["persistence", "ridge", "lightgbm"])
    return comparison.loc[keep, ["model", "horizon", "subset", "mae_w", "rmse_w", "n_samples", "mae_skill"]]


def load_gru_seed_summary() -> pd.DataFrame:
    """把 GRU 5 个种子的 MAE / RMSE / 技能分数汇总成均值和标准差。"""
    seeds = pd.read_csv(RNN_DIR / "seed_variation.csv")
    seeds = seeds.loc[seeds["subset"].isin(SUBSETS)]
    summary = seeds.groupby(["horizon", "subset"]).agg(
        mae_w=("mae_w", "mean"),
        mae_std_w=("mae_w", "std"),
        rmse_w=("rmse_w", "mean"),
        n_samples=("n_samples", "first"),
        mae_skill=("mae_skill", "mean"),
        mae_skill_std=("mae_skill", "std"),
        n_seeds=("seed", "nunique"),
    )
    summary = summary.reset_index()
    summary["model"] = "gru"
    return summary


def build_final_table(scores: pd.DataFrame, gru: pd.DataFrame) -> pd.DataFrame:
    """合成一张长表：每行是 模型 × 提前量 × 子集。"""
    table = pd.concat([scores, gru], ignore_index=True)
    table["horizon_min"] = table["horizon"] * 5
    columns = [
        "subset", "horizon", "horizon_min", "model", "n_samples",
        "mae_w", "mae_std_w", "rmse_w", "mae_skill", "mae_skill_std", "n_seeds",
    ]
    order = {"persistence": 0, "ridge": 1, "lightgbm": 2, "gru": 3}
    table = table.assign(_order=table["model"].map(order))
    return table.sort_values(["subset", "horizon", "_order"])[columns]


def print_day_table(table: pd.DataFrame) -> None:
    """在终端打印白天子集的 MAE（W）/ 技能分数，方便抄进 README。"""
    day = table.loc[table["subset"].eq("day")]
    for horizon, group in day.groupby("horizon"):
        cells = []
        for _, row in group.iterrows():
            mae = f"{row['mae_w']:.1f}"
            if row["model"] == "gru":
                mae += f" ± {row['mae_std_w']:.1f}"
            cells.append(f"{row['model']}: {mae} W (skill {row['mae_skill']:+.3f})")
        print(f"h={horizon} ({horizon * 5} min): " + " | ".join(cells))


def plot_skill_by_regime(table: pd.DataFrame) -> None:
    """三个子图：白天整体 / 限发 / 不限发，各模型技能分数随提前量的变化。"""
    names = {"ridge": "Ridge", "lightgbm": "LightGBM", "gru": "GRU (5 seeds)"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, (subset, title) in zip(axes, SUBSETS.items()):
        part = table.loc[table["subset"].eq(subset)]
        for model, label in names.items():
            rows = part.loc[part["model"].eq(model)].sort_values("horizon")
            # 只有 GRU 有种子标准差；其他模型没有训练随机性，误差棒为空
            yerr = rows["mae_skill_std"] if model == "gru" else None
            ax.errorbar(
                rows["horizon_min"], rows["mae_skill"], yerr=yerr, marker="o",
                capsize=3, color=MODEL_COLORS[label], label=label,
            )
        ax.axhline(0, color="black", linewidth=1, linestyle="--")
        ax.set_title(title)
        ax.set_xlabel("Forecast horizon (minutes)")
        ax.set_xticks([5, 15, 30, 60])
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("MAE skill vs persistence (1 - MAE / MAE_persistence)")
    axes[0].legend(loc="upper left")
    fig.suptitle("Test set (2026-06-21 to 07-13), daytime: skill score by curtailment state")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "skill_by_regime.png", dpi=150)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table = build_final_table(load_test_scores(), load_gru_seed_summary())
    table.to_csv(OUT_DIR / "final_table.csv", index=False, float_format="%.4f")
    plot_skill_by_regime(table)
    print_day_table(table)
    print(f"已保存到 {OUT_DIR}")


if __name__ == "__main__":
    main()
