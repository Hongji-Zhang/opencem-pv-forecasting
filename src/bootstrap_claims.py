"""为验证集和测试集的白天预测生成按天配对的 95% 置信区间。

运行：.venv/bin/python src/bootstrap_claims.py
读取已保存的主模型预测，只重新生成晴空特征 A/B 的预测。
输出：results/bootstrap/ 下的四张 CSV 和两张 PNG。
"""

# 先加载 LightGBM，沿用本项目的运行环境约定。本脚本不导入 torch。
import lightgbm

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd

if __package__:
    from . import baseline, clearsky_regime_check, config, dataset, smart_persistence
    from .bootstrap import bootstrap_mae
    from .clearsky_features import add_clearsky_features
    from .features import make_features
else:
    import baseline
    import clearsky_regime_check
    import config
    import dataset
    import smart_persistence
    from bootstrap import bootstrap_mae
    from clearsky_features import add_clearsky_features
    from features import make_features


OUT_DIR = config.RESULTS_DIR / "bootstrap"
SPLITS = ("validation", "test")
SUBSETS = ("day", "day_curtailed", "day_free")
SKILL_MODELS = ("ridge", "lightgbm", "gru", "smart_persistence")
MODEL_COLUMNS = ("persistence", "ridge", "lightgbm", "smart_persistence", *smart_persistence.GRU_COLUMNS)
MODEL_PAIRS = (("lightgbm", "gru"), ("lightgbm", "ridge"), ("smart_persistence", "persistence"))
ALL_PAIR = ("all_clearsky", "all_base")
OFFGRID_PAIR = ("offgrid_clearsky", "offgrid_base")
SCORE_KEYS = ["split", "horizon", "subset", "model"]
REFERENCE_TOLERANCE = 1e-6


def check_reference(scores, path, metrics=("mae_w", "n_samples")) -> None:
    """按相同的模型和样本分组对账，不让缺少参考行时误算成通过。"""
    current = scores.set_index(SCORE_KEYS)
    reference = pd.read_csv(path).set_index(SCORE_KEYS)
    if not (current.index.is_unique and reference.index.is_unique):
        raise ValueError(f"{path} 对账数据中有重复的分组键。")
    missing = current.index.difference(reference.index)
    if len(missing):
        raise ValueError(f"{path} 缺少对账行：{missing[0]}")

    reference = reference.loc[current.index]
    for metric in metrics:
        gap = (current[metric] - reference[metric]).abs()
        tolerance = 0 if metric in ("n_samples", "n_dropped") else REFERENCE_TOLERANCE
        mismatch = ~gap.le(tolerance)
        if mismatch.any():
            key = gap.index[mismatch][0]
            raise ValueError(
                f"与 {path} 不一致：{key} 的 {metric} 当前 {current.at[key, metric]}，"
                f"参考 {reference.at[key, metric]}，允许差值 {tolerance:g}。"
            )
    print(f"自检通过：{len(current)} 行与 {path.relative_to(config.ROOT)} 一致。", flush=True)


def group_info(split, horizon, subset, result) -> dict:
    """记录分组和实际参与重抽的天数、样本数。"""
    return {"split": split, "horizon": horizon, "subset": subset,
            "n_days": result.n_days, "n_samples": result.n_samples}


def interval_columns(name, interval, unit="") -> dict:
    """把点估计和上下限放进带统计量名称的三列。"""
    return {f"{name}{unit}": interval.estimate,
            f"{name}_ci_low{unit}": interval.ci_low,
            f"{name}_ci_high{unit}": interval.ci_high}


def difference_row(info, comparison, interval) -> dict:
    """两个差值表使用相同的列，数值单位都是 W。"""
    return {**info, "comparison": comparison, "estimate": interval.estimate,
            "ci_low": interval.ci_low, "ci_high": interval.ci_high, "p_less_zero": interval.p_less_zero}


def point_rows(info, result, models) -> list[dict]:
    """从实际计算 CI 的那批共同样本取 MAE 点估计，用于对账。"""
    return [{**info, "model": model, "mae_w": result.point[model]} for model in models]


def build_model_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """读已保存的预测，B1 和 B2 都沿用 README 的主模型共同样本。"""
    predictions = smart_persistence.add_smart_persistence(pd.read_parquet(smart_persistence.PREDICTIONS_PATH))
    skill_rows, pairwise_rows, checks = [], [], []
    for split in SPLITS:
        for horizon in baseline.HORIZONS:
            part = predictions.loc[predictions["split"].eq(split) & predictions["horizon"].eq(horizon)]
            for subset in SUBSETS:
                result = bootstrap_mae(part, MODEL_COLUMNS, subset, groups={"gru": smart_persistence.GRU_COLUMNS})
                info = group_info(split, horizon, subset, result)
                checks.extend(point_rows(info, result, ("persistence", *SKILL_MODELS)))
                persistence_mae = interval_columns("persistence_mae", result.mae("persistence"), "_w")
                for model in SKILL_MODELS:
                    row = {**info, "model": model, **interval_columns("mae", result.mae(model), "_w"),
                           **persistence_mae, **interval_columns("skill_vs_persistence",
                                                               result.skill(model, "persistence"))}
                    if model in ("lightgbm", "gru"):
                        row.update(interval_columns("skill_vs_smart_persistence",
                                                    result.skill(model, "smart_persistence")))
                    skill_rows.append(row)
                if subset == "day":
                    for a, b in MODEL_PAIRS:
                        pairwise_rows.append(difference_row(info, f"{a} - {b}", result.difference(a, b)))

    points = pd.DataFrame(checks)
    main_models = points["model"].isin(["persistence", "ridge", "lightgbm"])
    check_reference(points.loc[main_models], smart_persistence.COMPARISON_PATH)
    check_reference(points.loc[~main_models], smart_persistence.OUT_DIR / "skill_two_baselines.csv")
    return pd.DataFrame(skill_rows), pd.DataFrame(pairwise_rows)


def regenerate_ablation_predictions() -> pd.DataFrame:
    """按 PR #21 的固定流程复现四个变体，不运行会覆盖旧结果的 main。"""
    data = pd.read_parquet(dataset.DATASET_PATH)
    tables = []
    for horizon in baseline.HORIZONS:
        print(f"重现晴空特征 A/B，h={horizon} …", flush=True)
        features = add_clearsky_features(make_features(data, horizon), data, horizon)
        models = clearsky_regime_check.fit_variants(features, horizon)
        held_out = features.loc[features["split"].isin(SPLITS)]
        tables.append(clearsky_regime_check.predict(models, held_out, horizon))
    return pd.concat(tables)


def build_ablation_table() -> pd.DataFrame:
    """四个 A/B 变体同时使用 PR #21 的共同样本和同一批重抽日期。"""
    predictions = regenerate_ablation_predictions()
    columns = clearsky_regime_check.MODEL_COLUMNS
    path = clearsky_regime_check.OUT_DIR / "comparison.csv"
    shared = predictions[columns].notna().all(axis=1)
    reproduced = clearsky_regime_check.score_common_samples(predictions, shared)
    check_reference(reproduced, path, metrics=("mae_w", "rmse_w", "n_samples", "n_dropped", "skill_naive"))

    predictions = predictions.rename_axis("target_time").reset_index()
    rows, checks = [], []
    for split in SPLITS:
        for horizon in baseline.HORIZONS:
            part = predictions.loc[predictions["split"].eq(split) & predictions["horizon"].eq(horizon)]
            for subset in ("day", "day_free"):
                result = bootstrap_mae(part, columns, subset)
                info = group_info(split, horizon, subset, result)
                checks.extend(point_rows(info, result, columns))
                for a, b in (ALL_PAIR, OFFGRID_PAIR):
                    rows.append(difference_row(info, f"{a} - {b}", result.difference(a, b)))
                did = result.difference_of_differences(*OFFGRID_PAIR, *ALL_PAIR)
                rows.append(difference_row(info, "difference_in_differences", did))

    # 核对每个组成 MAE，避免拿四舍五入过的四个值直接作差再放大舍入误差。
    check_reference(pd.DataFrame(checks), path)
    return pd.DataFrame(rows)


def build_key_claims(skill, pairwise, ablation) -> pd.DataFrame:
    """为 README 挑出关键的技能分数和 MAE 差值，保留原表的点估计和 CI。"""
    rows = []

    def add_claim(claim, split, horizon, subset, estimate, low, high):
        rows.append({"claim": claim, "split": split, "horizon": horizon, "subset": subset,
                     "estimate": estimate, "ci_low": low, "ci_high": high,
                     "excludes_zero": low > 0 or high < 0})

    skill = skill.set_index(SCORE_KEYS)

    def add_skill(model, horizon, subset="day", reference="persistence"):
        display = {"ridge": "Ridge", "lightgbm": "LightGBM", "gru": "GRU"}
        row = skill.loc[("test", horizon, subset, model)]
        column = f"skill_vs_{reference}"
        add_claim(f"{display[model]} skill vs {reference.replace('_', ' ')}", "test", horizon, subset,
                  row[column], row[f"{column}_ci_low"], row[f"{column}_ci_high"])

    for horizon in (3, 12):
        for model in ("lightgbm", "gru"):
            add_skill(model, horizon)
    add_skill("ridge", 3)
    add_skill("lightgbm", 3, "day_curtailed")
    add_skill("lightgbm", 3, "day_free")
    add_skill("gru", 3, "day_free")
    for model in ("lightgbm", "gru"):
        add_skill(model, 3, reference="smart_persistence")
    add_skill("lightgbm", 3, "day_free", "smart_persistence")

    differences = pd.concat([pairwise, ablation]).set_index(["split", "horizon", "subset", "comparison"])

    def add_difference(claim, comparison, split, horizon, subset="day"):
        row = differences.loc[(split, horizon, subset, comparison)]
        add_claim(claim, split, horizon, subset, row["estimate"], row["ci_low"], row["ci_high"])

    for horizon in (3, 6, 12):
        add_difference("LightGBM minus GRU MAE (W)", "lightgbm - gru", "test", horizon)
    add_difference("LightGBM minus Ridge MAE (W)", "lightgbm - ridge", "test", 3)
    add_difference("Smart minus plain persistence MAE (W)", "smart_persistence - persistence", "test", 3)
    for split, horizon, subset in (("validation", 3, "day"), ("test", 12, "day_free")):
        add_difference("Clear-sky feature MAE change, all training (W)", "all_clearsky - all_base",
                       split, horizon, subset)
        add_difference("Clear-sky feature MAE change, off-grid training (W)", "offgrid_clearsky - offgrid_base",
                       split, horizon, subset)
    add_difference("Off-grid minus all-training clear-sky MAE change (W)", "difference_in_differences",
                   "validation", 3)
    return pd.DataFrame(rows)


def plot_skill_ci(skill_df: pd.DataFrame, path) -> None:
    """画测试集各白天子集的技能分数和 95% 置信区间。"""
    subsets = {
        "day": "All daylight",
        "day_curtailed": "Curtailed daylight",
        "day_free": "Uncurtailed daylight",
    }
    models = {
        "ridge": ("Ridge", "#6B617C", "s", -1.3),
        "lightgbm": ("LightGBM", "#0072B2", "o", 0),
        "gru": ("GRU", "#B84900", "^", 1.3),
    }
    rows = skill_df.loc[skill_df["split"].eq("test")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), sharey=True, layout="constrained")
    # 给整张图的标题和共用图例留出独立位置。
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.87))
    fig.suptitle("Test set · MAE skill vs. persistence with 95% day-bootstrap CIs", y=0.985)
    for ax, (subset, title) in zip(axes, subsets.items()):
        for model, (label, color, marker, offset) in models.items():
            part = rows.loc[rows["subset"].eq(subset) & rows["model"].eq(model)]
            x = part["horizon"] * 5 + offset
            low = part["skill_vs_persistence_ci_low"]
            high = part["skill_vs_persistence_ci_high"]

            # 分开画点和区间，允许百分位区间不包含原始点估计。
            ax.vlines(x, low, high, color=color, linewidth=1.4)
            ax.hlines(low, x - 0.35, x + 0.35, color=color, linewidth=1.4)
            ax.hlines(high, x - 0.35, x + 0.35, color=color, linewidth=1.4)
            ax.scatter(x, part["skill_vs_persistence"], color=color, marker=marker,
                       s=29, zorder=3, label=label)

        ax.axhline(0, color="#50545A", linewidth=1, linestyle="--", zorder=1)
        ax.set(title=title, xticks=[5, 15, 30, 60], xlim=(1, 64))
        ax.grid(axis="y", alpha=0.23)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("MAE skill vs. persistence")
    axes[0].yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    fig.supxlabel("Forecast horizon (min)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.935),
               ncols=3, frameon=False)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_pairwise_ci(pairwise_df: pd.DataFrame, ablation_df: pd.DataFrame, path) -> None:
    """在同一横轴尺度画验证集和测试集的白天 MAE 差值。"""
    comparisons = {
        "lightgbm - gru": "LightGBM − GRU",
        "lightgbm - ridge": "LightGBM − Ridge",
        "smart_persistence - persistence": "Clear-sky persistence − persistence",
        "all_clearsky - all_base": "All-history training · clear-sky − base",
        "offgrid_clearsky - offgrid_base": "Off-grid training · clear-sky − base",
        "difference_in_differences": "Off-grid Δ − all-history Δ",
    }
    rows = pd.concat([pairwise_df, ablation_df], ignore_index=True)
    rows = rows.loc[rows["subset"].eq("day")].set_index(["split", "horizon", "comparison"])

    fig, axes = plt.subplots(1, 2, figsize=(13, 10.1), sharex=True, sharey=True,
                             layout="constrained")
    fig.suptitle("Daylight MAE comparisons · point estimates and 95% day-bootstrap CIs")
    y_ticks = []
    y_labels = []
    for position, horizon in enumerate([1, 3, 6, 12]):
        header_y = position * (len(comparisons) + 1.6)
        y_ticks.append(header_y)
        y_labels.append(f"{horizon * 5} min ahead")

        # 两个数据集的同一比较放在同一行，共用横轴，便于对照。
        for row_offset, (comparison, label) in enumerate(comparisons.items(), start=1):
            y = header_y + row_offset
            y_ticks.append(y)
            y_labels.append(label)
            for ax, split, color in zip(axes, ["validation", "test"], ["#0072B2", "#B84900"]):
                row = rows.loc[(split, horizon, comparison)]
                ax.hlines(y, row["ci_low"], row["ci_high"], color=color, linewidth=1.5)
                ax.vlines([row["ci_low"], row["ci_high"]], y - 0.12, y + 0.12,
                          color=color, linewidth=1.4)
                ax.scatter(row["estimate"], y, color=color, s=25, zorder=3)

        for ax in axes:
            ax.axhline(header_y + 0.4, color="#E1E4E8", linewidth=0.8)

    for ax, label in zip(axes, ["Validation set", "Test set"]):
        ax.axvline(0, color="#50545A", linewidth=1, linestyle="--", zorder=1)
        ax.set(title=label, xlabel="MAE difference (W)")
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.margins(x=0.08)
    axes[0].set_yticks(y_ticks, y_labels, fontsize=9)
    axes[0].set_ylim(y_ticks[-1] + 0.75, -0.65)
    for tick_label in axes[0].get_yticklabels():
        if tick_label.get_text().endswith("min ahead"):
            tick_label.set_fontweight("bold")
    fig.supxlabel(
        "Negative values favor the first model. For Δ differences, negative means a smaller "
        "clear-sky MAE change with off-grid training.",
        fontsize=9,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    """先完成自检，再写入新目录，不覆盖任何历史结果。"""
    plt.switch_backend("Agg")
    skill, pairwise = build_model_tables()
    ablation = build_ablation_table()
    claims = build_key_claims(skill, pairwise, ablation)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, table in (("skill_ci", skill), ("pairwise_ci", pairwise),
                        ("ablation_ci", ablation), ("key_claims", claims)):
        table.to_csv(OUT_DIR / f"{name}.csv", index=False, float_format="%.9f")
    plot_skill_ci(skill, OUT_DIR / "skill_ci_test.png")
    plot_pairwise_ci(pairwise, ablation, OUT_DIR / "pairwise_ci.png")
    print(claims.to_string(index=False, float_format="{:.4f}".format))
    print(f"结果已保存到 {OUT_DIR.relative_to(config.ROOT)}/")


if __name__ == "__main__":
    main()
