"""在 2 号逆变器上复现持续性和 LightGBM 的分组评估。

运行：.venv/bin/python src/inverter2_check.py
仅写入 2 号逆变器的中间数据和 results/inverter2/。
"""

from pathlib import Path

if __package__:
    from . import lightgbm_model, baseline, config, dataset, evaluate, linear_model, resample_system
    from .bootstrap import bootstrap_mae
    from .features import make_features
else:
    import lightgbm_model
    import baseline
    import config
    import dataset
    import evaluate
    import linear_model
    import resample_system
    from bootstrap import bootstrap_mae
    from features import make_features

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd
from pvlib.solarposition import get_solarposition

OUT_DIR = config.RESULTS_DIR / "inverter2"
HELD_OUT = ("validation", "test")
DAY_SUBSETS = ("day", "day_curtailed", "day_free")
MODELS = ("persistence", "lightgbm")
SKILL = "skill_vs_persistence"
MODEL_CONFIG = lightgbm_model.LightGBMConfig("all", "l1", 31, 50)


def build_inv2_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """从只读数据库查询 2 号读数，保存分钟和五分钟数据。"""
    start = dataset.INV2_SPLIT_RANGES["train"][0]
    end = dataset.INV2_SPLIT_RANGES["test"][1]
    raw = resample_system.load_system(inverter=2, start_date=start, end_exclusive=end)
    minutes = resample_system.resample_minutes(raw)
    data = dataset.build_dataset(minutes, inverter=2)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    minutes.to_parquet(config.PROCESSED_DIR / "inv2_system_1min.parquet", engine="pyarrow")
    data.to_parquet(config.PROCESSED_DIR / "inv2_5min.parquet", engine="pyarrow")
    print(f"2 号逆变器原始读数 {len(raw):,} 条，生成 {len(minutes):,} 分钟、{len(data):,} 个五分钟时刻。")
    return minutes, data


def monthly_curtailment(minutes: pd.DataFrame, inverter: int) -> pd.DataFrame:
    """仅统计共同的并网日期，按有效 SOC 白天分钟数计算限发占比。"""
    start = pd.Timestamp(dataset.INV2_SPLIT_RANGES["train"][0], tz=config.TIMEZONE)
    end = pd.Timestamp(dataset.INV2_SPLIT_RANGES["test"][1], tz=config.TIMEZONE)
    grid = pd.date_range(start, end, freq="1min", inclusive="left", name="time")
    soc = minutes["battsoc"].reindex(grid)
    elevation = get_solarposition(grid, config.SITE_LATITUDE, config.SITE_LONGITUDE)["elevation"]
    day_soc = soc.loc[elevation.gt(5)]
    flags = pd.DataFrame({"day_minutes": 1, "known_soc_minutes": day_soc.notna(),
                          "curtailed_minutes": day_soc.ge(95)}, index=day_soc.index)
    rows = flags.groupby(flags.index.strftime("%Y-%m")).sum()
    rows.loc["all"] = flags.sum()
    # 缺测分钟留在白天总数中，但既不算限发，也不算不限发。
    known = rows["known_soc_minutes"]
    rows["curtailment_share"] = rows["curtailed_minutes"] / known.where(known.gt(0))
    return rows.add_prefix(f"inv{inverter}_").rename_axis("month")


def print_split_counts(data: pd.DataFrame) -> None:
    """报告目标时刻的天数、理论白天格数和其中有光伏实测的格数。"""
    for split in dataset.INV2_SPLIT_RANGES:
        part = data.loc[data["split"].eq(split)]
        day = part.loc[part["is_day"]]
        print(f"{split}: {part.index.normalize().nunique()} 天，白天 {len(day):,} 格，"
              f"其中光伏有效 {day['pv1power'].count():,} 格。")


def predict_horizon(data: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """沿用第一阶段的特征、训练流程和夜间持续性规则，不搜索参数。"""
    features = make_features(data, horizon)
    model, rounds = lightgbm_model.fit_final_model(features, MODEL_CONFIG, horizon)
    print(f"  h={horizon} 验证集白天早停选了 {rounds} 轮。", flush=True)
    held_out = features.loc[features["split"].isin(HELD_OUT)]
    return linear_model.make_predictions(model, held_out, horizon).rename(
        columns={"prediction": "lightgbm"}
    )


def score_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    """持续性和 LightGBM 在完全相同的实测样本上计算 MAE 和 RMSE。"""
    shared = predictions[list(MODELS)].notna().all(axis=1)
    common = predictions[linear_model.EVALUATION_COLUMNS + ["horizon"]].copy()
    metrics = []
    for model in MODELS:
        common["prediction"] = predictions[model].where(shared)
        scores = evaluate.evaluate(common)
        scores.insert(0, "model", model)
        metrics.append(scores.loc[scores["subset"].isin(("all", *DAY_SUBSETS))])
    return pd.concat(metrics, ignore_index=True)


def score_skill(predictions: pd.DataFrame) -> pd.DataFrame:
    """按当地日配对重抽两种模型在白天的共同样本。"""
    rows = []
    for (split, horizon), part in predictions.groupby(["split", "horizon"], sort=True):
        for subset in DAY_SUBSETS:
            boot = bootstrap_mae(part.reset_index(), MODELS, subset, n_boot=2000, seed=0)
            skill = boot.skill("lightgbm", "persistence")
            rows.append({
                "split": split, "horizon": horizon, "subset": subset, "model": "lightgbm",
                "n_days": boot.n_days, "n_samples": boot.n_samples,
                SKILL: skill.estimate, f"{SKILL}_ci_low": skill.ci_low,
                f"{SKILL}_ci_high": skill.ci_high,
            })
    return pd.DataFrame(rows)


def compare_test_skill(inv2_skill: pd.DataFrame) -> pd.DataFrame:
    """读入 1 号已保存的表，并标明各自的测试日期和评分样本限发占比。"""
    inv1_skill = pd.read_csv(config.RESULTS_DIR / "bootstrap" / "skill_ci.csv")
    rows = []
    for inverter, table, dates in (
        (1, inv1_skill, dataset.SPLIT_RANGES), (2, inv2_skill, dataset.INV2_SPLIT_RANGES),
    ):
        start, end = dates["test"]
        for horizon in (3, 12):
            part = table.loc[
                table["split"].eq("test") & table["model"].eq("lightgbm")
                & table["horizon"].eq(horizon)
            ].set_index("subset").loc[list(DAY_SUBSETS)]
            # 只用分类已知的共同评分样本做分母，口径不同于每月的分钟统计。
            known = part.loc[["day_curtailed", "day_free"], "n_samples"].sum()
            part["test_scored_day_curtailment_share"] = part.at["day_curtailed", "n_samples"] / known
            part["inverter"] = inverter
            part["test_start"] = start
            part["test_end_exclusive"] = end
            rows.append(part.reset_index())
    columns = ["inverter", "test_start", "test_end_exclusive", "horizon", "subset",
               "n_days", "n_samples", SKILL, f"{SKILL}_ci_low", f"{SKILL}_ci_high",
               "test_scored_day_curtailment_share"]
    return pd.concat(rows, ignore_index=True)[columns]


def plot_skill(comparison: pd.DataFrame, path: Path) -> None:
    """画两个系统的 15 分钟技能分数和按天重抽的 95% 置信区间。"""
    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    ax.axhline(0, color="#666666", lw=1, linestyle="--")
    for inverter, offset, color in ((1, -0.12, "#0072b2"), (2, 0.12, "#d55e00")):
        part = comparison.loc[comparison["horizon"].eq(baseline.MAIN_HORIZON)
                              & comparison["inverter"].eq(inverter)]
        skill = part[SKILL]
        errors = [skill - part[f"{SKILL}_ci_low"], part[f"{SKILL}_ci_high"] - skill]
        start, end = part[["test_start", "test_end_exclusive"]].iloc[0]
        ax.errorbar([i + offset for i in range(len(DAY_SUBSETS))], skill, yerr=errors,
                    fmt="o", color=color, capsize=4,
                    label=f"Inverter {inverter} ({start[5:]} to {end[5:]}, end excluded)")
    ax.set_xticks(range(len(DAY_SUBSETS)), ["Daytime", "Curtailed", "Free"])
    ax.set_title("15-minute PV forecast skill in each inverter's 2026 test period")
    ax.set_ylabel("MAE improvement over persistence (%)")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="best")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_test_predictions(predictions: pd.DataFrame, path: Path) -> None:
    """在日发电量居中的一个完整测试日，对照实测和两种预测。"""
    test = predictions.loc[predictions["split"].eq("test")
                           & predictions["horizon"].eq(baseline.MAIN_HORIZON)]
    _, date, _ = baseline.select_test_days(test)[1]
    day = test.loc[(test.index > date) & (test.index <= date + pd.Timedelta(days=1))]
    fig, ax = plt.subplots(figsize=(8.5, 4.2), layout="constrained")
    hours = (day.index - date) / pd.Timedelta(hours=1)
    ax.plot(hours, day["actual"], color="#202631", lw=1.6, label="Actual")
    ax.plot(hours, day["persistence"], "--", color="#0072b2", lw=1.2, label="Persistence")
    ax.plot(hours, day["lightgbm"], color="#d55e00", lw=1.2, label="LightGBM")
    ax.set(title=f"Inverter 2: 15-minute forecasts on {date:%Y-%m-%d}",
           xlabel=f"Local target time (hour, {config.TIMEZONE})", ylabel="PV power (W)")
    ax.set_xticks(range(0, 25, 4))
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    plt.switch_backend("Agg")
    minutes, data = build_inv2_data()
    print_split_counts(data)
    inv1_minutes = pd.read_parquet(dataset.MINUTE_PATH)
    monthly = monthly_curtailment(inv1_minutes, 1).join(monthly_curtailment(minutes, 2))
    predictions = pd.concat([predict_horizon(data, horizon) for horizon in baseline.HORIZONS])
    metrics = score_metrics(predictions)
    skill = score_skill(predictions)
    comparison = compare_test_skill(skill)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    monthly.to_csv(OUT_DIR / "curtailment_by_month.csv", float_format="%.9f")
    metrics.to_csv(OUT_DIR / "metrics.csv", index=False, float_format="%.9f")
    skill.to_csv(OUT_DIR / "skill_ci.csv", index=False, float_format="%.9f")
    comparison.to_csv(OUT_DIR / "comparison_with_inv1.csv", index=False, float_format="%.9f")
    plot_skill(comparison, OUT_DIR / "skill_by_subset_inv1_vs_inv2.png")
    plot_test_predictions(predictions, OUT_DIR / "test_predictions_h3.png")
    print(f"结果已保存到 {OUT_DIR.relative_to(config.ROOT)}/")


if __name__ == "__main__":
    main()
