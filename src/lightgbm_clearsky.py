"""固定 LightGBM 超参数，比较加入晴空特征前后的预测误差。

运行：.venv/bin/python src/lightgbm_clearsky.py
输出：results/clearsky_features/ 下的指标、逐日误差和图表。
"""

from lightgbm import LGBMRegressor, early_stopping

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

if __package__:
    from . import baseline, config, dataset, evaluate, lightgbm_model, linear_model
    from .clearsky_features import CLEARSKY_FEATURE_COLUMNS, add_clearsky_features
    from .features import FEATURE_COLUMNS, make_features
else:
    import baseline
    import config
    import dataset
    import evaluate
    import lightgbm_model
    import linear_model
    from clearsky_features import CLEARSKY_FEATURE_COLUMNS, add_clearsky_features
    from features import FEATURE_COLUMNS, make_features


OUT_DIR = config.RESULTS_DIR / "clearsky_features"
PARAMS = lightgbm_model.LightGBMConfig("all", "l1", 31, 50)
VARIANTS = {
    "lgbm_base": FEATURE_COLUMNS,
    "lgbm_clearsky": FEATURE_COLUMNS + CLEARSKY_FEATURE_COLUMNS,
}
MODEL_COLUMNS = ["persistence", "smart_persistence", *VARIANTS]
SUBSET_TITLES = {
    "day": "All daytime", "day_curtailed": "Curtailed (SOC ≥ 95%)", "day_free": "Free (SOC < 95%)",
}
MODEL_STYLES = {
    "lgbm_base": ("LightGBM base", "#d55e00", "--"),
    "lgbm_clearsky": ("LightGBM + clear sky", "#00846a", "-"),
}


def fit_variants(features: pd.DataFrame, horizon: int) -> dict[str, LGBMRegressor]:
    """在同一批样本上早停，再分别按各自轮数重训。"""
    training = linear_model.select_training_rows(features, PARAMS.train_scope, horizon)
    validation = lightgbm_model.validation_day_rows(features).dropna(
        subset=FEATURE_COLUMNS + ["actual"],
    )
    if validation.empty:
        raise ValueError(f"h={horizon} 的验证集没有原有特征和实测值齐全的白天样本。")

    # 原有 21 列决定两边共用哪些行。低太阳留下的 CSI NaN 交给 LightGBM 处理。
    models = {}
    for name, columns in VARIANTS.items():
        stopped = lightgbm_model.make_model(PARAMS, lightgbm_model.MAX_ESTIMATORS)
        stopped.fit(
            training[columns], training["actual"],
            eval_X=validation[columns], eval_y=validation["actual"],
            callbacks=[early_stopping(lightgbm_model.PATIENCE, first_metric_only=True, verbose=False)],
        )
        iteration = stopped.best_iteration_
        final = lightgbm_model.make_model(PARAMS, iteration)
        final.fit(training[columns], training["actual"])
        models[name] = final
        print(f"  h={horizon:2d} {name} 最佳轮数 {iteration}，验证白天 {len(validation):,} 条")
    return models


def predict(
    models: dict[str, LGBMRegressor], features: pd.DataFrame, horizon: int,
) -> pd.DataFrame:
    """两个变体沿用旧模型的缺测、夜间和非负裁剪规则。"""
    predictions = features[linear_model.EVALUATION_COLUMNS].copy()
    predictions["horizon"] = horizon
    predictions["persistence"] = features["lag_0"]
    predictions["smart_persistence"] = features["smart_persistence"]
    complete_day = features["is_day"] & features[FEATURE_COLUMNS].notna().all(axis=1)
    for name, columns in VARIANTS.items():
        prediction = features["lag_0"].where(~features["is_day"])
        if complete_day.any():
            prediction.loc[complete_day] = models[name].predict(features.loc[complete_day, columns])
        predictions[name] = prediction.clip(lower=0)
    return predictions


def score_common_samples(predictions: pd.DataFrame, shared: pd.Series) -> pd.DataFrame:
    """在共用样本上算 MAE、RMSE 和相对两个基线的 MAE 技能分数。"""
    common = predictions[linear_model.EVALUATION_COLUMNS + ["horizon"]].copy()
    scores_by_model = []
    for model in MODEL_COLUMNS:
        # 保留缺测行，让 evaluate 统计每组有多少样本无法评分。
        common["prediction"] = predictions[model].where(shared)
        scores = evaluate.evaluate(common)
        scores = scores.loc[scores["subset"].isin(["all", *SUBSET_TITLES])].copy()
        scores.insert(0, "model", model)
        scores_by_model.append(scores)

    keys = lightgbm_model.SCORE_GROUPS
    comparison = pd.concat(scores_by_model, ignore_index=True).set_index(keys)
    for model, skill in [("persistence", "skill_naive"), ("smart_persistence", "skill_smart")]:
        reference = comparison.loc[comparison["model"].eq(model), "mae_w"]
        denominator = reference.where(reference.ne(0)).reindex(comparison.index)
        comparison[skill] = 1 - comparison["mae_w"] / denominator
    return comparison.reset_index()


def compare_daily(predictions: pd.DataFrame, shared: pd.Series) -> pd.DataFrame:
    """按本地日期比较同一批有效白天样本，差值为晴空减原版。"""
    day = predictions.loc[shared & predictions["is_day"] & predictions["actual"].notna()].copy()
    day["date"] = (day.index - dataset.INTERVAL).normalize().strftime("%Y-%m-%d")
    day["base_mae_w"] = (day["lgbm_base"] - day["actual"]).abs()
    day["clearsky_mae_w"] = (day["lgbm_clearsky"] - day["actual"]).abs()
    daily = day.groupby(["split", "horizon", "date"], as_index=False, sort=False).agg(
        n_samples=("actual", "size"),
        base_mae_w=("base_mae_w", "mean"),
        clearsky_mae_w=("clearsky_mae_w", "mean"),
    )
    daily["delta_mae_w"] = daily["clearsky_mae_w"] - daily["base_mae_w"]
    return daily


def plot_feature_importance(model: LGBMRegressor) -> None:
    """画出全部特征的 gain，终端另列前十名。"""
    gains = pd.Series(model.booster_.feature_importance(importance_type="gain"),
                      index=model.feature_name_).sort_values(ascending=False, kind="stable")
    base_color, clearsky_color = "#53667c", "#00846a"
    colors = [clearsky_color if name in CLEARSKY_FEATURE_COLUMNS else base_color for name in gains.index]
    fig, ax = plt.subplots(figsize=(8, 10), layout="constrained")
    ax.barh(gains.index, gains, color=colors)
    ax.invert_yaxis()
    ax.set(title="LightGBM feature importance (15-minute horizon)",
           xlabel="Total split gain", ylabel="Feature")
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(handles=[Patch(color=base_color, label="Base features"),
                       Patch(color=clearsky_color, label="Added clear-sky features")], loc="lower right")
    fig.savefig(OUT_DIR / "feature_importance_h3.png", dpi=150)
    plt.close(fig)
    print("h=3 特征 gain 前十名：")
    print(gains.head(10).to_string(float_format="{:.3f}".format))


def plot_skill_by_subset(test_scores: pd.DataFrame) -> None:
    """画出各白天子集相对普通持续性的 MAE 技能分数。"""
    minutes = dataset.INTERVAL // pd.Timedelta(minutes=1)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True, layout="constrained")
    fig.suptitle("Test set MAE skill on matched samples")
    for ax, (subset, title) in zip(axes, SUBSET_TITLES.items()):
        rows = test_scores.loc[test_scores["subset"].eq(subset)]
        ax.axhline(0, color="#626874", lw=1, linestyle=":")
        for model, (label, color, linestyle) in MODEL_STYLES.items():
            part = rows.loc[rows["model"].eq(model)].sort_values("horizon")
            ax.plot(part["horizon"] * minutes, part["skill_naive"], label=label,
                    color=color, linestyle=linestyle, marker="o")
        ax.set(title=title, xlabel="Forecast horizon (min)",
               xticks=[h * minutes for h in baseline.HORIZONS])
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("MAE skill vs. persistence")
    axes[0].legend()
    fig.savefig(OUT_DIR / "skill_by_subset.png", dpi=150)
    plt.close(fig)


def plot_test_days(test: pd.DataFrame) -> None:
    """用完整实测值选出和既有实验相同的三个测试日。"""
    days = baseline.select_test_days(test)
    fig, axes = plt.subplots(len(days), 1, figsize=(11, 9), sharey=True, layout="constrained")
    fig.suptitle("15-minute-ahead PV forecasts on three test days")
    for ax, (label, date, energy) in zip(axes, days):
        end = date + pd.Timedelta(days=1)
        day = test.loc[(test.index > date) & (test.index <= end)]
        ax.plot(day.index, day["actual"], color="#202631", lw=1.7, label="Actual")
        ax.plot(day.index, day["persistence"], color="#0072b2", lw=1.1,
                linestyle=":", label="Persistence")
        for model, (model_label, color, linestyle) in MODEL_STYLES.items():
            ax.plot(day.index, day[model], label=model_label, color=color, linestyle=linestyle, lw=1.2)
        ax.set(title=f"{date:%Y-%m-%d}  |  {label}  |  {energy:.2f} kWh",
               ylabel="PV power (W)", xlim=(date, end))
        ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 4), tz=config.TIMEZONE))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=config.TIMEZONE))
        ax.grid(alpha=0.25)
    axes[0].legend(loc="upper left", ncols=2)
    fig.supxlabel(f"Local target time ({config.TIMEZONE})")
    fig.savefig(OUT_DIR / "test_days_h3.png", dpi=150)
    plt.close(fig)
    print("h=3 测试代表日：" + "，".join(f"{date:%Y-%m-%d}" for _, date, _ in days))


def main() -> None:
    """两种模型都固定后先看验证判定，再统一评估测试集。"""
    plt.switch_backend("Agg")
    data = pd.read_parquet(dataset.DATASET_PATH)
    features_by_horizon = {}
    models_by_horizon = {}
    for horizon in baseline.HORIZONS:
        features = add_clearsky_features(make_features(data, horizon), data, horizon)
        features_by_horizon[horizon] = features
        models_by_horizon[horizon] = fit_variants(features, horizon)

    comparisons = []
    daily_tables = []
    for split in ("validation", "test"):
        predictions = pd.concat([
            predict(models_by_horizon[horizon], features.loc[features["split"].eq(split)], horizon)
            for horizon, features in features_by_horizon.items()
        ])
        shared = predictions[MODEL_COLUMNS].notna().all(axis=1)
        scores = score_common_samples(predictions, shared)
        comparisons.append(scores)
        daily_tables.append(compare_daily(predictions, shared))
        if split == "validation":
            # 事先约定只用验证集 h=3 白天 MAE 判定，严格降低才算改善。
            day_h3 = scores.loc[scores["horizon"].eq(baseline.MAIN_HORIZON) & scores["subset"].eq("day")]
            mae = day_h3.set_index("model")["mae_w"]
            verdict = "有改善" if mae["lgbm_clearsky"] < mae["lgbm_base"] else "无改善"
            print(f"验证集 h=3 白天判定：{verdict}（{mae['lgbm_base']:.3f} → {mae['lgbm_clearsky']:.3f} W）")

    comparison = pd.concat(comparisons, ignore_index=True)
    daily = pd.concat(daily_tables, ignore_index=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(OUT_DIR / "comparison.csv", index=False, float_format="%.6f")
    daily.to_csv(OUT_DIR / "daily_paired.csv", index=False, float_format="%.6f")
    summary = daily.assign(improved=daily["delta_mae_w"].lt(0)).groupby(["split", "horizon"], sort=False).agg(
        days=("date", "size"), better_days=("improved", "sum"), median_delta_w=("delta_mae_w", "median"),
    )
    print("每日白天配对比较：")
    print(summary.to_string(float_format="{:.3f}".format))

    main_horizon = baseline.MAIN_HORIZON
    plot_feature_importance(models_by_horizon[main_horizon]["lgbm_clearsky"])
    plot_skill_by_subset(comparisons[-1])
    plot_test_days(predictions.loc[predictions["horizon"].eq(main_horizon)])
    print(f"已保存指标和图表到 {OUT_DIR}")


if __name__ == "__main__":
    main()
