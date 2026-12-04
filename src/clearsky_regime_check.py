"""比较晴空特征在全部训练数据和离网训练数据上的效果。

运行：.venv/bin/python src/clearsky_regime_check.py
输出：results/clearsky_regime/ 下的诊断、评分、逐日结果和提前量对比图。
"""

from lightgbm import LGBMRegressor, early_stopping

import matplotlib.pyplot as plt
import pandas as pd

if __package__:
    from . import baseline, config, dataset, evaluate, lightgbm_clearsky, lightgbm_model, linear_model
    from .clearsky_features import CLEARSKY_FEATURE_COLUMNS, add_clearsky_features
    from .features import FEATURE_COLUMNS, make_features
else:
    import baseline
    import config
    import dataset
    import evaluate
    import lightgbm_clearsky
    import lightgbm_model
    import linear_model
    from clearsky_features import CLEARSKY_FEATURE_COLUMNS, add_clearsky_features
    from features import FEATURE_COLUMNS, make_features


OUT_DIR = config.RESULTS_DIR / "clearsky_regime"
PR19_COMPARISON_PATH = lightgbm_clearsky.OUT_DIR / "comparison.csv"
VARIANTS = {
    "all_base": ("all", FEATURE_COLUMNS),
    "all_clearsky": ("all", FEATURE_COLUMNS + CLEARSKY_FEATURE_COLUMNS),
    "offgrid_base": ("offgrid", FEATURE_COLUMNS),
    "offgrid_clearsky": ("offgrid", FEATURE_COLUMNS + CLEARSKY_FEATURE_COLUMNS),
}
MODEL_COLUMNS = ["persistence", *VARIANTS]
SUBSETS = ("all", "day", "day_curtailed", "day_free")


def diagnose_baselines(features: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """按目标时刻的运行模式比较两个无需训练的基线。"""
    day = features.loc[features["is_day"] & features["split"].isin(["train", "validation"])]
    rows = []
    for (split, regime), group in day.groupby(["split", "regime"], sort=False):
        # 只要求实测和两种基线有值，避免把其他模型特征的缺测带入诊断。
        paired = group.dropna(subset=["actual", "lag_0", "smart_persistence"])
        persistence_mae = (paired["lag_0"] - paired["actual"]).abs().mean()
        smart_mae = (paired["smart_persistence"] - paired["actual"]).abs().mean()
        rows.append({
            "split": split,
            "regime": regime,
            "horizon": horizon,
            "n_samples": len(paired),
            "persistence_mae_w": persistence_mae,
            "smart_persistence_mae_w": smart_mae,
            "smart_to_persistence_mae_ratio": smart_mae / persistence_mae if persistence_mae > 0 else float("nan"),
            "curtailed_fraction": paired["curtailment"].eq("curtailed").fillna(False).mean(),
        })
    return pd.DataFrame(rows)


def fit_variants(features: pd.DataFrame, horizon: int) -> dict[str, LGBMRegressor]:
    """四个变体用同一批验证样本早停，最终只用各自的训练集。"""
    validation = lightgbm_model.validation_day_rows(features).dropna(subset=FEATURE_COLUMNS + ["actual"])
    if validation.empty:
        raise ValueError(f"h={horizon} 的验证集没有原有特征和实测值齐全的白天样本。")

    training_by_scope = {
        scope: linear_model.select_training_rows(features, scope, horizon)
        for scope in ("all", "offgrid")
    }
    models = {}
    for name, (scope, columns) in VARIANTS.items():
        params = lightgbm_model.LightGBMConfig(scope, "l1", 31, 50)
        training = training_by_scope[scope]
        # 晴空指数在太阳偏低时可能缺失，两种特征用相同的行，缺失值交给树处理。
        train_x, train_y = training[columns], training["actual"]
        stopped = lightgbm_model.make_model(params, lightgbm_model.MAX_ESTIMATORS)
        stopped.fit(
            train_x, train_y,
            eval_X=validation[columns], eval_y=validation["actual"],
            callbacks=[early_stopping(lightgbm_model.PATIENCE, first_metric_only=True, verbose=False)],
        )
        iteration = stopped.best_iteration_
        final = lightgbm_model.make_model(params, iteration)
        final.fit(train_x, train_y)
        models[name] = final
        print(f"  h={horizon:2d} {name} 最佳轮数 {iteration}，验证白天 {len(validation):,} 条")
    return models


def predict(
    models: dict[str, LGBMRegressor], features: pd.DataFrame, horizon: int,
) -> pd.DataFrame:
    """沿用 PR #19 的缺测、夜间持续性和非负裁剪规则。"""
    predictions = features[linear_model.EVALUATION_COLUMNS].copy()
    predictions["horizon"] = horizon
    predictions["persistence"] = features["lag_0"]
    complete_day = features["is_day"] & features[FEATURE_COLUMNS].notna().all(axis=1)
    for name, (_, columns) in VARIANTS.items():
        prediction = features["lag_0"].where(~features["is_day"])
        if complete_day.any():
            prediction.loc[complete_day] = models[name].predict(features.loc[complete_day, columns])
        predictions[name] = prediction.clip(lower=0)
    return predictions


def score_common_samples(predictions: pd.DataFrame, shared: pd.Series) -> pd.DataFrame:
    """同样本比较四个模型和普通持续性，并计算 MAE 技能分数。"""
    common = predictions[linear_model.EVALUATION_COLUMNS + ["horizon"]].copy()
    scores_by_model = []
    for model in MODEL_COLUMNS:
        # 保留缺测行，让 evaluate 统计各组剔除的样本数。
        common["prediction"] = predictions[model].where(shared)
        scores = evaluate.evaluate(common)
        scores = scores.loc[scores["subset"].isin(SUBSETS)].copy()
        scores["model"] = model
        scores_by_model.append(scores)

    comparison = pd.concat(scores_by_model, ignore_index=True).set_index(lightgbm_model.SCORE_GROUPS)
    reference = comparison.loc[comparison["model"].eq("persistence"), "mae_w"]
    denominator = reference.where(reference.ne(0)).reindex(comparison.index)
    comparison["skill_naive"] = 1 - comparison["mae_w"] / denominator
    return comparison.reset_index()


def day_mae_deltas(comparison: pd.DataFrame) -> pd.DataFrame:
    """按数据集和提前量计算两种训练范围的白天 MAE 差值。"""
    day = comparison.loc[comparison["subset"].eq("day")]
    mae = day.pivot(index=["split", "horizon"], columns="model", values="mae_w")
    return pd.DataFrame({
        "all": mae["all_clearsky"] - mae["all_base"],
        "offgrid": mae["offgrid_clearsky"] - mae["offgrid_base"],
    })


def report_validation_verdict(scores: pd.DataFrame) -> None:
    """按事先约定的验证集白天 h=3 规则判定。"""
    delta = day_mae_deltas(scores).loc[("validation", baseline.MAIN_HORIZON)]
    delta_all, delta_offgrid = delta["all"], delta["offgrid"]
    if delta_offgrid <= 0:
        verdict = "得到支持"
    elif delta_offgrid < delta_all:
        verdict = "部分支持"
    else:
        verdict = "不成立"
    print(f"验证集白天 h=3 推测{verdict}（Δ_all {delta_all:+.3f} W，Δ_offgrid {delta_offgrid:+.3f} W）")


def check_pr19(comparison: pd.DataFrame) -> None:
    """按旧表的六位小数精度核对全部训练变体的共有指标。"""
    names = {"all_base": "lgbm_base", "all_clearsky": "lgbm_clearsky"}
    keys = lightgbm_model.SCORE_GROUPS + ["model"]
    metrics = ["mae_w", "rmse_w", "n_samples", "n_dropped", "skill_naive"]
    current = comparison.loc[comparison["model"].isin(names), keys + metrics].copy()
    current["model"] = current["model"].replace(names)
    reference = pd.read_csv(PR19_COMPARISON_PATH)
    reference = reference.loc[reference["model"].isin(names.values()), keys + metrics]
    pd.testing.assert_frame_equal(
        current.set_index(keys).sort_index().round(6),
        reference.set_index(keys).sort_index(),
        check_exact=True,
    )
    print(f"PR #19 对账通过：{len(current)} 行共有指标完全一致（CSV 保留六位小数）。")


def plot_deltas(comparison: pd.DataFrame) -> None:
    """并排画出验证集和测试集的白天差值，使用相同纵轴。"""
    deltas = day_mae_deltas(comparison)
    minutes = dataset.INTERVAL // pd.Timedelta(minutes=1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, split in zip(axes, ("validation", "test")):
        rows = deltas.loc[split].sort_index()
        horizons = rows.index * minutes
        ax.axhline(0, color="#626874", lw=1, linestyle=":")
        ax.plot(horizons, rows["all"], marker="o", color="#0072b2", label="All training data")
        ax.plot(horizons, rows["offgrid"], marker="s", color="#d55e00", label="Off-grid training only")
        ax.set(title=split.title(), xlabel="Forecast horizon (min)", xticks=horizons)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Daytime MAE difference (W)")
    axes[0].legend()
    fig.suptitle("Clear-sky features minus base features")
    fig.savefig(OUT_DIR / "delta_by_horizon.png", dpi=150)
    plt.close(fig)


def main() -> None:
    """诊断训练和验证数据，训练后先判定验证集结果，再给测试集评分。"""
    plt.switch_backend("Agg")
    data = pd.read_parquet(dataset.DATASET_PATH)
    features_by_horizon = {}
    models_by_horizon = {}
    diagnoses = []
    for horizon in baseline.HORIZONS:
        features = add_clearsky_features(make_features(data, horizon), data, horizon)
        diagnoses.append(diagnose_baselines(features, horizon))
        features_by_horizon[horizon] = features
        models_by_horizon[horizon] = fit_variants(features, horizon)

    comparisons, daily_tables = [], []
    for split in ("validation", "test"):
        predictions = pd.concat([
            predict(models_by_horizon[horizon], features.loc[features["split"].eq(split)], horizon)
            for horizon, features in features_by_horizon.items()
        ])
        shared = predictions[MODEL_COLUMNS].notna().all(axis=1)
        scores = score_common_samples(predictions, shared)
        comparisons.append(scores)
        daily_tables.append(lightgbm_clearsky.compare_daily(predictions.rename(columns={
            "offgrid_base": "lgbm_base", "offgrid_clearsky": "lgbm_clearsky",
        }), shared))
        if split == "validation":
            report_validation_verdict(scores)

    comparison = pd.concat(comparisons, ignore_index=True)
    daily = pd.concat(daily_tables, ignore_index=True)
    check_pr19(comparison)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat(diagnoses, ignore_index=True).to_csv(OUT_DIR / "diagnosis.csv", index=False, float_format="%.6f")
    comparison.to_csv(OUT_DIR / "comparison.csv", index=False, float_format="%.6f")
    daily.to_csv(OUT_DIR / "daily_paired.csv", index=False, float_format="%.6f")
    plot_deltas(comparison)

    summary = daily.assign(improved=daily["delta_mae_w"].lt(0)).groupby(["split", "horizon"], sort=False).agg(
        days=("date", "size"), better_days=("improved", "sum"), median_delta_w=("delta_mae_w", "median"),
    )
    print("离网训练的逐日白天配对比较：")
    print(summary.to_string(float_format="{:.3f}".format))
    print(f"已保存指标和图表到 {OUT_DIR}")


if __name__ == "__main__":
    main()
