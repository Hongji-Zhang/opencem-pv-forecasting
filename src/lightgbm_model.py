"""用 LightGBM 预测光伏功率，并在相同样本上比较 Ridge 和持续性基线。

运行：.venv/bin/python src/lightgbm_model.py
"""

from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from lightgbm import LGBMRegressor, early_stopping
from sklearn.pipeline import Pipeline

if __package__:
    from . import baseline, config, dataset, evaluate, linear_model
    from .features import FEATURE_COLUMNS, make_features
else:
    import baseline
    import config
    import dataset
    import evaluate
    import linear_model
    from features import FEATURE_COLUMNS, make_features

HORIZONS = baseline.HORIZONS
MAIN_HORIZON = baseline.MAIN_HORIZON
OUT_DIR = config.RESULTS_DIR / "lightgbm"
MAX_ESTIMATORS = 2000
PATIENCE = 100
MODEL_COLUMNS = ["persistence", "ridge", "lightgbm"]
SCORE_GROUPS = ["split", "horizon", "subset"]


@dataclass(frozen=True)
class LightGBMConfig:
    train_scope: str
    objective: str
    num_leaves: int
    min_child_samples: int


def make_model(params: LightGBMConfig, n_estimators: int) -> LGBMRegressor:
    """早停和最终重训使用同一组建树参数。"""
    return LGBMRegressor(
        objective=params.objective,
        metric=params.objective,
        num_leaves=params.num_leaves,
        min_child_samples=params.min_child_samples,
        learning_rate=0.05,
        n_estimators=n_estimators,
        seed=0,
        deterministic=True,
        # 固定直方图算法，让重复拟合使用相同的建树方式。
        force_col_wise=True,
        num_threads=4,
        verbose=-1,
    )


def validation_day_rows(features: pd.DataFrame) -> pd.DataFrame:
    """按目标时刻取验证集白天行，沿用 Ridge 的分组。"""
    return features.loc[features["split"].eq("validation") & features["is_day"]]


def fit_with_early_stopping(
    training: pd.DataFrame, validation: pd.DataFrame, params: LightGBMConfig,
) -> LGBMRegressor:
    """用训练集建树，按验证集白天的 l1 或 l2 误差选轮数。"""
    complete = validation.dropna(subset=FEATURE_COLUMNS + ["actual"])
    if complete.empty:
        raise ValueError("验证集没有特征和实测值都齐全的白天样本。")
    model = make_model(params, MAX_ESTIMATORS)
    model.fit(
        training[FEATURE_COLUMNS], training["actual"],
        eval_X=complete[FEATURE_COLUMNS],
        eval_y=complete["actual"],
        callbacks=[early_stopping(PATIENCE, first_metric_only=True, verbose=False)],
    )
    return model


def fit_lightgbm(
    training: pd.DataFrame, params: LightGBMConfig, n_estimators: int,
) -> LGBMRegressor:
    """轮数已经确定后，只传训练集重训。树模型直接用原单位。"""
    model = make_model(params, n_estimators)
    model.fit(training[FEATURE_COLUMNS], training["actual"])
    return model


def search_validation(features: pd.DataFrame) -> pd.DataFrame:
    """比较 h=3 的 16 个组合，用验证集白天 MAE 选配置。"""
    validation = validation_day_rows(features)
    rows = []
    for train_scope in linear_model.TRAINING_SCOPES:
        training = linear_model.select_training_rows(features, train_scope, MAIN_HORIZON)
        for objective, num_leaves, min_child_samples in product(("l2", "l1"), (15, 31), (20, 50)):
            params = LightGBMConfig(train_scope, objective, num_leaves, min_child_samples)
            model = fit_with_early_stopping(training, validation, params)

            # 早停按各自的损失挑轮数，网格统一按裁剪后的白天 MAE 比较。
            predictions = linear_model.make_predictions(model, validation, MAIN_HORIZON)
            scores = evaluate.evaluate(predictions)
            day = scores.loc[scores["subset"].eq("day")].iloc[0]
            rows.append({
                **asdict(params),
                "mae_w": day["mae_w"],
                "best_iteration": model.best_iteration_,
                "train_n_samples": len(training),
                "n_samples": day["n_samples"],
                "n_dropped": day["n_dropped"],
            })

    search = pd.DataFrame(rows)
    search["selected"] = search.index == search["mae_w"].idxmin()
    return search


def fit_final_model(
    features: pd.DataFrame,
    params: LightGBMConfig,
    horizon: int,
    *,
    best_iteration: int | None = None,
) -> tuple[LGBMRegressor, int]:
    """用训练集重训，h=3 可沿用获胜组合在网格搜索中选定的轮数。"""
    training = linear_model.select_training_rows(features, params.train_scope, horizon)
    if best_iteration is None:
        validation = validation_day_rows(features)
        stopped = fit_with_early_stopping(training, validation, params)
        best_iteration = stopped.best_iteration_
    return fit_lightgbm(training, params, best_iteration), best_iteration


def make_comparison_predictions(
    lightgbm: LGBMRegressor, ridge: Pipeline, features: pd.DataFrame, horizon: int,
) -> pd.DataFrame:
    """沿用 Ridge 的白天完整特征、夜间持续性和非负裁剪规则。"""
    predictions = linear_model.make_predictions(lightgbm, features, horizon).rename(
        columns={"prediction": "lightgbm"}
    )
    ridge_predictions = linear_model.make_predictions(ridge, features, horizon)
    predictions["ridge"] = ridge_predictions["prediction"]
    return predictions


def score_common_samples(predictions: pd.DataFrame) -> pd.DataFrame:
    """保留缺失行供 evaluate 计数，让三种方法在同一批行上评分。"""
    shared = predictions[MODEL_COLUMNS].notna().all(axis=1)
    common = predictions[linear_model.EVALUATION_COLUMNS + ["horizon"]].copy()
    metrics = []
    for model in MODEL_COLUMNS:
        common["prediction"] = predictions[model].where(shared)
        scores = evaluate.evaluate(common)
        scores.insert(0, "model", model)
        metrics.append(scores)

    comparison = pd.concat(metrics, ignore_index=True)
    baseline_errors = metrics[0][SCORE_GROUPS + ["mae_w", "rmse_w"]].rename(
        columns={"mae_w": "persistence_mae_w", "rmse_w": "persistence_rmse_w"}
    )
    comparison = comparison.merge(baseline_errors, on=SCORE_GROUPS, validate="many_to_one")
    for metric in ("mae", "rmse"):
        # 没有可评样本或基线误差为 0 时，技能分数没有定义。
        reference = comparison.pop(f"persistence_{metric}_w")
        comparison[f"{metric}_skill"] = (
            1 - comparison[f"{metric}_w"] / reference.where(reference.ne(0))
        )
    return comparison


def plot_feature_importance(model: LGBMRegressor, path: Path) -> None:
    """展示 h=3 的树用每个特征切分时累计获得的 gain。"""
    gains = pd.Series(
        model.booster_.feature_importance(importance_type="gain"),
        index=model.feature_name_,
    ).sort_values(ascending=False, kind="stable")
    fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
    ax.barh(gains.index, gains, color="#00846a")
    ax.invert_yaxis()
    ax.set_title("LightGBM feature importance (15-minute horizon)")
    ax.set_xlabel("Total split gain")
    ax.set_ylabel("Feature")
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.25)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("h=3 特征 gain 排名前五：" + "，".join(
        f"{feature}（{gain:.3g}）" for feature, gain in gains.head().items()
    ))


def plot_test_days(predictions: pd.DataFrame, path: Path) -> None:
    """沿用 Ridge 的三个代表日，画实测值和三种预测。"""
    # 用完整实测值选日，避免缺失预测影响代表日的选择。
    days = baseline.select_test_days(predictions)
    fig, axes = plt.subplots(len(days), 1, figsize=(11, 9), sharey=True,
                             layout="constrained")
    fig.suptitle("15-minute-ahead PV forecasts on three test days")
    for position, (ax, (label, date, energy)) in enumerate(zip(axes, days)):
        end = date + pd.Timedelta(days=1)
        day = predictions.loc[(predictions.index > date) & (predictions.index <= end)]
        ax.plot(day.index, day["actual"], color="#202631", lw=1.7, label="Actual")
        ax.plot(day.index, day["persistence"], color="#0072b2", lw=1.2,
                linestyle="--", label="Persistence")
        ax.plot(day.index, day["ridge"], color="#d55e00", lw=0.9,
                linestyle=":", label="Ridge")
        ax.plot(day.index, day["lightgbm"], color="#00846a", lw=1.35,
                label="LightGBM")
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
    print("测试集代表日（按发电量从高到低）：" + "，".join(
        f"{date:%Y-%m-%d}（{energy:.2f} kWh）" for _, date, energy in days
    ))


def plot_skill_vs_horizon(comparison: pd.DataFrame, path: Path) -> None:
    """展示两个模型在相同测试集白天样本上的 MAE 技能分数。"""
    day = comparison.loc[comparison["split"].eq("test") & comparison["subset"].eq("day")]
    minutes_per_interval = int(dataset.INTERVAL / pd.Timedelta(minutes=1))
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.axhline(0, color="#626874", lw=1, linestyle="--")
    styles = [("ridge", "Ridge", "#d55e00", "s"), ("lightgbm", "LightGBM", "#00846a", "o")]
    for model, label, color, marker in styles:
        scores = day.loc[day["model"].eq(model)].sort_values("horizon")
        ax.plot(scores["horizon"] * minutes_per_interval, scores["mae_skill"],
                color=color, marker=marker, label=label)
    ax.set_title("Test daytime MAE skill on matched samples")
    ax.set_xlabel("Forecast horizon (min)")
    ax.set_ylabel("MAE skill vs. persistence")
    ax.set_xticks([horizon * minutes_per_interval for horizon in baseline.HORIZONS])
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    """先在验证集确定配置和轮数，再统一生成指标和图表。"""
    plt.switch_backend("Agg")
    data = pd.read_parquet(dataset.DATASET_PATH)
    features_by_horizon = {horizon: make_features(data, horizon) for horizon in HORIZONS}

    print("验证集搜索所用的训练样本：")
    search = search_validation(features_by_horizon[MAIN_HORIZON])
    best = search.loc[search["selected"]].iloc[0]
    params = LightGBMConfig(
        best["train_scope"], best["objective"], int(best["num_leaves"]),
        int(best["min_child_samples"]),
    )
    print(
        f"验证集选出 {params.train_scope}，objective={params.objective}，"
        f"num_leaves={params.num_leaves}，min_child_samples={params.min_child_samples}，"
        f"白天 MAE {best['mae_w']:.2f} W。"
    )

    lightgbm_models = {}
    ridge_models = {}
    for horizon, features in features_by_horizon.items():
        print(f"最终训练 h={horizon}：")
        # h=3 的获胜组合已做过一次早停，可直接用该轮数重训。
        best_iteration = int(best["best_iteration"]) if horizon == MAIN_HORIZON else None
        lightgbm_models[horizon], iteration = fit_final_model(
            features, params, horizon, best_iteration=best_iteration,
        )
        print(f"  LightGBM 最终轮数 {iteration}")
        ridge_training = linear_model.select_training_rows(features, "offgrid", horizon)
        ridge_models[horizon] = linear_model.fit_model(ridge_training, alpha=0.1)

    # 所有模型固定后才生成测试预测。测试指标只算一次，两个 CSV 共用 LightGBM 的分数。
    predictions = pd.concat([
        make_comparison_predictions(lightgbm_models[horizon], ridge_models[horizon], features, horizon)
        for horizon, features in features_by_horizon.items()
    ])
    comparison = score_common_samples(predictions.loc[predictions["split"].isin(["validation", "test"])])
    training_predictions = predictions.loc[predictions["split"].eq("train")].rename(
        columns={"lightgbm": "prediction"}
    )
    train_metrics = evaluate.evaluate(training_predictions)
    metrics = pd.concat([
        train_metrics,
        comparison.loc[comparison["model"].eq("lightgbm"), train_metrics.columns],
    ], ignore_index=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(OUT_DIR / "metrics.csv", index=False, float_format="%.6f")
    search.to_csv(OUT_DIR / "validation_search.csv", index=False, float_format="%.6f")
    comparison.to_csv(OUT_DIR / "comparison.csv", index=False, float_format="%.6f")
    main_test = predictions.loc[
        predictions["split"].eq("test") & predictions["horizon"].eq(MAIN_HORIZON)
    ]
    plot_feature_importance(lightgbm_models[MAIN_HORIZON], OUT_DIR / "feature_importance_h3.png")
    plot_test_days(main_test, OUT_DIR / "test_days_h3.png")
    plot_skill_vs_horizon(comparison, OUT_DIR / "skill_vs_horizon.png")

    test_day = comparison.loc[comparison["split"].eq("test") & comparison["subset"].eq("day")]
    print("测试集白天，同样本 MAE 和 RMSE（W）及技能分数：")
    print(test_day[["model", "horizon", "mae_w", "rmse_w", "n_samples", "mae_skill", "rmse_skill"]]
          .to_string(index=False, float_format="{:.3f}".format))
    print(f"已保存指标和图表到 {OUT_DIR}")


if __name__ == "__main__":
    main()
