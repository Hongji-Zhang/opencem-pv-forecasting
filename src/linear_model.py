"""训练并评估用滞后特征预测光伏功率的 Ridge 模型。

运行：.venv/bin/python src/linear_model.py
"""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

if __package__:
    from . import baseline, config, dataset, evaluate
    from .features import FEATURE_COLUMNS, make_features
else:
    import baseline
    import config
    import dataset
    import evaluate
    from features import FEATURE_COLUMNS, make_features

HORIZONS = baseline.HORIZONS
MAIN_HORIZON = baseline.MAIN_HORIZON
ALPHAS = (0.1, 1, 10, 100)
TRAINING_SCOPES = ("all", "offgrid")
EVALUATION_COLUMNS = ["actual", "split", "is_day", "regime", "curtailment"]
OUT_DIR = config.RESULTS_DIR / "linear"


def select_training_rows(
    features: pd.DataFrame, training_scope: str, horizon: int
) -> pd.DataFrame:
    """选出指定运行模式下，特征和实测值齐全的训练集白天样本。"""
    train_mask = features["split"].eq("train") & features["is_day"]
    if training_scope == "offgrid":
        # 和既有任务的分组一致，训练范围按目标时刻的运行模式划分。
        train_mask &= features["regime"].eq("offgrid")
    candidates = features.loc[train_mask]
    with_features = candidates.dropna(subset=FEATURE_COLUMNS)
    training = with_features.dropna(subset=["actual"])
    print(
        f"  h={horizon:2d} {training_scope:7s} 训练样本 {len(training):,}/{len(candidates):,}，"
        f" 剔除特征缺失 {len(candidates) - len(with_features):,} 条，"
        f"另剔除目标缺失 {len(with_features) - len(training):,} 条"
    )
    if training.empty:
        raise ValueError(f"h={horizon} 的 {training_scope} 范围没有可用的训练样本。")
    return training


def fit_model(training: pd.DataFrame, alpha: float) -> Pipeline:
    """用传入的训练集同时拟合标准化器和 Ridge。"""
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha, random_state=0))
    model.fit(training[FEATURE_COLUMNS], training["actual"])
    return model


def make_predictions(
    model: Pipeline, features: pd.DataFrame, horizon: int
) -> pd.DataFrame:
    """白天使用 Ridge，夜间只需要持续性预测所用的当前功率。"""
    predictions = features[EVALUATION_COLUMNS].copy()
    predictions["horizon"] = horizon
    predictions["persistence"] = features["lag_0"]
    predictions["prediction"] = features["lag_0"].where(~features["is_day"])

    # 留住缺测行，让 evaluate 按各个子集统计有多少样本无法评分。
    complete_day = features["is_day"] & features[FEATURE_COLUMNS].notna().all(axis=1)
    if complete_day.any():
        predictions.loc[complete_day, "prediction"] = model.predict(
            features.loc[complete_day, FEATURE_COLUMNS]
        )
    predictions["prediction"] = predictions["prediction"].clip(lower=0)
    return predictions


def search_validation(features: pd.DataFrame) -> pd.DataFrame:
    """只看 h=3 的验证集白天 MAE，比较八种参数组合。"""
    validation = features.loc[features["split"].eq("validation") & features["is_day"]]
    if validation.empty:
        raise ValueError("验证集没有白天样本。")

    rows = []
    print("验证集搜索所用的训练样本：")
    for training_scope in TRAINING_SCOPES:
        training = select_training_rows(features, training_scope, MAIN_HORIZON)
        for alpha in ALPHAS:
            model = fit_model(training, alpha)
            predictions = make_predictions(model, validation, MAIN_HORIZON)
            scores = evaluate.evaluate(predictions)
            day = scores.loc[scores["subset"].eq("day")].iloc[0]
            rows.append({
                "alpha": alpha,
                "training_scope": training_scope,
                "mae_w": day["mae_w"],
                "train_n_samples": len(training),
                "n_samples": day["n_samples"],
                "n_dropped": day["n_dropped"],
            })

    search = pd.DataFrame(rows)
    if search["mae_w"].isna().all():
        raise ValueError("验证集没有可以计算白天 MAE 的样本。")
    search["selected"] = search.index == search["mae_w"].idxmin()
    return search


def score_common_samples(predictions: pd.DataFrame) -> pd.DataFrame:
    """两种模型在相同的样本上评分，任一模型缺测时两边都剔除。"""
    shared = predictions[["prediction", "persistence"]].notna().all(axis=1)
    common = predictions[EVALUATION_COLUMNS + ["horizon"]].copy()
    metrics = []
    for model, column in (("persistence", "persistence"), ("linear", "prediction")):
        common["prediction"] = predictions[column].where(shared)
        scores = evaluate.evaluate(common)
        scores.insert(0, "model", model)
        metrics.append(scores)
    return pd.concat(metrics, ignore_index=True)


def plot_coefficients(coefficients: pd.DataFrame) -> None:
    """按绝对值大小展示主模型的标准化系数。"""
    ranked = coefficients.sort_values(
        "coefficient_w", key=lambda values: values.abs(), ascending=False, kind="stable",
    )
    weights = ranked["coefficient_w"]
    colors = ["#0072b2" if weight >= 0 else "#d55e00" for weight in weights]
    fig, ax = plt.subplots(figsize=(9, 7), layout="constrained")
    ax.barh(ranked["feature"], weights, color=colors)
    ax.invert_yaxis()
    ax.axvline(0, color="#202631", lw=0.9)
    ax.set_title("Standardized Ridge coefficients (15-minute horizon)")
    ax.set_xlabel("Change in predicted PV power (W per 1 SD of the feature)")
    ax.set_ylabel("Feature")
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.25)
    fig.savefig(OUT_DIR / "coefficients_h3.png", dpi=150)
    plt.close(fig)


def plot_test_days(test: pd.DataFrame) -> None:
    """复用持续性基线选出的日期，对照实测和两种预测。"""
    days = baseline.select_test_days(test)
    fig, axes = plt.subplots(len(days), 1, figsize=(11, 9), sharey=True,
                             layout="constrained")
    fig.suptitle("15-minute-ahead PV forecasts on three test days")
    for position, (ax, (label, date, energy)) in enumerate(zip(axes, days)):
        end = date + pd.Timedelta(days=1)
        day = test.loc[(test.index > date) & (test.index <= end)]
        ax.plot(day.index, day["actual"], color="#202631", lw=1.7, label="Actual")
        ax.plot(day.index, day["persistence"], color="#0072b2", lw=1.2,
                linestyle="--", label="Persistence")
        ax.plot(day.index, day["prediction"], color="#d55e00", lw=1.3, label="Ridge")
        ax.set_title(f"{date:%Y-%m-%d}  |  {label}  |  {energy:.2f} kWh")
        ax.set_ylabel("PV power (W)")
        ax.set_xlim(date, end)
        ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 4), tz=config.TIMEZONE))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=config.TIMEZONE))
        ax.grid(alpha=0.25)
        if position == 0:
            ax.legend(loc="upper right", ncols=3)

    fig.supxlabel(f"Local target time ({config.TIMEZONE})")
    fig.savefig(OUT_DIR / "test_days_h3.png", dpi=150)
    plt.close(fig)
    print("测试集代表日（按发电量从高到低）：" + "，".join(
        f"{date:%Y-%m-%d}（{energy:.2f} kWh）" for _, date, energy in days
    ))


def plot_mae_vs_horizon(daylight: pd.DataFrame) -> None:
    """对比每个提前量上两种模型都有预测的测试集白天样本。"""
    minutes_per_interval = int(dataset.INTERVAL / pd.Timedelta(minutes=1))
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    styles = [
        ("persistence", "Persistence", "#0072b2", "--"),
        ("linear", "Ridge", "#d55e00", "-"),
    ]
    for model, label, color, linestyle in styles:
        scores = daylight.loc[daylight["model"].eq(model)].sort_values("horizon")
        ax.plot(scores["horizon"] * minutes_per_interval, scores["mae_w"], marker="o",
                color=color, linestyle=linestyle, label=label)

    ax.set_title("Test daytime MAE on matched samples")
    ax.set_xlabel("Forecast horizon (min)")
    ax.set_ylabel("MAE (W)")
    ax.set_xticks([horizon * minutes_per_interval for horizon in HORIZONS])
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.savefig(OUT_DIR / "mae_vs_horizon.png", dpi=150)
    plt.close(fig)


def main() -> None:
    """完成验证集选参，再用训练集重训，最后统一评估并保存结果。"""
    plt.switch_backend("Agg")
    data = pd.read_parquet(dataset.DATASET_PATH)
    features_by_horizon = {h: make_features(data, h) for h in HORIZONS}
    search = search_validation(features_by_horizon[MAIN_HORIZON])
    best = search.loc[search["selected"]].iloc[0]
    alpha = float(best["alpha"])
    training_scope = best["training_scope"]
    print(f"验证集选出 {training_scope}，alpha={alpha:g}，白天 MAE {best['mae_w']:.2f} W。")

    print("最终重训所用的训练样本：")
    models = {}
    for horizon, features in features_by_horizon.items():
        training = select_training_rows(features, training_scope, horizon)
        models[horizon] = fit_model(training, alpha)

    # 选参和重训都完成后才生成并评估测试集预测。
    predictions = pd.concat([
        make_predictions(models[horizon], features, horizon)
        for horizon, features in features_by_horizon.items()
    ])
    metrics = evaluate.evaluate(predictions)
    test_rows = predictions["split"].eq("test")
    main_horizon = predictions["horizon"].eq(MAIN_HORIZON)
    validation_h3 = predictions["split"].eq("validation") & main_horizon
    common_metrics = score_common_samples(predictions.loc[test_rows | validation_h3])
    comparison_h3 = common_metrics.loc[common_metrics["horizon"].eq(MAIN_HORIZON)]
    common_day = common_metrics.loc[
        common_metrics["split"].eq("test") & common_metrics["subset"].eq("day")
    ]

    # 输入由 StandardScaler 转成标准差单位，系数保留预测的 W 单位。
    coefficients = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "coefficient_w": models[MAIN_HORIZON].named_steps["ridge"].coef_,
    })
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(OUT_DIR / "metrics.csv", index=False, float_format="%.6f")
    comparison_h3.to_csv(OUT_DIR / "comparison_h3.csv", index=False, float_format="%.6f")
    search.to_csv(OUT_DIR / "validation_search.csv", index=False, float_format="%.6f")
    coefficients.to_csv(OUT_DIR / "coefficients_h3.csv", index=False, float_format="%.6f")
    plot_coefficients(coefficients)
    plot_test_days(predictions.loc[test_rows & main_horizon])
    plot_mae_vs_horizon(common_day)

    print("测试集白天，同样本 MAE 和 RMSE（W）：")
    print(common_day[["model", "horizon", "mae_w", "rmse_w", "n_samples"]]
          .to_string(index=False, float_format="{:.2f}".format))
    print(f"已保存指标和图表到 {OUT_DIR}")


if __name__ == "__main__":
    main()
