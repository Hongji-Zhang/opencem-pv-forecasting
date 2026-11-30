"""评估持续性与昨日同时刻基线，并绘制测试集预测曲线。

运行：.venv/bin/python src/baseline.py
"""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

if __package__:
    from . import config, dataset, evaluate
else:
    import config
    import dataset
    import evaluate

HORIZONS = (1, 3, 6, 12)
MAIN_HORIZON = 3
MODELS = {"persistence": "Persistence", "yesterday": "Same time yesterday"}
OUT_DIR = config.RESULTS_DIR / "baseline"


def make_baseline_predictions(data: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """以目标时刻为索引，返回一个提前量的真实值、分组和两个预测值。"""
    if horizon not in HORIZONS:
        raise ValueError(f"提前量必须是 {HORIZONS} 中的一个步数。")

    actual = data["pv1power"]
    target_times = actual.index
    prediction_times = target_times - horizon * dataset.INTERVAL
    yesterday_times = target_times - pd.Timedelta(days=1)

    predictions = data[["split", "is_day", "regime", "curtailment"]].copy()
    predictions.index = target_times.rename("target_time")
    predictions["actual"] = actual.to_numpy()
    predictions["horizon"] = horizon
    # 用时间戳取值，即使历史时间格缺失，也不会误取到旁边的一格。
    # 先取出数值，避免 pandas 用历史时间戳对齐到目标时间戳。
    predictions["persistence"] = actual.reindex(prediction_times).to_numpy()
    predictions["yesterday"] = actual.reindex(yesterday_times).to_numpy()
    return predictions


def score_baselines(predictions: pd.DataFrame) -> pd.DataFrame:
    """用共用评估模块给两个基线打分。"""
    metrics = []
    for model in MODELS:
        model_predictions = predictions.rename(columns={model: "prediction"})
        scores = evaluate.evaluate(model_predictions)
        scores.insert(0, "model", model)
        metrics.append(scores)
    return pd.concat(metrics, ignore_index=True)


def select_test_days(test: pd.DataFrame) -> list[tuple[str, pd.Timestamp, float]]:
    """在实测完整的测试日中选日发电量最高、中位附近、最低的三天。"""
    # 次日 00:00 结束的区间，其电量属于前一个自然日。
    interval_days = (test.index - dataset.INTERVAL).normalize()
    by_day = test["actual"].groupby(interval_days)
    intervals_per_day = pd.Timedelta(days=1) // dataset.INTERVAL
    complete = by_day.count().eq(intervals_per_day)
    # 每格的平均功率 W 乘以该格时长 h，再换算为 kWh。
    hours_per_interval = dataset.INTERVAL / pd.Timedelta(hours=1)
    daily_energy = by_day.sum().loc[complete] * hours_per_interval / 1000
    ranked = daily_energy.sort_values(kind="stable")
    if len(ranked) < 3:
        raise ValueError("至少需要 3 个实测完整的测试日才能按日发电量选图。")

    positions = [len(ranked) - 1, len(ranked) // 2, 0]
    labels = ["Sunny proxy", "Partly cloudy proxy", "Overcast proxy"]
    return [(label, ranked.index[position], ranked.iloc[position])
            for label, position in zip(labels, positions)]


def plot_test_days(test: pd.DataFrame) -> None:
    """画出三种发电量代表日的 15 分钟提前预测。"""
    days = select_test_days(test)
    fig, axes = plt.subplots(len(days), 1, figsize=(11, 9), sharey=True,
                             layout="constrained")
    fig.suptitle("15-minute-ahead PV forecasts on three test days")
    for position, (ax, (label, date, energy)) in enumerate(zip(axes, days)):
        end = date + pd.Timedelta(days=1)
        day = test.loc[(test.index > date) & (test.index <= end)]
        ax.plot(day.index, day["actual"], color="#202631", lw=1.6, label="Actual")
        ax.plot(day.index, day["persistence"], color="#0072b2", lw=1.2,
                linestyle="--", label=MODELS["persistence"])
        ax.plot(day.index, day["yesterday"], color="#d55e00", lw=1.2,
                linestyle=":", label=MODELS["yesterday"])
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


def plot_mae_vs_horizon(metrics: pd.DataFrame) -> None:
    """画出测试集白天 MAE 随提前量的变化。"""
    daylight = metrics.loc[metrics["split"].eq("test") & metrics["subset"].eq("day")]
    minutes_per_interval = int(dataset.INTERVAL / pd.Timedelta(minutes=1))
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for model, label in MODELS.items():
        scores = daylight.loc[daylight["model"].eq(model)].sort_values("horizon")
        ax.plot(scores["horizon"] * minutes_per_interval, scores["mae_w"],
                marker="o", label=label)
    ax.set_title("Daytime forecast error on the test split")
    ax.set_xlabel("Forecast horizon (min)")
    ax.set_ylabel("MAE (W)")
    ax.set_xticks([horizon * minutes_per_interval for horizon in HORIZONS])
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(OUT_DIR / "mae_vs_horizon.png", dpi=150)
    plt.close(fig)


def main() -> None:
    # 脚本只保存 PNG，使用无需窗口的绘图后端。
    plt.switch_backend("Agg")
    data = pd.read_parquet(dataset.DATASET_PATH)
    predictions = pd.concat([make_baseline_predictions(data, horizon) for horizon in HORIZONS])
    metrics = score_baselines(predictions)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(OUT_DIR / "metrics.csv", index=False, float_format="%.6f")

    main_scores = metrics.loc[metrics["split"].eq("test") & metrics["horizon"].eq(MAIN_HORIZON)]
    print("测试集，h = 3（15 分钟），MAE 和 RMSE 单位为 W：")
    print(main_scores[["model", "subset", "mae_w", "rmse_w", "n_samples", "n_dropped"]]
          .to_string(index=False, float_format="{:.2f}".format))

    main_test = predictions.loc[predictions["split"].eq("test")
                                & predictions["horizon"].eq(MAIN_HORIZON)]
    plot_test_days(main_test)
    plot_mae_vs_horizon(metrics)
    print(f"已保存指标和图表到 {OUT_DIR}")


if __name__ == "__main__":
    main()
