"""读取 1 分钟光伏功率，输出日统计、样本日曲线和月平均日曲线。

运行：.venv/bin/python src/plot_pv_overview.py
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from config import PROCESSED_DIR, RESULTS_DIR, TIMEZONE


EDA_DIR = RESULTS_DIR / "eda"
ANALYSIS_START = "2025-12-01"
SAMPLE_END = "2026-07-13"
MINUTES_PER_DAY = 24 * 60
LOW_COVERAGE = 0.90
HIGH_COVERAGE = 0.95


def summarize_days(power: pd.Series) -> pd.DataFrame:
    """按当地日期计算覆盖率、发电量、最大功率和首次／末次发电时刻。"""
    by_day = power.resample("D")
    # 覆盖率以完整的 1440 分钟为分母，首尾不满一天也按此计算。
    coverage = by_day.count() / MINUTES_PER_DAY
    # 每分钟平均功率 W × 1/60 h 得到 Wh，再除以 1000 得到 kWh。
    # 缺失分钟不计入，全天缺失时保留 NaN，便于区分零发电和没有记录。
    energy = by_day.sum(min_count=1) / 60_000
    positive_times = power.index.to_series().where(power > 0).resample("D")
    return pd.DataFrame({
        "coverage": coverage,
        "energy_kwh": energy,
        "max_power_w": by_day.max(),
        "first_positive_time": positive_times.first().dt.strftime("%H:%M"),
        "last_positive_time": positive_times.last().dt.strftime("%H:%M"),
    })


def plot_daily_energy(daily: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(12, 4.5), layout="constrained")
    dates = daily.index.tz_localize(None)
    enough_data = daily["coverage"] >= LOW_COVERAGE
    low_coverage = (daily["coverage"] > 0) & ~enough_data
    no_data = daily["coverage"] == 0

    ax.scatter(dates[enough_data], daily.loc[enough_data, "energy_kwh"],
               s=13, color="#176684", label="Coverage ≥ 90%")
    ax.scatter(dates[low_coverage], daily.loc[low_coverage, "energy_kwh"],
               s=17, color="#c05019", label="Coverage < 90%")
    # 全天无功率记录，用底部叉号标日期，CSV 中仍保留空值。
    ax.scatter(dates[no_data], [0] * no_data.sum(),
               s=14, color="#66727a", marker="x", label="No power data")
    ax.set(
        title="Inverter 1 — Daily PV energy",
        xlabel="Date (Asia/Shanghai)",
        ylabel="Observed daily energy (kWh)",
        xlim=(dates[0] - pd.Timedelta(hours=12), dates[-1] + pd.Timedelta(hours=12)),
    )
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.legend(ncols=3, loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(EDA_DIR / "daily_energy.png", dpi=150)
    plt.close(fig)


def set_local_hour_axis(ax: plt.Axes) -> None:
    ax.set(xlim=(0, 24), xticks=range(0, 25, 3), xlabel="Local time of day (hour)")


def plot_sample_days(power: pd.Series, daily: pd.DataFrame) -> None:
    candidates = daily.loc[ANALYSIS_START:SAMPLE_END]
    candidates = candidates.loc[candidates["coverage"] >= HIGH_COVERAGE]
    # 稳定排序让发电量相同的日子也能按固定顺序选出。
    ranked = candidates.sort_values("energy_kwh", kind="stable")
    highest = ranked.tail(3).iloc[::-1]
    lowest = ranked.head(3)

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, sharey=True,
                             layout="constrained")
    fig.suptitle("Inverter 1 — Sample PV days (coverage ≥ 95%)")
    for ax, days, label in zip(axes, [highest, lowest], ["Highest energy", "Lowest energy"]):
        for date, energy in days["energy_kwh"].items():
            day = power.loc[date.strftime("%Y-%m-%d")]
            hours = day.index.hour + day.index.minute / 60
            ax.plot(hours, day, linewidth=1.1, label=f"{date:%Y-%m-%d} ({energy:.2f} kWh)")
        ax.set(title=label, ylabel="PV power (W)")
        if not days.empty:
            ax.legend(loc="upper left")
        ax.grid(alpha=0.25)
    set_local_hour_axis(axes[-1])
    fig.savefig(EDA_DIR / "sample_days.png", dpi=150)
    plt.close(fig)


def plot_monthly_profile(power: pd.Series) -> None:
    power = power.loc[ANALYSIS_START:"2026-07"]
    local_times = power.index.tz_localize(None)
    minutes = local_times.hour * 60 + local_times.minute
    # 按当地月份和同一刻钟分组，直接平均其中有值的分钟功率。
    profile = pd.DataFrame({
        "month": local_times.to_period("M"),
        "quarter_hour": minutes // 15 * 15,
        "power_w": power.to_numpy(),
    })
    mean_power = profile.groupby(["month", "quarter_hour"])["power_w"].mean()
    curves = mean_power.unstack("month").reindex(range(0, MINUTES_PER_DAY, 15))

    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    for month, curve in curves.items():
        ax.plot(curve.index / 60, curve, linewidth=1.5, label=str(month))
    ax.set(title="Inverter 1 — Monthly mean PV profiles (15-minute bins)",
           ylabel="Mean PV power (W)")
    set_local_hour_axis(ax)
    ax.legend(ncols=2, loc="upper left")
    ax.grid(alpha=0.25)
    fig.savefig(EDA_DIR / "monthly_profile.png", dpi=150)
    plt.close(fig)


def print_summary(daily: pd.DataFrame) -> None:
    complete_days = daily.loc[daily["coverage"] >= HIGH_COVERAGE]
    recent_days = complete_days.loc[ANALYSIS_START:]
    print(f"总天数：{len(daily)}")
    for label, days in [("全部数据", complete_days), (f"{ANALYSIS_START} 起", recent_days)]:
        print(f"{label}，覆盖率 ≥ 95%：{len(days)} 天，"
              f"平均日发电量 {days['energy_kwh'].mean():.2f} kWh")
    first = complete_days["first_positive_time"].dropna()
    last = complete_days["last_positive_time"].dropna()
    if not first.empty:
        print(f"覆盖率 ≥ 95% 的日期中，最早首次发电 {first.min()}，"
              f"最晚末次发电 {last.max()}（当地时刻）")


def main() -> None:
    power = pd.read_parquet(PROCESSED_DIR / "pv_inv1_1min.parquet",
                            columns=["pv1power"])["pv1power"].tz_convert(TIMEZONE)
    daily = summarize_days(power)
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    daily.to_csv(EDA_DIR / "daily_summary.csv", index_label="date", date_format="%Y-%m-%d")
    plot_daily_energy(daily)
    plot_sample_days(power, daily)
    plot_monthly_profile(power)
    print_summary(daily)


if __name__ == "__main__":
    main()
