"""分析 1 号逆变器的功率平衡、SOC 和疑似限发时段。

运行：.venv/bin/python src/analyze_curtailment.py
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import RESULTS_DIR, TIMEZONE
from resample_system import END_EXCLUSIVE, OUTPUT_PATH, START_DATE

OUT_DIR = RESULTS_DIR / "curtailment"
SOC_THRESHOLDS = (95, 98, 100)
MIN_NET_CHARGE_W = 1


def plot_power_balance(daylight: pd.DataFrame) -> None:
    """比较两种电网功率符号假设，并给出不含电网项的对照。"""
    pv = daylight["pv1power"]
    demand = daylight["outsumw"] + daylight["battery_power_w"]
    grid = daylight["gridpowerw_a"]
    # 字典没有说明 gridpowerw_a 的方向，所以两种符号都用同一批分钟检验。
    cases = [
        ("If grid is import", demand - grid),
        ("Without grid term", demand.where(grid.notna())),
        ("If grid is export", demand + grid),
    ]
    low = min(pv.min(), *(expected.min() for _, expected in cases))
    high = max(pv.max(), *(expected.max() for _, expected in cases))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharex=True, sharey=True,
                             layout="constrained")
    fig.suptitle("Inverter 1 — Daylight power balance (PV > 0 W)")
    for ax, (title, expected) in zip(axes, cases):
        residual = (pv - expected).dropna()
        quantiles = residual.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
        values = ", ".join(f"{value:+.1f}" for value in quantiles)
        print(f"{title}，残差 P05 / P25 / P50 / P75 / P95：{values} W "
              f"（{len(residual):,} 分钟）")
        ax.scatter(expected, pv, s=3, alpha=0.12, linewidths=0, color="#0072b2")
        ax.plot([low, high], [low, high], "--", color="#666666", linewidth=1)
        ax.set(title=f"{title}\nMedian residual {quantiles.loc[0.5]:+.1f} W")
        ax.grid(alpha=0.2)
        ax.set_aspect("equal", adjustable="box")

    # 电网读数为 0 时，近似功率平衡不依赖电网方向的假设。
    zero_grid = (pv - demand).loc[grid.eq(0)].dropna()
    values = ", ".join(f"{value:+.1f}" for value in zero_grid.quantile([0.05, 0.5, 0.95]))
    print(f"电网读数为 0 时残差 P05 / P50 / P95：{values} W（{len(zero_grid):,} 分钟）")
    axes[0].set_ylabel("Measured PV input (W)")
    fig.supxlabel("PV implied by load, battery and grid (W)")
    fig.savefig(OUT_DIR / "power_balance.png", dpi=150)
    plt.close(fig)


def plot_soc_profile(system: pd.DataFrame) -> None:
    """画 10:00–14:00 的功率分布，保留这个时段内实测为 0 的分钟。"""
    midday = system.between_time("10:00", "14:00", inclusive="left")
    # 最后一个分组只装 100%，方便区分刚接近满电和已经满电。
    bins = list(range(0, 101, 5)) + [np.nextafter(100.0, np.inf)]
    labels = [f"{low}–<{low + 5}" for low in range(0, 100, 5)] + ["100"]
    groups = pd.cut(midday["battsoc"], bins=bins, labels=labels, right=False)
    power_by_soc = midday["pv1power"].groupby(groups, observed=True)
    n = power_by_soc.count()
    quartiles = power_by_soc.quantile([0.25, 0.5, 0.75]).unstack()
    positions = np.arange(len(quartiles))

    fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    ax.vlines(positions, quartiles[0.25], quartiles[0.75], color="#66a9c7",
              linewidth=5, label="25th–75th percentiles")
    ax.scatter(positions, quartiles[0.5], color="#00486b", zorder=3, label="Median")
    ax.set_xticks(positions, [f"{group}\n{count:,}" for group, count in n.items()])
    ax.tick_params(axis="x", labelsize=8)
    ax.set(title="Inverter 1 — PV power by battery SOC, 10:00–14:00 local",
           xlabel="Battery SOC bin (%) and number of measured minutes",
           ylabel="PV input power (W)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.savefig(OUT_DIR / "pv_vs_soc.png", dpi=150)
    plt.close(fig)

    for label in ["85–<90", "90–<95", "95–<100", "100"]:
        if label in quartiles.index:
            print(f"10:00–14:00，SOC {label}%：PV 中位数 {quartiles.at[label, 0.5]:.1f} W "
                  f"（{n.at[label]:,} 分钟）")


def summarize_suspected_curtailment(
    daylight: pd.DataFrame, groups: list[pd.Index]
) -> pd.DataFrame:
    """分母是该时段所有 PV > 0 的分钟，分子是达到阈值的分钟。"""
    flags = pd.DataFrame(index=daylight.index)
    for threshold in SOC_THRESHOLDS:
        flags[f"soc_ge_{threshold}_fraction"] = daylight["battsoc"].ge(threshold)
    grouped = flags.groupby(groups)
    summary = grouped.sum().div(grouped.size(), axis="index")
    summary.insert(0, "daylight_minutes", grouped.size())
    return summary


def plot_near_full_vs_load(daylight: pd.DataFrame) -> None:
    """在 SOC ≥ 98% 的实测白天分钟，查看光伏功率和负载的关系。"""
    full = daylight.loc[daylight["battsoc"].ge(98), ["outsumw", "pv1power"]].dropna()
    correlation = full["outsumw"].corr(full["pv1power"])
    limit = full.max().max()
    fig, ax = plt.subplots(figsize=(7.7, 6), layout="constrained")
    ax.scatter(full["outsumw"], full["pv1power"], s=4, alpha=0.12,
               linewidths=0, color="#0072b2")
    ax.plot([0, limit], [0, limit], "--", color="#555555", label="PV = load")
    ax.set(title=f"Inverter 1 — Daylight minutes with SOC ≥ 98% (r = {correlation:.2f})",
           xlabel="AC load, outsumw (W)", ylabel="PV input power (W)")
    ax.set_aspect("equal", adjustable="box")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.savefig(OUT_DIR / "pv_vs_load_high_soc.png", dpi=150)
    plt.close(fig)
    print(f"SOC ≥ 98% 的白天分钟，PV 与负载 Pearson r = {correlation:.3f}"
          f"（{len(full):,} 分钟）")

def plot_suspected_curtailment(daylight: pd.DataFrame) -> None:
    """按月份和当地小时绘制三档 SOC 阈值的疑似限发比例。"""
    month = daylight.index.tz_localize(None).to_period("M").rename("month")
    hour = daylight.index.hour.rename("hour")
    summary = summarize_suspected_curtailment(daylight, [month, hour])
    months = pd.period_range(month.min(), month.max(), freq="M")
    hours = range(24)

    # 没有白天观测的格子保留 NaN；三幅图共用 0–100% 色标。
    cmap = plt.colormaps["YlOrRd"].with_extremes(bad="#d9dde0")
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True,
                             layout="constrained")
    fig.suptitle("Suspected PV curtailment by month and local hour")
    for ax, threshold in zip(axes, SOC_THRESHOLDS):
        rates = summary[f"soc_ge_{threshold}_fraction"].unstack("hour")
        rates = rates.reindex(index=months, columns=hours)
        heatmap = ax.imshow(rates, aspect="auto", interpolation="nearest",
                            cmap=cmap, vmin=0, vmax=1)
        ax.set(title=f"Battery SOC ≥ {threshold}%", ylabel="Month")
        ax.set_yticks(range(len(months)), labels=months.astype(str))
    axes[-1].set_xticks(hours)
    axes[-1].set_xlabel("Local hour (Asia/Shanghai) · Gray: no daylight observations")
    colorbar = fig.colorbar(heatmap, ax=axes, pad=0.02, ticks=np.linspace(0, 1, 6))
    colorbar.set_ticklabels(["0", "20", "40", "60", "80", "100"])
    colorbar.set_label("Share of daylight minutes (%)")
    fig.savefig(OUT_DIR / "suspected_curtailment.png", dpi=150)
    plt.close(fig)


def plot_system_day(day: pd.DataFrame, date: str, energy: float, label: str) -> None:
    """沿同一条当地时间轴对比功率、电池充放电和 SOC。"""
    hours = day.index.hour + day.index.minute / 60
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True,
                             layout="constrained")
    fig.suptitle(f"Inverter 1 — {date} · {label} ({energy:.2f} kWh)")

    axes[0].plot(hours, day["pv1power"], label="PV input", color="#0072b2")
    axes[0].plot(hours, day["outsumw"], label="AC load", color="#d55e00")
    axes[0].set_ylabel("Power (W)")
    axes[0].legend(loc="upper right")

    axes[1].axhline(0, color="#52616b", linewidth=0.8, zorder=1)
    axes[1].plot(hours, day["battery_power_w"], color="#009e73",
                 label="+ Charge / − discharge")
    axes[1].set_ylabel("Battery power (W)")
    axes[1].legend(loc="upper right")

    axes[2].plot(hours, day["battsoc"], color="#884088", label="Battery SOC")
    axes[2].set(ylabel="Battery SOC (%)", xlabel="Local time (h, Asia/Shanghai)",
                ylim=(0, 105), xlim=(0, 24), xticks=range(0, 25, 3))

    for ax in axes:
        ax.grid(alpha=0.25)
    fig.savefig(OUT_DIR / f"typical_day_{date}.png", dpi=150)
    plt.close(fig)


def plot_typical_days(system: pd.DataFrame) -> list[tuple[str, float]]:
    """返回选中的三个高发电量日和一个低发电量日及其发电量。"""
    plotted_columns = ["pv1power", "outsumw", "battsoc", "battery_power_w"]
    # 三层所需列必须在同一分钟都有值，覆盖率分母按全天 1440 分钟算。
    joint_coverage = system[plotted_columns].notna().all(axis=1).resample("D").sum() / 1440
    # 每分钟平均功率 W × 1/60 h，求和后除以 1000 得到 kWh。
    daily_energy = system["pv1power"].resample("D").sum(min_count=1) / 60_000
    ranked = daily_energy.loc[joint_coverage >= 0.95].sort_values(
        ascending=False, kind="stable"
    )

    chosen = []
    # 以实测发电量选代表日；保留每分钟原值，曲线遇到缺失点自然断开。
    for energy_group, label in [(ranked.head(3), "High energy"),
                                (ranked.iloc[3:].tail(1), "Low energy")]:
        for day_start, energy in energy_group.items():
            date = day_start.strftime("%Y-%m-%d")
            plot_system_day(system.loc[date], date, energy, label)
            chosen.append((date, float(energy)))
    return chosen


def print_summary(system: pd.DataFrame, daylight: pd.DataFrame, monthly: pd.DataFrame) -> None:
    grid = system["gridpowerw_a"].dropna()
    nonzero_grid = grid.loc[grid.ne(0)]
    print(f"电网字段非零：{len(nonzero_grid):,} / {len(grid):,} 个有效分钟"
          f"（{len(nonzero_grid) / len(grid):.1%}）")
    print(f"电网字段最后一次非零：{nonzero_grid.index.max()}（当地时间）")

    soc = daylight["battsoc"]
    print(f"白天（PV > 0 W）：{len(daylight):,} 分钟，SOC 缺失 {soc.isna().sum():,} 分钟。")
    for threshold in SOC_THRESHOLDS:
        candidates = soc.ge(threshold)
        print(f"SOC ≥ {threshold}%：{candidates.sum():,} 分钟（{candidates.mean():.2%}）")

    hour = daylight.index.hour.rename("hour")
    hourly = summarize_suspected_curtailment(daylight, [hour])
    peak_month = monthly["soc_ge_98_fraction"].idxmax()
    peak_hour = hourly["soc_ge_98_fraction"].idxmax()
    print(f"按 SOC ≥ 98%，最高月份 {peak_month}（{monthly.at[peak_month, 'soc_ge_98_fraction']:.1%}），"
          f"最高时段 {peak_hour:02d}:00–{peak_hour + 1:02d}:00"
          f"（{hourly.at[peak_hour, 'soc_ge_98_fraction']:.1%}，当地时间）。")

    # 留 1 W 的余量，避免电流平均时接近 0 的浮点误差被判为充电。
    lower_risk = (soc.lt(95) & daylight["battery_power_w"].gt(MIN_NET_CHARGE_W)
                  & daylight["battchgpower"].gt(0))
    print(f"白天 SOC < 95%：{soc.lt(95).sum():,} 分钟（{soc.lt(95).mean():.2%}）。"
          f"同时净充电 > {MIN_NET_CHARGE_W} W 且充电读数 > 0："
          f"{lower_risk.sum():,} 分钟（{lower_risk.mean():.2%}）。")


def main() -> None:
    system = pd.read_parquet(OUTPUT_PATH).tz_convert(TIMEZONE)
    # 字典定义正电流为放电。用每分钟平均电压 × 平均电流近似电池净功率，正号改为充电。
    system["battery_power_w"] = -system["battvolt"] * system["battcurr"]
    daylight = system.loc[system["pv1power"].gt(0)]
    month = daylight.index.tz_localize(None).to_period("M").rename("month")
    last_date = pd.Timestamp(END_EXCLUSIVE) - pd.Timedelta(days=1)
    months = pd.period_range(START_DATE, last_date, freq="M", name="month")
    monthly = summarize_suspected_curtailment(daylight, [month]).reindex(months)
    monthly["daylight_minutes"] = monthly["daylight_minutes"].fillna(0).astype(int)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    monthly.to_csv(OUT_DIR / "summary.csv")
    print_summary(system, daylight, monthly)
    plot_power_balance(daylight)
    plot_soc_profile(system)
    plot_suspected_curtailment(daylight)
    plot_near_full_vs_load(daylight)
    typical_days = plot_typical_days(system)
    print("典型日：" + "，".join(f"{date}（{energy:.2f} kWh）" for date, energy in typical_days))
    print(f"结果已保存到 {OUT_DIR}")


if __name__ == "__main__":
    main()
