"""量化离网光伏限发和损失，并用人工截断验证两个简单的可发功率估计。

运行：.venv/bin/python src/offgrid_curtailment.py
晴空包络 P_cs = a × GHI，只用离网训练集的不限发白天分钟拟合 a。
当日晴空指数 k_day 可用同一天稍晚的观测，是事后回顾性估计，不能用于预测。
"""

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __package__:
    from . import config
    from .clearsky import clearsky_ghi, site_location
    from .dataset import MINUTE_PATH, SPLIT_RANGES, assign_splits
else:
    import config
    from clearsky import clearsky_ghi, site_location
    from dataset import MINUTE_PATH, SPLIT_RANGES, assign_splits

OUT_DIR = config.RESULTS_DIR / "offgrid_curtailment"
SOC_LIMIT = 95
FLAT_CHARGE_W = 50
MIN_GHI = 20
MIN_FREE_MINUTES = 60
W_MIN_PER_KWH = 60_000
METHODS = ("clear_sky", "daily_index")


def load_minutes() -> pd.DataFrame:
    """沿用第一阶段的几何太阳高度角，按数据的当地分钟标签取值。"""
    minutes = pd.read_parquet(MINUTE_PATH).tz_convert(config.TIMEZONE).sort_index()
    solar = site_location().get_solarposition(minutes.index)
    minutes["is_day"] = solar["elevation"] > 5
    minutes["ghi_clearsky"] = clearsky_ghi(minutes.index)
    minutes["battery_power_w"] = -minutes["battvolt"] * minutes["battcurr"]
    # 18:23 这一分钟跨越了断点，第一条完整的离网分钟从 18:24 开始。
    grid_off = pd.Timestamp(config.GRID_OFF_TIME, tz=config.TIMEZONE)
    minutes["regime"] = np.where(minutes.index >= grid_off, "offgrid", "grid")
    minutes["split"] = assign_splits(minutes.index)
    return minutes


def curtailment_counts(daylight: pd.DataFrame) -> dict:
    """缺失读数不算作不限发，各定义用自己的有效分钟作分母。"""
    soc_known = daylight["battsoc"].notna()
    battery_known = daylight["battery_power_w"].notna()
    soc_full = daylight["battsoc"].ge(SOC_LIMIT)
    flat = daylight["battery_power_w"].lt(FLAT_CHARGE_W)
    row = {"daylight_minutes": len(daylight)}
    for name, known, flag in (
        ("soc_full", soc_known, soc_full),
        ("soc_full_flat", soc_known & battery_known, soc_full & flat),
    ):
        curtailed = known & flag
        free = known & ~flag
        row[f"{name}_known_minutes"] = int(known.sum())
        row[f"{name}_curtailed_minutes"] = int(curtailed.sum())
        row[f"{name}_share"] = curtailed.sum() / known.sum() if known.any() else np.nan
        for state, mask in (("curtailed", curtailed), ("free", free)):
            row[f"{name}_{state}_mean_pv_w"] = daylight.loc[mask, "pv1power"].mean()
            row[f"{name}_{state}_mean_load_w"] = daylight.loc[mask, "outsumw"].mean()
    return row


def summarize_curtailment(minutes: pd.DataFrame) -> pd.DataFrame:
    """按模式和月份汇总白天，另给各模式的总计行。"""
    day = minutes.loc[minutes["is_day"]]
    rows = []
    for regime, regime_rows in day.groupby("regime", sort=False):
        for month, group in regime_rows.groupby(regime_rows.index.strftime("%Y-%m")):
            rows.append({"regime": regime, "month": month, **curtailment_counts(group)})
        rows.append({"regime": regime, "month": "all", **curtailment_counts(regime_rows)})
    return pd.DataFrame(rows)


def usable_sun(minutes: pd.DataFrame) -> pd.Series:
    """晴空比值和能量估计同时要求白天和足够的 GHI。"""
    return minutes["is_day"] & minutes["ghi_clearsky"].ge(MIN_GHI)


def fit_clear_sky_envelope(minutes: pd.DataFrame) -> float:
    """只用离网训练集、SOC < 95% 且 GHI ≥ 20 的白天分钟拟合比例 a。"""
    start, end = (pd.Timestamp(date, tz=config.TIMEZONE) for date in SPLIT_RANGES["train"])
    grid_off = pd.Timestamp(config.GRID_OFF_TIME, tz=config.TIMEZONE)
    train = minutes.loc[(minutes.index >= max(start, grid_off)) & (minutes.index < end)]
    valid = usable_sun(train) & train["battsoc"].lt(SOC_LIMIT) & train["pv1power"].notna()
    pairs = train.loc[valid]
    a = (pairs["pv1power"] / pairs["ghi_clearsky"]).quantile(0.95)
    if not np.isfinite(a) or a <= 0:
        raise ValueError("离网训练集没有足够的有效数据拟合正值晴空包络")
    return float(a)


def daily_clear_sky_index(pv_w: pd.Series, envelope_w: pd.Series) -> float:
    """对传入的候选分钟求比值中位数，至少需要 60 对有效数据。"""
    ratios = (pv_w / envelope_w.where(envelope_w > 0)).dropna()
    if len(ratios) < MIN_FREE_MINUTES:
        return float("nan")
    return float(ratios.median())


def clip_pv(pv: pd.Series, cap: pd.Series) -> tuple[pd.Series, pd.Series]:
    """模拟负载上限，恰好等于上限时没有丢失功率。"""
    return np.minimum(pv, cap), pv.gt(cap)


def lost_energy_kwh(available_w: pd.Series, observed_w: pd.Series) -> float:
    """逐分钟只取正的功率差，再把 W·min 换算成 kWh。"""
    return float((available_w - observed_w).clip(lower=0).sum() / W_MIN_PER_KWH)


def daily_lost_energy(offgrid: pd.DataFrame) -> pd.DataFrame:
    """只加总有实测的限发分钟，不补齐缺失数据或不完整的日期。"""
    rows = []
    for date, day in offgrid.groupby(offgrid.index.normalize()):
        daylight = day.loc[day["is_day"]]
        usable = day.loc[usable_sun(day) & day["battsoc"].notna() & day["pv1power"].notna()]
        curtailed = usable.loc[usable["battsoc"].ge(SOC_LIMIT)]
        free = usable.loc[usable["battsoc"].lt(SOC_LIMIT)]
        k = daily_clear_sky_index(free["pv1power"], free["envelope_w"])
        upper_loss = lost_energy_kwh(curtailed["envelope_w"], curtailed["pv1power"])
        daily_loss = lost_energy_kwh(k * curtailed["envelope_w"], curtailed["pv1power"])
        rows.append({
            "date": date.strftime("%Y-%m-%d"),
            "split": day["split"].iloc[0],
            "observed_pv_minutes": int(day["pv1power"].count()),
            "daylight_minutes_in_data": len(daylight),
            "known_daylight_minutes": int(daylight["battsoc"].count()),
            "curtailed_daylight_minutes": int(daylight["battsoc"].ge(SOC_LIMIT).sum()),
            "curtailed_minutes_with_ghi": len(curtailed),
            "free_minutes_for_k": len(free),
            "lost_clear_sky_kwh": upper_loss if not usable.empty else np.nan,
            "lost_daily_index_kwh": daily_loss if np.isfinite(k) else np.nan,
            "actual_pv_kwh": day["pv1power"].sum(min_count=1) / W_MIN_PER_KWH,
            "k_day": k,
        })
    return pd.DataFrame(rows).set_index("date")


def energy_summary(daily: pd.DataFrame) -> dict:
    """每个估计的损失占比都用同一批日期的实测电量。"""
    groups = [("all", daily)] + [
        (split, daily.loc[daily["split"].eq(split)]) for split in SPLIT_RANGES
    ]
    summary = {}
    for name, group in groups:
        entry = {
            "days": len(group),
            "days_missing_k": int(group["k_day"].isna().sum()),
            "days_k_gt_1": int(group["k_day"].gt(1).sum()),
            "days_daily_index_loss_gt_clear_sky": int(
                group["lost_daily_index_kwh"].gt(group["lost_clear_sky_kwh"]).sum()
            ),
        }
        for method in METHODS:
            losses = group[f"lost_{method}_kwh"].dropna()
            actual = group.loc[losses.index, "actual_pv_kwh"]
            total_possible = losses.sum() + actual.sum()
            entry[method] = {
                "days_used": len(losses),
                "mean_lost_kwh_per_day": float(losses.mean()) if len(losses) else None,
                "lost_fraction_of_actual_plus_lost": (
                    float(losses.sum() / total_possible) if total_possible > 0 else None
                ),
            }
        summary[name] = entry
    return summary


def fake_curtailment_day(day: pd.DataFrame) -> tuple[pd.DataFrame, float] | None:
    """正午连续 240 分钟不限发才选入，模拟时只用原本不限发的有效白天。"""
    midday = day.between_time("10:00", "14:00", inclusive="left")
    if len(midday) != 240 or not midday["is_day"].all():
        return None
    if midday[["pv1power", "battsoc", "outsumw"]].isna().any().any():
        return None
    if not midday["battsoc"].lt(SOC_LIMIT).all():
        return None

    # 10:00–14:00 是入选条件。窗口外也可用于模拟，但不能把实际已限发的读数当真值。
    valid = usable_sun(day) & day["battsoc"].lt(SOC_LIMIT)
    case = day.loc[valid, ["pv1power", "outsumw", "envelope_w"]].dropna().copy()
    case["observed_w"], case["clipped"] = clip_pv(case["pv1power"], case["outsumw"])
    uncut = case.loc[~case["clipped"]]
    k = daily_clear_sky_index(uncut["observed_w"], uncut["envelope_w"])
    case["clear_sky"] = case["envelope_w"]
    case["daily_index"] = k * case["envelope_w"]
    return case, k


def fake_day_scores(case: pd.DataFrame, method: str, k: float) -> dict:
    """只在被截掉的分钟比较功率和损失，不让未截断的分钟稀释误差。"""
    hidden = case.loc[case["clipped"]]
    clipped_minutes = len(hidden)
    scored = hidden[method].notna().sum()
    error = hidden[method] - hidden["pv1power"]
    true_loss = lost_energy_kwh(hidden["pv1power"], hidden["observed_w"])
    estimate = lost_energy_kwh(hidden[method], hidden["observed_w"])
    return {
        "clipped_minutes": clipped_minutes,
        "scored_minutes": int(scored),
        "uncut_minutes_for_k": len(case) - clipped_minutes,
        "k_day": k,
        "mae_w": error.abs().mean(),
        "rmse_w": np.sqrt(error.pow(2).mean()),
        "true_clipped_kwh": true_loss,
        "estimated_clipped_kwh": estimate if scored else np.nan,
        "energy_error_kwh": estimate - true_loss if scored else np.nan,
        "energy_error_pct": 100 * (estimate - true_loss) / true_loss if scored else np.nan,
    }


def fake_group_scores(rows: pd.DataFrame) -> dict:
    """按分钟数合并功率误差，按日汇总能量误差，只比有方法结果的天。"""
    valid = rows.loc[rows["scored_minutes"].gt(0)]
    minutes = int(valid["scored_minutes"].sum())
    summary = {
        "qualified_days": len(rows),
        "scored_days": len(valid),
        "clipped_minutes": int(rows["clipped_minutes"].sum()),
        "scored_minutes": minutes,
    }
    if minutes == 0:
        return summary
    weights = valid["scored_minutes"]
    true_total = valid["true_clipped_kwh"].sum()
    return {
        **summary,
        "mae_w": np.average(valid["mae_w"], weights=weights),
        "rmse_w": np.sqrt(np.average(valid["rmse_w"].pow(2), weights=weights)),
        "true_clipped_kwh": true_total,
        "estimated_clipped_kwh": valid["estimated_clipped_kwh"].sum(),
        "energy_error_kwh": valid["energy_error_kwh"].mean(),
        "energy_error_pct": 100 * valid["energy_error_kwh"].sum() / true_total,
        "mean_abs_daily_energy_error_kwh": valid["energy_error_kwh"].abs().mean(),
    }


def evaluate_fake_curtailment(offgrid: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """输出逐日、离网总体和各时间划分的评分，并保留作图数据。"""
    daily_rows = []
    examples = {}
    for date, day in offgrid.groupby(offgrid.index.normalize()):
        fake = fake_curtailment_day(day)
        if fake is None:
            continue
        case, k = fake
        date_label = date.strftime("%Y-%m-%d")
        if np.isfinite(k) and case["clipped"].any():
            examples[date_label] = case
        for method in METHODS:
            daily_rows.append({
                "scope": "day", "split": day["split"].iloc[0], "date": date_label,
                "method": method, "qualified_days": 1,
                **fake_day_scores(case, method, k),
            })
    columns = [
        "scope", "split", "date", "method", "qualified_days", "scored_days",
        "clipped_minutes", "scored_minutes", "uncut_minutes_for_k", "k_day",
        "mae_w", "rmse_w", "true_clipped_kwh", "estimated_clipped_kwh",
        "energy_error_kwh", "energy_error_pct", "mean_abs_daily_energy_error_kwh",
    ]
    daily = pd.DataFrame(daily_rows, columns=columns)
    daily["scored_days"] = daily["scored_minutes"].gt(0).astype(int)
    summaries = []
    for split in ("all", *SPLIT_RANGES):
        subset = daily if split == "all" else daily.loc[daily["split"].eq(split)]
        for method in METHODS:
            summaries.append({
                "scope": "summary", "split": split, "method": method,
                **fake_group_scores(subset.loc[subset["method"].eq(method)]),
            })
    return pd.concat([pd.DataFrame(summaries), daily], ignore_index=True)[columns], examples


def save_plot(fig: plt.Figure, filename: str) -> None:
    fig.savefig(OUT_DIR / filename, dpi=150)
    plt.close(fig)


def plot_monthly_share(stats: pd.DataFrame) -> None:
    monthly = stats.loc[stats["month"].ne("all")]
    x = np.arange(len(monthly))
    fig, ax = plt.subplots(figsize=(11, 4.3), layout="constrained")
    ax.bar(x - 0.19, 100 * monthly["soc_full_share"], 0.38,
           label="SOC ≥ 95%", color="#0072b2")
    ax.bar(x + 0.19, 100 * monthly["soc_full_flat_share"], 0.38,
           label="SOC ≥ 95% and net charge < 50 W", color="#d55e00")
    regimes = monthly["regime"].to_numpy()
    for edge in np.flatnonzero(regimes[1:] != regimes[:-1]) + 1:
        ax.axvline(edge - 0.5, color="#333333", linestyle="--", linewidth=1)
    labels = [
        f"{month}\n{'Grid' if regime == 'grid' else 'Off-grid'}"
        for month, regime in zip(monthly["month"], regimes)
    ]
    ax.set(title="Suspected PV curtailment by month and operating mode",
           xlabel="Local month and operating mode",
           ylabel="Share of valid daylight minutes (%)", ylim=(0, 100))
    ax.set_xticks(x, labels)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right")
    save_plot(fig, "curtailment_share_by_month.png")


def plot_daily_energy(daily: pd.DataFrame) -> None:
    dates = pd.to_datetime(daily.index)
    fig, ax = plt.subplots(figsize=(12, 4.6), layout="constrained")
    ax.plot(dates, daily["actual_pv_kwh"], color="#222222", label="Measured PV energy")
    ax.plot(dates, daily["lost_clear_sky_kwh"], color="#d55e00",
            label="Estimated loss: clear-sky scenario")
    ax.plot(dates, daily["lost_daily_index_kwh"], color="#0072b2", linestyle="--",
            label="Estimated loss: retrospective daily index")
    for split in ("validation", "test"):
        start = pd.Timestamp(SPLIT_RANGES[split][0])
        ax.axvline(start, linestyle=":", color="#555555", linewidth=1)
        ax.text(start, 0.98, f" {split.title()} start", va="top",
                transform=ax.get_xaxis_transform())
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.set(title="Off-grid daily PV energy and estimated curtailment losses",
           xlabel="Local date (Asia/Shanghai, 2026)", ylabel="Energy (kWh/day)", ylim=(0, None))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.14), ncol=3)
    save_plot(fig, "lost_energy_daily.png")


def select_example_days(daily: pd.DataFrame) -> list[tuple[str, str]]:
    """从有 k 且有损失的日期依次选最大损失、最接近中位数、最低 k 三个不同的日子。"""
    loss = daily["lost_clear_sky_kwh"]
    ranked = daily.loc[daily["k_day"].notna() & loss.gt(0)].copy()
    ranked["distance_to_median"] = (loss - ranked["lost_clear_sky_kwh"].median()).abs()
    chosen = []
    for column, ascending, title in (
        ("lost_clear_sky_kwh", False, "Largest clear-sky loss"),
        ("distance_to_median", True, "Near-median clear-sky loss"),
        ("k_day", True, "Lowest daily index (cloudier proxy)"),
    ):
        if ranked.empty:
            break
        # 日期已排序，数值相同就选较早的日期，让每次画出同样的例子。
        date = ranked[column].sort_values(ascending=ascending, kind="stable").index[0]
        chosen.append((date, title))
        ranked = ranked.drop(index=date)
    return chosen


def local_hour(times: pd.DatetimeIndex) -> np.ndarray:
    return times.hour.to_numpy() + times.minute.to_numpy() / 60


def plot_example_days(offgrid: pd.DataFrame, daily: pd.DataFrame) -> None:
    chosen = select_example_days(daily)
    fig, axes = plt.subplots(max(1, len(chosen)), 1, figsize=(11, 8.3), sharex=True,
                             sharey=True, squeeze=False, layout="constrained")
    fig.suptitle("Off-grid example days: measured output and available PV estimates")
    if not chosen:
        axes[0, 0].text(0.5, 0.5, "No days with a daily index and estimated loss",
                        ha="center", transform=axes[0, 0].transAxes)
    for ax, (date, title) in zip(axes[:, 0], chosen):
        day = offgrid.loc[date]
        k = daily.at[date, "k_day"]
        hours = local_hour(day.index)
        envelope = day["envelope_w"].where(usable_sun(day))
        ax.plot(hours, day["pv1power"], label="Measured PV", color="#0072b2")
        ax.plot(hours, day["outsumw"], label="Load", color="#555555", linewidth=0.9)
        ax.plot(hours, envelope, label="Clear-sky scenario", color="#d55e00", linestyle="--")
        ax.plot(hours, k * envelope, label="Retrospective daily index", color="#009e73")
        ax.set(title=f"{date} · {title} · k = {k:.2f}", ylabel="Power (W)", ylim=(0, None))
        ax.grid(axis="y", alpha=0.25)
        soc_ax = ax.twinx()
        soc_line, = soc_ax.plot(hours, day["battsoc"], label="Battery SOC", color="#94509a",
                                linestyle=":", linewidth=1.3)
        soc_ax.set(ylabel="Battery SOC (%)", ylim=(0, 105))
        if ax is axes[0, 0]:
            ax.legend(handles=[*ax.lines, soc_line], loc="upper left", fontsize=8, ncol=2)
    axes[-1, 0].set(xlabel="Local time (h, Asia/Shanghai)", xlim=(5, 21),
                     xticks=range(6, 22, 2))
    save_plot(fig, "example_days.png")


def plot_fake_example(examples: dict) -> None:
    fig, ax = plt.subplots(figsize=(11, 4.9), layout="constrained")
    if not examples:
        ax.text(0.5, 0.5, "No eligible day with both estimates", ha="center",
                transform=ax.transAxes)
        ax.set_title("Simulated PV curtailment")
    else:
        # 选被截能量最接近中位数的日期，而不是选还原效果最好的日期。
        energy = pd.Series({
            date: lost_energy_kwh(case["pv1power"], case["observed_w"])
            for date, case in examples.items()
        })
        date = (energy - energy.median()).abs().idxmin()
        case = examples[date].asfreq("min")
        x = local_hour(case.index)
        clipped = case["clipped"].eq(True)
        ax.plot(x, case["pv1power"], label="True measured PV", color="#222222", linewidth=1.8)
        ax.plot(x, case["outsumw"], label="Virtual cap (load)", color="#94509a", linestyle=":")
        ax.plot(x, case["observed_w"], label="Capped observation", color="#0072b2")
        ax.plot(x, case["clear_sky"].where(clipped), label="Clear-sky reconstruction",
                color="#d55e00", linestyle="--", marker=".", markersize=1.5)
        ax.plot(x, case["daily_index"].where(clipped), label="Retrospective reconstruction",
                color="#009e73", marker=".", markersize=1.5)
        ax.set_title(f"Simulated PV curtailment · {date} · original SOC < 95%")
        ax.legend(loc="upper left", fontsize=8)
    ax.set(xlabel="Local time (h, Asia/Shanghai)", ylabel="Power (W)", ylim=(0, None))
    ax.grid(axis="y", alpha=0.25)
    save_plot(fig, "fake_curtailment_example.png")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    minutes = load_minutes()
    stats = summarize_curtailment(minutes)
    offgrid = minutes.loc[minutes["regime"].eq("offgrid") & minutes["split"].notna()].copy()
    a = fit_clear_sky_envelope(offgrid)
    offgrid["envelope_w"] = a * offgrid["ghi_clearsky"]
    daily = daily_lost_energy(offgrid)
    energy = energy_summary(daily)
    fake, fake_examples = evaluate_fake_curtailment(offgrid)

    clock_check = offgrid.between_time("08:00", "17:00", inclusive="left")
    clock_counts = curtailment_counts(clock_check)
    offgrid_counts = stats.loc[stats["regime"].eq("offgrid") & stats["month"].eq("all")].iloc[0]
    summary = {
        "a_w_per_w_m2": a,
        "offgrid_daylight": offgrid_counts.drop(labels=["regime", "month"]).to_dict(),
        "offgrid_08_to_17_check": {
            "minutes": len(clock_check),
            "soc_known_minutes": clock_counts["soc_full_known_minutes"],
            "soc_full_minutes": clock_counts["soc_full_curtailed_minutes"],
            "soc_full_share_of_known": clock_counts["soc_full_share"],
            "soc_full_share_of_all": clock_counts["soc_full_curtailed_minutes"] / len(clock_check),
        },
        "lost_energy": energy,
        "notes": {
            "daylight": "当地分钟标签的几何太阳高度角 > 5°，缺测不算作不限发。",
            "clear_sky": "晴空情景上界不是严格物理上界。a 只用离网训练集不限发白天拟合。",
            "daily_index": "k_day 可使用限发后同日的不限发分钟，是回顾性估计，不能用于预测。",
            "energy": "部分日期及缺测仅累计实测覆盖分钟，不补齐。占比使用有估计的同一批日期。",
            "fake": "10:00–14:00（不含 14:00）选日，再模拟当天原本不限发且 GHI ≥ 20 的白天。",
            "fake_errors": "仅给被截断分钟打分，能量损失取非负功率差。汇总行的能量误差为"
                           "日均有符号误差，百分比为总误差除以同批日期真实截断总能量。",
        },
    }
    stats.to_csv(OUT_DIR / "curtailment_stats.csv", index=False)
    daily.to_csv(OUT_DIR / "lost_energy_daily.csv")
    fake.to_csv(OUT_DIR / "fake_curtailment_eval.csv", index=False)
    (OUT_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    plot_monthly_share(stats)
    plot_daily_energy(daily)
    plot_example_days(offgrid, daily)
    plot_fake_example(fake_examples)

    print(f"离网白天限发占比：soc_full {offgrid_counts['soc_full_share']:.2%}，"
          f"soc_full_flat {offgrid_counts['soc_full_flat_share']:.2%}。")
    print(f"晴空包络 a = {a:.9f} W/(W/m²)，只用离网训练集拟合。")
    for method in METHODS:
        estimate = energy["all"][method]
        print(f"{method}：日均损失 {estimate['mean_lost_kwh_per_day']:.2f} kWh，"
              f"占估计可发量 {estimate['lost_fraction_of_actual_plus_lost']:.2%}"
              f"（{estimate['days_used']} 天）。")
    print(f"缺少 k_day：{energy['all']['days_missing_k']} 天，"
          f"k_day > 1：{energy['all']['days_k_gt_1']} 天。"
          "当日指数是事后回顾性估计，不能用于预测。")
    results = fake.loc[fake["scope"].eq("summary"),
                       ["split", "method", "qualified_days", "scored_days", "mae_w",
                        "energy_error_kwh", "energy_error_pct"]]
    print("假装限发验证（能量误差为日均值，百分比按截断总能量计算）：")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    print(f"已保存到 {OUT_DIR}")


if __name__ == "__main__":
    main()
