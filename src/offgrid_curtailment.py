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
WINDOW_DESIGNS = ("window_cap", "window_faithful")
FAKE_DESIGNS = ("allday_cap", *WINDOW_DESIGNS)
WINDOW_END_MINUTE = 16 * 60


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


def offgrid_training_minutes(minutes: pd.DataFrame) -> pd.DataFrame:
    """两个需要拟合的量共用同一段离网训练数据。"""
    start, end = (pd.Timestamp(date, tz=config.TIMEZONE) for date in SPLIT_RANGES["train"])
    grid_off = pd.Timestamp(config.GRID_OFF_TIME, tz=config.TIMEZONE)
    return minutes.loc[(minutes.index >= max(start, grid_off)) & (minutes.index < end)]


def fit_clear_sky_envelope(minutes: pd.DataFrame) -> float:
    """只用离网训练集、SOC < 95% 且 GHI ≥ 20 的白天分钟拟合比例 a。"""
    train = offgrid_training_minutes(minutes)
    valid = usable_sun(train) & train["battsoc"].lt(SOC_LIMIT) & train["pv1power"].notna()
    pairs = train.loc[valid]
    a = (pairs["pv1power"] / pairs["ghi_clearsky"]).quantile(0.95)
    if not np.isfinite(a) or a <= 0:
        raise ValueError("离网训练集没有足够的有效数据拟合正值晴空包络")
    return float(a)


def minutes_since_midnight(times: pd.DatetimeIndex) -> np.ndarray:
    """把当地时刻换成距午夜的分钟数。"""
    return times.hour.to_numpy() * 60 + times.minute.to_numpy()


def get_train_window_start_minute(minutes: pd.DataFrame) -> float:
    """每个离网训练限发日只取首个白天 SOC ≥ 95% 的分钟，再求时刻中位数。"""
    train = offgrid_training_minutes(minutes)
    curtailed = train.loc[train["is_day"] & train["battsoc"].ge(SOC_LIMIT)]
    if curtailed.empty:
        raise ValueError("离网训练集没有白天限发分钟，无法计算虚拟限发开始时刻")
    first = curtailed.index.to_series().groupby(curtailed.index.normalize()).min()
    # 偶数天的中位数可能落在两个分钟标签之间，保留半分钟，不提前截断。
    return float(np.median(minutes_since_midnight(pd.DatetimeIndex(first))))


def format_local_minute(minute: float) -> str:
    hours, seconds = divmod(round(minute * 60), 3600)
    minutes, seconds = divmod(seconds, 60)
    clock = f"{hours:02d}:{minutes:02d}"
    return f"{clock}:{seconds:02d}" if seconds else clock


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


def fake_curtailment_day(
    day: pd.DataFrame, design: str = "allday_cap", *, window_start_minute: float | None = None
) -> tuple[pd.DataFrame, float] | None:
    """用连续不限发的窗口筛日，再按设计决定哪些分钟可以截断。"""
    if design == "allday_cap":
        start, end = 10 * 60, 14 * 60
    elif design in WINDOW_DESIGNS:
        if window_start_minute is None or window_start_minute >= WINDOW_END_MINUTE:
            raise ValueError(f"{design} 需要早于 16:00 的虚拟限发开始时刻")
        start, end = window_start_minute, WINDOW_END_MINUTE
    else:
        raise ValueError(f"未知的假装限发设计：{design}")
    if day.empty:
        return None

    local_minutes = minutes_since_midnight(day.index)
    in_window = pd.Series((local_minutes >= start) & (local_minutes < end), index=day.index)
    window = day.loc[in_window]
    midnight = day.index[0].normalize()
    expected = pd.date_range(midnight + pd.Timedelta(minutes=int(np.ceil(start))),
                             midnight + pd.Timedelta(minutes=end), freq="min", inclusive="left")
    if not len(expected) or not window.index.equals(expected):
        return None
    if window[["pv1power", "battsoc", "outsumw"]].isna().any().any():
        return None
    if not window["battsoc"].lt(SOC_LIMIT).all():
        return None
    if design == "allday_cap" and not window["is_day"].all():
        return None

    valid = usable_sun(day) & day["battsoc"].lt(SOC_LIMIT) & day["pv1power"].notna()
    valid_for_k = valid & day["envelope_w"].gt(0)
    if design == "allday_cap":
        # 旧设计要求模拟的每分钟都有负载。10:00–14:00 只用于筛日。
        cap_active = valid & day["envelope_w"].notna() & day["outsumw"].notna()
        valid_for_k &= cap_active
    else:
        # 窗口外不用负载就知道未截断，上午有光时的不限发读数也能用来估 k。
        cap_active = in_window
    case = day.loc[cap_active | valid_for_k, ["pv1power", "outsumw", "envelope_w"]].copy()
    cap = case["outsumw"].where(cap_active.loc[case.index], np.inf)
    case["observed_w"], case["clipped"] = clip_pv(case["pv1power"], cap)
    # 真实限发按 SOC 标记，不知道哪些分钟真的损失了电量。整窗设计模拟这种情况。
    case["marked_curtailed"] = (
        in_window.loc[case.index] if design == "window_faithful" else case["clipped"]
    )
    case["used_for_k"] = valid_for_k.loc[case.index] & ~case["marked_curtailed"]
    uncut = case.loc[case["used_for_k"]]
    k = daily_clear_sky_index(uncut["observed_w"], uncut["envelope_w"])
    case["clear_sky"] = case["envelope_w"]
    case["daily_index"] = k * case["envelope_w"]
    if design == "window_faithful":
        # 还原功率 = 已发功率 + 非负的估计损失，所以不会低于观测值。
        for method in METHODS:
            case[method] = case[method].clip(lower=case["observed_w"])
    return case, k


def fake_day_scores(case: pd.DataFrame, method: str, k: float) -> dict:
    """在标为限发的分钟比较功率和损失，另记实际被截断的分钟数。"""
    marked = case.loc[case["marked_curtailed"]]
    scored = marked[method].notna().sum()
    error = marked[method] - marked["pv1power"]
    true_loss = lost_energy_kwh(marked["pv1power"], marked["observed_w"])
    estimate = lost_energy_kwh(marked[method], marked["observed_w"])
    return {
        "marked_minutes": len(marked),
        "clipped_minutes": int(marked["clipped"].sum()),
        "scored_minutes": int(scored),
        "uncut_minutes_for_k": int(case["used_for_k"].sum()),
        "k_day": k,
        "mae_w": error.abs().mean(),
        "rmse_w": np.sqrt(error.pow(2).mean()),
        "true_clipped_kwh": true_loss,
        "estimated_clipped_kwh": estimate if scored else np.nan,
        "energy_error_kwh": estimate - true_loss if scored else np.nan,
        "energy_error_pct": 100 * (estimate - true_loss) / true_loss if scored and true_loss > 0 else np.nan,
    }


def fake_group_scores(rows: pd.DataFrame) -> dict:
    """按分钟数合并功率误差，按日汇总能量误差，只比有方法结果的天。"""
    valid = rows.loc[rows["scored_minutes"].gt(0)]
    minutes = int(valid["scored_minutes"].sum())
    summary = {
        "qualified_days": len(rows),
        "scored_days": len(valid),
        "marked_minutes": int(rows["marked_minutes"].sum()),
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
        "energy_error_pct": 100 * valid["energy_error_kwh"].sum() / true_total if true_total > 0 else None,
        "mean_abs_daily_energy_error_kwh": valid["energy_error_kwh"].abs().mean(),
    }


def evaluate_fake_curtailment(
    offgrid: pd.DataFrame, window_start_minute: float
) -> tuple[pd.DataFrame, dict, dict]:
    """分设计输出逐日和汇总评分，只保留整窗设计的作图数据。"""
    daily_rows = []
    examples = {}
    for date, day in offgrid.groupby(offgrid.index.normalize()):
        date_label = date.strftime("%Y-%m-%d")
        for design in FAKE_DESIGNS:
            fake = fake_curtailment_day(day, design, window_start_minute=window_start_minute)
            if fake is None:
                continue
            case, k = fake
            if design == "window_faithful" and np.isfinite(k):
                examples[date_label] = case
            for method in METHODS:
                daily_rows.append({
                    "scope": "day", "design": design, "split": day["split"].iloc[0],
                    "date": date_label, "method": method, "qualified_days": 1,
                    **fake_day_scores(case, method, k),
                })
    columns = [
        "scope", "design", "split", "date", "method", "qualified_days", "scored_days",
        "marked_minutes", "clipped_minutes", "scored_minutes", "uncut_minutes_for_k", "k_day",
        "mae_w", "rmse_w", "true_clipped_kwh", "estimated_clipped_kwh",
        "energy_error_kwh", "energy_error_pct", "mean_abs_daily_energy_error_kwh",
    ]
    daily = pd.DataFrame(daily_rows, columns=columns)
    daily["scored_days"] = daily["scored_minutes"].gt(0).astype(int)
    summary_rows = []
    summary_by_design = {}
    for design in FAKE_DESIGNS:
        design_rows = daily.loc[daily["design"].eq(design)]
        summary_by_design[design] = {}
        for split in ("all", *SPLIT_RANGES):
            subset = design_rows if split == "all" else design_rows.loc[design_rows["split"].eq(split)]
            summary_by_design[design][split] = {}
            for method in METHODS:
                scores = fake_group_scores(subset.loc[subset["method"].eq(method)])
                summary_by_design[design][split][method] = scores
                summary_rows.append({"scope": "summary", "design": design, "split": split,
                                     "method": method, **scores})
    table = pd.concat([pd.DataFrame(summary_rows), daily], ignore_index=True)[columns]
    return table, summary_by_design, examples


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


def plot_fake_example(examples: dict, window_start_minute: float) -> None:
    fig, ax = plt.subplots(figsize=(11, 4.9), layout="constrained")
    title = "Simulated PV curtailment (window_faithful)"
    if not examples:
        ax.text(0.5, 0.5, "No eligible day with both estimates", ha="center",
                transform=ax.transAxes)
        ax.set_title(title)
    else:
        # 选被截能量最接近中位数的日期，而不是选还原效果最好的日期。
        energy = pd.Series({
            date: lost_energy_kwh(case["pv1power"], case["observed_w"])
            for date, case in examples.items()
        })
        date = (energy - energy.median()).abs().idxmin()
        case = examples[date].asfreq("min")
        x = local_hour(case.index)
        marked = case["marked_curtailed"].eq(True)
        start_hour = window_start_minute / 60
        end_hour = WINDOW_END_MINUTE / 60
        window_label = (f"Marked window {format_local_minute(window_start_minute)}–"
                        f"{format_local_minute(WINDOW_END_MINUTE)}")
        ax.axvspan(start_hour, end_hour, color="#94509a", alpha=0.08, label=window_label)
        ax.plot(x, case["pv1power"], label="True measured PV", color="#222222", linewidth=1.8)
        ax.plot(x, case["outsumw"].where(marked),
                label="Virtual cap (load)", color="#94509a", linestyle=":")
        ax.plot(x, case["observed_w"], label="Simulated observation", color="#0072b2")
        ax.plot(x, case["clear_sky"].where(marked), label="Clear-sky reconstruction",
                color="#d55e00", linestyle="--", marker=".", markersize=1.5)
        ax.plot(x, case["daily_index"].where(marked), label="Retrospective reconstruction",
                color="#009e73", marker=".", markersize=1.5)
        ax.set_title(f"{title} · {date}")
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
    window_start_minute = get_train_window_start_minute(offgrid)
    t0_local = format_local_minute(window_start_minute)
    offgrid["envelope_w"] = a * offgrid["ghi_clearsky"]
    daily = daily_lost_energy(offgrid)
    energy = energy_summary(daily)
    fake, fake_scores, fake_examples = evaluate_fake_curtailment(offgrid, window_start_minute)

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
        "fake_curtailment": {
            "allday_cap": {"by_split": fake_scores["allday_cap"]},
            **{
                design: {
                    "t0_local": t0_local,
                    "end_local": format_local_minute(WINDOW_END_MINUTE),
                    "timezone": config.TIMEZONE,
                    "by_split": fake_scores[design],
                }
                for design in WINDOW_DESIGNS
            },
        },
        "notes": {
            "daylight": "当地分钟标签的几何太阳高度角 > 5°，缺测不算作不限发。",
            "clear_sky": "晴空情景上界不是严格物理上界。a 只用离网训练集不限发白天拟合。",
            "daily_index": "k_day 可使用限发后同日的不限发分钟，是回顾性估计，不能用于预测。",
            "energy": "部分日期及缺测仅累计实测覆盖分钟，不补齐。占比使用有估计的同一批日期。",
            "allday_cap": "10:00–14:00（不含 14:00）选日，再模拟当天原本不限发且 GHI ≥ 20 的有效白天。",
            "window_cap": "t0 是各离网训练限发日首个白天 SOC ≥ 95% 的当地时刻中位数。"
                          "仅在 [t0, 16:00) 负载封顶，窗口内实测必须完整且 SOC < 95%。"
                          "用全天未截断、SOC < 95%、GHI ≥ 20 的有效白天光伏估 k_day。",
            "window_faithful": "沿用 window_cap 的封顶与选日，但整窗标为限发，只用窗外的"
                               "SOC < 95%、GHI ≥ 20 的有效白天光伏估 k_day。"
                               "还原功率为观测加非负估计损失，在整窗评估。",
            "fake_errors": "旧设计仅给实际截断的分钟打分，整窗设计给窗口内所有分钟打分。"
                           "损失取非负功率差。汇总报告日均有符号误差、日均绝对误差，"
                           "以及总误差除以同批日期真实截断总能量的百分比。",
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
    plot_fake_example(fake_examples, window_start_minute)

    print(f"离网白天限发占比：soc_full {offgrid_counts['soc_full_share']:.2%}，"
          f"soc_full_flat {offgrid_counts['soc_full_flat_share']:.2%}。")
    print(f"晴空包络 a = {a:.9f} W/(W/m²)，只用离网训练集拟合。")
    print(f"虚拟限发开始时刻 t0 = {t0_local}（{config.TIMEZONE}，只用离网训练集计算）。")
    for method in METHODS:
        estimate = energy["all"][method]
        print(f"{method}：日均损失 {estimate['mean_lost_kwh_per_day']:.2f} kWh，"
              f"占估计可发量 {estimate['lost_fraction_of_actual_plus_lost']:.2%}"
              f"（{estimate['days_used']} 天）。")
    print(f"缺少 k_day：{energy['all']['days_missing_k']} 天，"
          f"k_day > 1：{energy['all']['days_k_gt_1']} 天。"
          "当日指数是事后回顾性估计，不能用于预测。")
    results = fake.loc[fake["scope"].eq("summary"),
                       ["design", "split", "method", "qualified_days", "scored_days", "mae_w",
                        "rmse_w", "energy_error_kwh", "energy_error_pct",
                        "mean_abs_daily_energy_error_kwh"]]
    print("假装限发验证（能量误差和绝对误差为日均值，百分比按截断总能量计算）：")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    print(f"已保存到 {OUT_DIR}")


if __name__ == "__main__":
    main()
