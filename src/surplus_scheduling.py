"""用离网白天的数据回放最多 1 kW 的灵活负载调度。

运行：.venv/bin/python src/surplus_scheduling.py
时间戳 t 是目标区间 [t−5 分钟, t) 的结束时间，h=1 在 t−5 分钟决策。
S 是用事后当日指数估出来的多余功率，不是真值。除事后上界 oracle 外，
S 只用于记账、不参与运行决策。回放不模拟新增负载对后续 SOC 或限发的影响。
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.dates import DateFormatter, HourLocator
from matplotlib.figure import Figure

if __package__:
    from . import config, dataset, offgrid_curtailment
    from .bootstrap import summarize
else:
    import config
    import dataset
    import offgrid_curtailment
    from bootstrap import summarize

OUT_DIR = config.RESULTS_DIR / "surplus_scheduling"
PREDICTIONS_PATH = config.PROCESSED_DIR / "curtailment_aware_predictions.parquet"
HORIZON = 1
MAX_LOAD_W = 1000
SOC_LIMIT = offgrid_curtailment.SOC_LIMIT
W_TO_KWH = dataset.INTERVAL / pd.Timedelta(hours=1) / 1000
SPLITS = ("validation", "test")
GAMMAS = (0.25, 0.5, 0.75, 1.0)
CANDIDATES = {
    "none": (None,),
    "reactive": (250, 500, 750, 1000),
    "clearsky": GAMMAS,
    "structured_v1": GAMMAS,
    "structured_cens": GAMMAS,
    "oracle": (None,),
}
SURPLUS_COLUMNS = {
    "daily_index": "s_main",
    "daily_index_x0.85": "s_low",
    "daily_index_div0.85": "s_high",
    "clear_sky_upper": "s_clear",
}
MAIN_PENALTY = 1.0
SENSITIVITY_PENALTIES = (0.5, 1.0, 2.0)
BOOTSTRAP_REPEATS = 2000
BOOTSTRAP_SEED = 0
STRUCTURED_AVAILABLE_COLUMNS = {"structured_v1": "a_hat", "structured_cens": "a_hat_cens"}
POLICY_LABELS = {"structured_v1": "Structured v1", "structured_cens": "Structured cens"}
CI_PAIRS = (
    ("structured_v1", "reactive"), ("structured_v1", "clearsky"),
    ("structured_cens", "reactive"), ("structured_cens", "clearsky"),
    ("reactive", "none"),
)
METRICS = ["solar_kwh", "battery_kwh", "score_kwh"]


def decision_inputs(data: pd.DataFrame, target_times: pd.DatetimeIndex) -> pd.DataFrame:
    """用精确的 t−5 分钟时间戳取已知读数，避免断档时拿错相邻行。"""
    origin_times = target_times - HORIZON * dataset.INTERVAL
    state = data[["battsoc", "outsumw"]].reindex(origin_times)
    return state.set_axis(target_times).rename(columns={"battsoc": "soc_0", "outsumw": "load_0"})


def available_power_5min() -> pd.DataFrame:
    """复用 PR #25 的训练晴空包络和事后 k_day，先估分钟值再按区间结束聚合。"""
    minutes = offgrid_curtailment.load_minutes()
    offgrid = minutes.loc[minutes["regime"].eq("offgrid") & minutes["split"].notna()].copy()
    a = offgrid_curtailment.fit_clear_sky_envelope(offgrid)
    offgrid["envelope_w"] = a * offgrid["ghi_clearsky"]
    heldout = offgrid.loc[offgrid["split"].isin(SPLITS)]
    daily = offgrid_curtailment.daily_lost_energy(heldout)
    # 同一天后面的实测也可能进入 k_day，所以只把它交给记账，不给策略用。
    k_day = pd.Series(heldout.index.strftime("%Y-%m-%d"), index=heldout.index).map(daily["k_day"])
    estimates = pd.DataFrame({
        "available_w": k_day * heldout["envelope_w"],
        "clearsky_available": heldout["envelope_w"],
    })
    windows = estimates.resample(dataset.INTERVAL, closed="left", label="right")
    return windows.mean().where(windows.count() >= dataset.MIN_VALID_MINUTES)


def add_surplus(frame: pd.DataFrame) -> pd.DataFrame:
    """用目标区间的 SOC 标记限发。系数只乘可发功率，不乘最后的余量。"""
    curtailed = frame["battsoc"].ge(SOC_LIMIT)
    estimated_power = {
        "s_main": frame["available_w"],
        "s_low": 0.85 * frame["available_w"],
        "s_high": frame["available_w"] / 0.85,
        "s_clear": frame["clearsky_available"],
    }
    surplus = {
        column: (power - frame["pv1power"]).clip(lower=0).where(curtailed, 0.0)
        for column, power in estimated_power.items()
    }
    return frame.assign(**surplus)


def summarize_test_available(frame: pd.DataFrame) -> pd.DataFrame:
    """按真实状态汇总白天 h=1 的可发功率，再在相同区间对照事后估计。"""
    test = frame.loc[frame["split"].eq("test") & np.isfinite(frame["a_hat_cens"])]
    soc = test["battsoc"]
    rows = []
    for state, mask in (("curtailed", soc.ge(SOC_LIMIT)), ("free", soc.lt(SOC_LIMIT))):
        group = test.loc[mask]
        # PR #25 的当日指数是事后参考，不是真值，不放进策略的输入。
        paired = group.loc[np.isfinite(group["available_w"])]
        rows.append({
            "split": "test", "horizon": HORIZON, "curtailment": state,
            "n_predictions": len(group),
            "a_hat_median_w": group["a_hat"].median(),
            "a_hat_cens_median_w": group["a_hat_cens"].median(),
            "n_paired": len(paired),
            "a_hat_cens_paired_median_w": paired["a_hat_cens"].median(),
            "pr25_available_paired_median_w": paired["available_w"].median(),
        })
    return pd.DataFrame(rows)


def load_case() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """按目标时刻对齐已有预测和记账数据，每个策略使用同一批有效区间。"""
    data = pd.read_parquet(dataset.DATASET_PATH).tz_convert(config.TIMEZONE).sort_index()
    predictions = pd.read_parquet(PREDICTIONS_PATH)
    prediction_columns = ["a_hat", "c_hat", "p_hat"]
    forecasts = predictions.loc[predictions["horizon"].eq(HORIZON)].set_index("target_time")
    if "a_hat_cens" not in forecasts:
        raise ValueError("预测文件缺少 a_hat_cens，请先运行 .venv/bin/python src/curtailment_aware.py")
    forecasts = forecasts[prediction_columns + ["a_hat_cens"]].tz_convert(config.TIMEZONE)
    scope = data["regime"].eq("offgrid") & data["split"].isin(SPLITS) & data["is_day"]
    targets = data.loc[scope, ["split", "pv1power", "battsoc"]]
    frame = targets.join(decision_inputs(data, targets.index)).join(forecasts, validate="one_to_one")
    frame = add_surplus(frame.join(available_power_5min(), validate="one_to_one"))
    # 先检查所有有效预测，不让调度记账的筛选条件悄悄改变中位数的样本。
    available_check = summarize_test_available(frame)
    # 先按 v1 的规则筛选，再核对新策略也能用这些区间，避免因缺值悄悄换一批样本。
    required = ["pv1power", "battsoc", "soc_0", "load_0", "clearsky_available",
                *prediction_columns, *SURPLUS_COLUMNS.values()]
    valid = np.isfinite(frame[required]).all(axis=1)
    frame = frame.loc[valid]
    if not np.isfinite(frame["a_hat_cens"]).all():
        raise ValueError("原有 v1 回放区间缺少 a_hat_cens，无法在同一批样本上比较")
    return frame, targets.groupby("split").size(), available_check


def policy_power(
    frame: pd.DataFrame, policy: str, parameter: float | None = None,
    surplus_column: str = "s_main",
) -> np.ndarray:
    """返回各区间的新增负载，只有 oracle 可以使用事后的 S。"""
    if policy == "none":
        return np.zeros(len(frame))
    if policy == "oracle":
        return np.minimum(frame[surplus_column].to_numpy(), MAX_LOAD_W)
    if policy == "reactive":
        return np.where(frame["soc_0"].ge(SOC_LIMIT), parameter, 0.0)
    if policy == "clearsky":
        surplus_w = frame["clearsky_available"] - frame["load_0"]
        return np.where(frame["soc_0"].ge(SOC_LIMIT), np.clip(parameter * surplus_w, 0, MAX_LOAD_W), 0.0)
    if policy in STRUCTURED_AVAILABLE_COLUMNS:
        available = frame[STRUCTURED_AVAILABLE_COLUMNS[policy]]
        surplus_w = (available - frame["c_hat"]).clip(lower=0)
        return (parameter * frame["p_hat"] * surplus_w).clip(0, MAX_LOAD_W).to_numpy()
    raise ValueError(f"未知策略：{policy}")


def energy_account(load_w, surplus_w, penalty: float = MAIN_PENALTY) -> tuple[np.ndarray, ...]:
    """逐区间先用多余光伏，补不够的部分由电池供给，统一换算成 kWh。"""
    solar = np.minimum(load_w, surplus_w) * W_TO_KWH
    battery = np.maximum(0, np.subtract(load_w, surplus_w)) * W_TO_KWH
    return solar, battery, solar - penalty * battery


def select_parameters(frame: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """只看主情景的验证集总得分。分数相同时取更小的功率或系数。"""
    validation = frame.loc[frame["split"].eq("validation")]
    if validation.empty:
        raise ValueError("没有可用于选参的白天验证集区间")

    chosen = {}
    rows = []
    for policy, candidates in CANDIDATES.items():
        scores = []
        for parameter in candidates:
            load_w = policy_power(validation, policy, parameter)
            _, _, score = energy_account(load_w, validation["s_main"].to_numpy())
            scores.append(float(score.sum()))
        best = int(np.argmax(scores))
        chosen[policy] = candidates[best]
        for i, (parameter, score) in enumerate(zip(candidates, scores)):
            rows.append({"policy": policy, "parameter": parameter, "validation_total_score_kwh": score,
                         "selected": i == best})
    return chosen, pd.DataFrame(rows)


def score_daily(
    frame: pd.DataFrame, powers: dict[str, np.ndarray], surplus_column: str, penalty: float,
) -> pd.DataFrame:
    """同一情景里先按区间记账，再对当地每天加总。"""
    day = (frame.index - dataset.INTERVAL).strftime("%Y-%m-%d")
    surplus_w = frame[surplus_column].to_numpy()
    results = []
    for policy, load_w in powers.items():
        solar, battery, score = energy_account(load_w, surplus_w, penalty)
        intervals = pd.DataFrame({
            "split": frame["split"].to_numpy(), "day": day, "policy": policy,
            "solar_kwh": solar, "battery_kwh": battery, "score_kwh": score, "n_intervals": 1,
        })
        results.append(intervals.groupby(["split", "day", "policy"], as_index=False).sum())
    return pd.concat(results, ignore_index=True).sort_values(["split", "day", "policy"], ignore_index=True)


def check_accounting(daily: pd.DataFrame) -> None:
    """每个余量定义和电池惩罚下都检查理论上界及关机策略。"""
    if not daily.loc[daily["policy"].eq("oracle"), "battery_kwh"].eq(0).all():
        raise ValueError("oracle 不应消耗电池")
    if not daily.loc[daily["policy"].eq("none"), "score_kwh"].eq(0).all():
        raise ValueError("none 的得分应该为 0")
    scores = daily.pivot(index=["split", "day"], columns="policy", values="score_kwh")
    if scores.sub(scores["oracle"], axis=0).gt(1e-12).any().any():
        raise ValueError("策略得分不应超过同一情景的 oracle")


def summarize_daily(daily: pd.DataFrame, scenario: str, penalty: float) -> pd.DataFrame:
    """把逐日总量等权平均，占比的分母是同一划分、同一情景的 oracle。"""
    means = daily.groupby(["split", "policy"])[METRICS].mean().add_prefix("mean_")
    means["n_days"] = daily.groupby(["split", "policy"]).size()
    means["n_intervals"] = daily.groupby(["split", "policy"])["n_intervals"].sum()
    means = means.reset_index()
    oracle_score = means.loc[means["policy"].eq("oracle")].set_index("split")["mean_score_kwh"]
    denominator = means["split"].map(oracle_score).replace(0, np.nan)
    means["fraction_of_oracle_score"] = means["mean_score_kwh"] / denominator
    means.insert(0, "scenario", scenario)
    means.insert(1, "lambda", penalty)
    return means


def bootstrap_daily_mean(values: np.ndarray) -> tuple[float, float, float]:
    """整天有放回重抽、天等权，用 bootstrap.py 的分位数法求 95% CI。"""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    days = rng.integers(len(values), size=(BOOTSTRAP_REPEATS, len(values)))
    interval = summarize(values.mean(), values[days].mean(axis=1))
    return interval.estimate, interval.ci_low, interval.ci_high


def test_score_intervals(daily: pd.DataFrame) -> pd.DataFrame:
    """同一天先配对相减，再重抽这些整天的得分差。"""
    test = daily.loc[daily["split"].eq("test")]
    scores = test.pivot(index="day", columns="policy", values="score_kwh").sort_index()
    rows = []
    for a, b in CI_PAIRS:
        estimate, low, high = bootstrap_daily_mean((scores[a] - scores[b]).to_numpy())
        rows.append({"split": "test", "lambda": MAIN_PENALTY, "comparison": f"{a} - {b}",
                     "estimate_kwh_per_day": estimate, "ci_low_kwh_per_day": low,
                     "ci_high_kwh_per_day": high, "n_days": len(scores),
                     "bootstrap_repeats": BOOTSTRAP_REPEATS, "bootstrap_seed": BOOTSTRAP_SEED})
    return pd.DataFrame(rows)


def success_criteria(ci: pd.DataFrame) -> dict:
    """每版都要求两个对照的 95% CI 下界严格大于 0，分开记录是否探索性。"""
    intervals = ci.set_index("comparison")
    policies = {}
    for policy in STRUCTURED_AVAILABLE_COLUMNS:
        comparisons = {}
        for comparator in ("reactive", "clearsky"):
            name = f"{policy} - {comparator}"
            lower = float(intervals.loc[name, "ci_low_kwh_per_day"])
            comparisons[name] = {"ci_low_kwh_per_day": lower, "passed": lower > 0}
        policies[policy] = {
            "comparisons": comparisons,
            "passed": all(row["passed"] for row in comparisons.values()),
            "exploratory": policy == "structured_cens",
        }
    policies["structured_cens"]["note"] = "第 2、3 轮的修改是在看到前一轮测试集结果之后提出的，属于探索性结果。"
    return {
        "split": "test", "scenario": "daily_index", "lambda": MAIN_PENALTY,
        "rule": "Both paired 95% CI lower bounds must be strictly greater than 0 kWh/day.",
        "policies": policies,
    }


def evaluate(frame: pd.DataFrame, selected: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """固定验证集选出的策略，记账时才更换 S 和 λ。oracle 随 S 更新上界。"""
    powers = {policy: policy_power(frame, policy, parameter) for policy, parameter in selected.items()}
    daily = score_daily(frame, powers, "s_main", MAIN_PENALTY)
    check_accounting(daily)
    summaries = [summarize_daily(daily, "daily_index", MAIN_PENALTY)]
    for scenario, column in SURPLUS_COLUMNS.items():
        if column == "s_main":
            continue
        scenario_powers = {**powers, "oracle": policy_power(frame, "oracle", surplus_column=column)}
        for penalty in SENSITIVITY_PENALTIES:
            sensitivity = score_daily(frame, scenario_powers, column, penalty)
            check_accounting(sensitivity)
            summaries.append(summarize_daily(sensitivity, scenario, penalty))
    return daily, pd.concat(summaries, ignore_index=True), powers


def plot_policy_comparison(daily: pd.DataFrame, output_path: Path) -> None:
    """画测试集日均供电量及按天 bootstrap 的 95% 区间。"""
    policies = list(CANDIDATES)
    test = daily.loc[daily["split"] == "test"]
    solar = test.pivot(index="day", columns="policy", values="solar_kwh")[policies]
    battery = test.pivot(index="day", columns="policy", values="battery_kwh")[policies]

    n_days = len(solar)
    positions = np.arange(len(policies))
    bar_width = 0.33

    fig = Figure(figsize=(9.2, 4.6), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.axhline(
        solar["oracle"].mean(),
        color="#526176",
        linestyle="--",
        linewidth=1.1,
        label="Oracle solar mean",
    )
    for values, offset, color, label in [
        (solar, -bar_width / 2, "#007D78", "Solar supply"),
        (battery, bar_width / 2, "#C05E2E", "Battery supply"),
    ]:
        means, low, high = np.asarray([
            bootstrap_daily_mean(values[policy].to_numpy()) for policy in policies
        ]).T
        ax.bar(positions + offset, means, bar_width, color=color, label=label, zorder=3)
        ax.errorbar(
            positions + offset, means,
            yerr=np.maximum([means - low, high - means], 0),
            fmt="none", ecolor="#24344A", capsize=3, elinewidth=1, zorder=4,
        )

    ax.set_ylim(bottom=0, top=ax.get_ylim()[1] * 1.12)
    ax.set_xticks(positions, [POLICY_LABELS.get(policy, policy.capitalize()) for policy in policies])
    ax.set_xlabel("Scheduling policy")
    ax.set_ylabel("Mean daily energy (kWh/day)")
    ax.set_title(f"Test-set energy supply by policy (95% CI, {n_days} days)")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, ncols=3, loc="upper left")
    fig.savefig(output_path, dpi=160)


def plot_example_day(
    frame: pd.DataFrame, daily: pd.DataFrame, powers: dict[str, np.ndarray], output_path: Path
) -> str:
    """沿用 v1 选的示例日，在同一天画两版策略并返回日期。"""
    test = daily.loc[daily["split"] == "test"]
    scores = test.pivot(index="day", columns="policy", values="score_kwh").sort_index()
    delta = scores["structured_v1"] - scores["reactive"]
    distance = (delta - delta.median()).abs()
    # 天数为偶数时，中间两天到中位数可等距，取时间较早的那天。
    day = distance.index[np.isclose(distance, distance.min(), rtol=0, atol=1e-12)][0]

    mask = ((frame["split"] == "test") & ((frame.index - dataset.INTERVAL).strftime("%Y-%m-%d") == day)).to_numpy()
    policies = ["reactive", "clearsky", "structured_v1", "structured_cens"]
    traces = frame.loc[mask, ["s_main", "battsoc"]].copy()
    for policy in policies:
        traces[policy] = powers[policy][mask]

    # 不把缺失时段两端连成一条线。功率按区间结束标签向左画。
    traces = traces.sort_index().asfreq(dataset.INTERVAL)
    start = traces.index[0] - dataset.INTERVAL
    power_trace = traces.drop(columns="battsoc")
    power_trace = pd.concat([power_trace.iloc[[0]].set_axis([start]), power_trace])

    fig = Figure(figsize=(9.2, 6.1), layout="constrained")
    FigureCanvasAgg(fig)
    power_ax, soc_ax = fig.subplots(2, 1, sharex=True, height_ratios=[2.2, 1])
    power_ax.step(
        power_trace.index, power_trace["s_main"], where="pre",
        color="#24344A", linewidth=2.2, label="Estimated surplus",
    )
    for policy, color, style in [
        ("reactive", "#C05E2E", "--"),
        ("clearsky", "#7762A6", ":"),
        ("structured_v1", "#526176", "-."),
        ("structured_cens", "#007D78", "-"),
    ]:
        power_ax.step(
            power_trace.index, power_trace[policy], where="pre",
            linewidth=1.6, color=color, linestyle=style, label=POLICY_LABELS.get(policy, policy.capitalize()),
        )
    power_ax.set_ylabel("Power (W)")
    power_ax.set_ylim(bottom=0)
    power_ax.set_title(f"Median-gap test day: {day} (v1 − reactive: {delta.loc[day]:+.2f} kWh)")
    power_ax.legend(frameon=False, ncols=2, loc="upper left")
    power_ax.grid(alpha=0.2)

    soc_ax.plot(traces.index, traces["battsoc"], color="#526176", linewidth=1.7)
    soc_ax.axhline(SOC_LIMIT, color="#C05E2E", linestyle="--", linewidth=1, label=f"{SOC_LIMIT}% threshold")
    soc_ax.set_ylim(bottom=0, top=104)
    soc_ax.set_ylabel("Battery SOC (%)")
    soc_ax.set_xlabel(f"Local time ({config.TIMEZONE})")
    soc_ax.xaxis.set_major_locator(HourLocator(tz=traces.index.tz))
    soc_ax.xaxis.set_major_formatter(DateFormatter("%H:%M", tz=traces.index.tz))
    soc_ax.legend(frameon=False, loc="lower right")
    soc_ax.grid(alpha=0.2)
    fig.savefig(output_path, dpi=160)
    return str(day)


def main() -> None:
    if not PREDICTIONS_PATH.exists():
        if __package__:
            from .curtailment_aware import main as generate_predictions
        else:
            from curtailment_aware import main as generate_predictions
        generate_predictions()

    frame, possible, available_check = load_case()
    for split in SPLITS:
        subset = frame.loc[frame["split"].eq(split)]
        n_days = subset.index.normalize().nunique()
        if not n_days:
            raise ValueError(f"{split} 没有共同的有效白天区间")
        print(f"{split}: {len(subset):,}/{possible[split]:,} 个白天区间，{n_days} 天。")

    selected, selection = select_parameters(frame)
    daily, summary, powers = evaluate(frame, selected)
    ci = test_score_intervals(daily)
    criteria = success_criteria(ci)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, table in (
        ("selection", selection), ("daily", daily), ("summary", summary), ("ci", ci),
        ("available_power_check", available_check),
    ):
        table.to_csv(OUT_DIR / f"{name}.csv", index=False, float_format="%.9f")
    (OUT_DIR / "success_criteria.json").write_text(
        json.dumps(criteria, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    plot_policy_comparison(daily, OUT_DIR / "policy_comparison.png")
    example_day = plot_example_day(frame, daily, powers, OUT_DIR / "example_day.png")
    print(f"验证集参数：{selected}")
    print("测试集白天 h=1 可发功率中位数对照（W，PR #25 为事后估计）：")
    print(available_check.to_string(index=False))
    for policy, result in criteria["policies"].items():
        print(f"{policy}：{'通过' if result['passed'] else '未通过'}。")
    print(f"示例日：{example_day}。")
    print(f"已保存到 {OUT_DIR.relative_to(config.ROOT)}。")


if __name__ == "__main__":
    main()
