"""生成论文用的 4 张图（只读取已有结果文件和 1 分钟数据，不重新训练任何模型）。

运行：.venv/bin/python paper/make_figures.py
输出：paper/figures/*.pdf
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import config  # noqa: E402
import offgrid_curtailment as oc  # noqa: E402

RESULTS = config.RESULTS_DIR
OUT = ROOT / "paper" / "figures"
HORIZON_MIN = {1: 5, 3: 15, 6: 30, 12: 60}
WIDTH = 3.45  # IEEE 单栏宽度（英寸）

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "font.family": "serif", "axes.grid": True, "grid.alpha": 0.25,
})


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


def figure_example_day() -> None:
    """测试集中浪费能量（当日指数估计）为中位数的那一天。选日规则写死，不人工挑。"""
    daily = pd.read_csv(RESULTS / "offgrid_curtailment" / "lost_energy_daily.csv")
    test = daily[(daily["split"] == "test") & daily["lost_daily_index_kwh"].notna()]
    test = test.sort_values(["lost_daily_index_kwh", "date"]).reset_index(drop=True)
    row = test.iloc[(len(test) - 1) // 2]
    date, k = row["date"], row["k_day"]

    minutes = oc.load_minutes()
    a = oc.fit_clear_sky_envelope(minutes)
    day = minutes.loc[date]
    day = day.loc[day["is_day"]]
    hours = day.index.hour + day.index.minute / 60
    available = k * a * day["ghi_clearsky"]

    fig, ax = plt.subplots(figsize=(WIDTH, 2.1))
    curtailed = day["battsoc"].ge(oc.SOC_LIMIT).to_numpy()
    ax.fill_between(hours, 0, 1, where=curtailed, transform=ax.get_xaxis_transform(),
                    color="0.85", linewidth=0, label="SOC $\\geq$ 95%")
    ax.plot(hours, day["pv1power"].rolling(5, min_periods=1).mean(), color="#0072b2",
            linewidth=1, label="Measured PV")
    ax.plot(hours, day["outsumw"].rolling(5, min_periods=1).mean(), color="#d55e00",
            linewidth=0.8, label="Load")
    ax.plot(hours, available, "--", color="#009e73", linewidth=1,
            label=f"Est. available ($k_d$={k:.2f})")
    ax.set(xlabel="Local time (h)", ylabel="Power (W)", xlim=(hours.min(), hours.max()))
    ax2 = ax.twinx()
    ax2.plot(hours, day["battsoc"], color="0.3", linewidth=0.7, linestyle=":")
    ax2.set_ylabel("SOC (%)", color="0.3")
    ax2.set_ylim(0, 105)
    ax2.grid(False)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color="0.3", linewidth=0.7, linestyle=":"))
    labels.append("SOC (right axis)")
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.30))
    ax.set_title(f"Off-grid test day {date}: lost {row['lost_daily_index_kwh']:.1f} kWh "
                 f"(measured {row['actual_pv_kwh']:.1f} kWh)")
    save(fig, "fig1_example_day.pdf")


def skill_points(table: pd.DataFrame, subset: str) -> pd.DataFrame:
    rows = table[(table["split"] == "test") & (table["subset"] == subset)
                 & (table["model"] == "lightgbm")].sort_values("horizon")
    return rows


def figure_skill() -> None:
    """LightGBM 相对持续性的技能分数：1 号（离网夏季）与 2 号（并网、负载大）对比。"""
    inv1 = pd.read_csv(RESULTS / "bootstrap" / "skill_ci.csv")
    inv2 = pd.read_csv(RESULTS / "inverter2" / "skill_ci.csv")
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.0), sharey=True)
    styles = {"day_curtailed": ("#d55e00", "o", "Curtailed"),
              "day_free": ("#0072b2", "s", "Not curtailed"),
              "day": ("0.2", "^", "All daylight")}
    for ax, table, title in ((axes[0], inv1, "Sub. 1 (off-grid, Jun-Jul)"),
                             (axes[1], inv2, "Sub. 2 (grid, Mar)")):
        for offset, (subset, (color, marker, label)) in zip((-1.2, 0, 1.2), styles.items()):
            rows = skill_points(table, subset)
            x = rows["horizon"].map(HORIZON_MIN).to_numpy() + offset
            y = 100 * rows["skill_vs_persistence"].to_numpy()
            err = 100 * np.vstack([rows["skill_vs_persistence"] - rows["skill_vs_persistence_ci_low"],
                                   rows["skill_vs_persistence_ci_high"] - rows["skill_vs_persistence"]])
            ax.errorbar(x, y, yerr=err, color=color, marker=marker, markersize=3,
                        linewidth=0.8, capsize=1.5, label=label)
        ax.axhline(0, color="0.5", linewidth=0.6)
        ax.set(title=title, xlabel="Horizon (min)", xticks=list(HORIZON_MIN.values()))
    axes[0].set_ylabel("LightGBM skill vs. persistence (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.22))
    save(fig, "fig2_skill_decomposition.pdf")


def figure_censored() -> None:
    """截断输入 MAE（测试集，不限发目标，真值已知）。"""
    table = pd.read_csv(RESULTS / "curtailment_aware" / "censored_input_eval.csv")
    table = table[table["split"] == "test"]
    names = {"A_plain": "Plain $\\hat A$", "A_masked": "Masked lags",
             "cs_climatology": "Clear-sky climatology",
             "A_censor_aware": "Censoring-augmented $\\hat A_{cens}$"}
    colors = {"A_plain": "0.5", "A_masked": "#cc79a7", "cs_climatology": "#e69f00",
              "A_censor_aware": "#009e73"}
    fig, ax = plt.subplots(figsize=(WIDTH, 1.9))
    for name, label in names.items():
        rows = table[table["candidate"] == name].sort_values("horizon")
        ax.plot(rows["horizon"].map(HORIZON_MIN), rows["censored_mae_w"], marker="o",
                markersize=3, linewidth=1, color=colors[name], label=label)
    ordinary = table[table["candidate"] == "A_plain"].sort_values("horizon")
    ax.plot(ordinary["horizon"].map(HORIZON_MIN), ordinary["ordinary_mae_w"], ":",
            color="0.3", linewidth=1, label="Plain $\\hat A$, uncensored inputs")
    ax.set(xlabel="Horizon (min)", ylabel="MAE (W)", xticks=list(HORIZON_MIN.values()),
           ylim=(0, None))
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    save(fig, "fig3_censored_input.pdf")


def figure_scheduling() -> None:
    """测试集各策略的日均太阳能供给和电池供给。"""
    summary = pd.read_csv(RESULTS / "surplus_scheduling" / "summary.csv")
    rows = summary[(summary["scenario"] == "daily_index") & (summary["lambda"] == 1.0)
                   & (summary["split"] == "test")].set_index("policy")
    order = ["reactive", "structured_cens", "clearsky", "oracle"]
    labels = ["Reactive\n(750 W)", "Structured\n($\\hat A_{cens}$)", "Clear-sky\nheadroom", "Oracle"]
    rows = rows.loc[order]
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(WIDTH, 1.9))
    ax.bar(x - 0.18, rows["mean_solar_kwh"], 0.36, color="#e69f00", label="Surplus PV used")
    ax.bar(x + 0.18, rows["mean_battery_kwh"], 0.36, color="#56b4e9", label="Battery drawn")
    for xi, frac, solar in zip(x, rows["fraction_of_oracle_score"], rows["mean_solar_kwh"]):
        ax.text(xi - 0.18, solar + 0.1, f"{100 * frac:.0f}%", ha="center", fontsize=7)
    ax.set(xticks=x, xticklabels=labels, ylabel="Energy (kWh/day)",
           ylim=(0, rows["mean_solar_kwh"].max() * 1.15))
    ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.32))
    save(fig, "fig4_scheduling.pdf")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    figure_example_day()
    figure_skill()
    figure_censored()
    figure_scheduling()


if __name__ == "__main__":
    main()
