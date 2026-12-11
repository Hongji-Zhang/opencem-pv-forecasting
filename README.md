# Short-term PV Power Forecasting on the OpenCEM Dataset

> **中文简介**：本项目用 OpenCEM 开放数据集（深圳一个带储能的小型光伏系统），比较持续性模型、线性回归、LightGBM 和 GRU 在 5–60 分钟光伏功率预测上的表现。主要结论：在 15 分钟提前量上，最好的模型（LightGBM）比"照抄当前值"（持续性模型）误差低 16%（95% 置信区间 12–20%），但**提升主要来自于学会了电池充满后的限发行为**（限发时段低 47%）；由天气主导的时段只改进约 7%（95% 置信区间 2–12%），说明纯时序方法看不到即将到来的云。所有关键数字都给出了按天 bootstrap 的 95% 置信区间。详细过程见 [`PROGRESS.md`](PROGRESS.md)（中文）。
>
> **第二阶段（限发感知预测，论文初稿见 [`paper/main.pdf`](paper/main.pdf)）**：
> - 离网后，白天约 37% 的时间电池是满的，回顾性估计约 44% 的可发光伏被浪费；用"忠实模拟"验证，总量误差约 −15%。
> - 结构化预测（可发功率 × 限发概率）的精度与 LightGBM 相差 0–4%。
> - 截断增强训练把截断输入下的误差降低 49%，但在真实限发时仍会因"非随机缺失"系统性低估。
> - 在灵活负载调度案例中，基于物理的晴空余量能吃掉事后最优 79% 的多余光伏。
> - 在负载更大、限发更少（14%）的 2 号子系统上，15 分钟技能分数只有 7%。

This project forecasts the **actual PV output** of a small off-grid PV + battery system 5–60 minutes ahead, using only its own past measurements. It compares four methods of increasing complexity under one fixed, leakage-checked evaluation protocol, and asks a simple question: *where does the improvement over a naive forecast actually come from?*

## Phase 2: curtailment-aware forecasting (paper draft)

The draft paper is [`paper/main.pdf`](paper/main.pdf) (5 pages, IEEE format). Its source and number-by-number provenance are in [`paper/README.md`](paper/README.md). Main findings:
- **Curtailment is large.** After the site went off-grid, the battery was full during 37% of daylight minutes. A retrospective clear-sky estimate puts the wasted PV at about 44% of the available energy. A *faithful* censoring simulation shows this total is about 15% too low.
- **Structured forecasting.** The forecast is decomposed into available power × curtailment probability (AUC 0.999). It stays within 0–4% of LightGBM's MAE and also exposes the hidden available power.
- **Censoring-augmented training** halves the available-power error when the recent history is censored (328 W vs 637 W). During real curtailment, however, it still underestimates the available power about threefold. The censoring is *missing-not-at-random*: the battery fills on sunny days.
- **Flexible-load case study.** A physics-based clear-sky headroom captures 79% of the oracle surplus. A reactive policy captures 54% and the learned structured policy 51%, but the structured policy draws far less from the battery.
- **Contrast system.** Subsystem 2 has a larger load and is curtailed only 14% of the time. There, the 15-min skill falls to 7% and is zero when the battery is not full.

Scripts: `src/offgrid_curtailment.py`, `src/curtailment_aware.py`, `src/surplus_scheduling.py`, `src/inverter2_check.py`, `paper/make_figures.py`. The plan, its pre-registered success criteria and every deviation from it are recorded in [`docs/paper_plan.md`](docs/paper_plan.md).

## Key results (phase 1)

Test set: 2026-06-21 to 2026-07-13 (23 days), **daytime only** (solar elevation > 5°). All models are scored on exactly the same samples. MAE in W, with **skill = 1 − MAE / MAE<sub>persistence</sub>** (positive = better than persistence). GRU is reported as the mean ± std over 5 random seeds.

Brackets give the **95% confidence interval of the skill**, from a paired day-level bootstrap (2,000 resamples of the 23 test days; see [Uncertainty](#uncertainty)).

| Horizon | Persistence | Ridge | LightGBM | GRU (5 seeds) |
|---|---|---|---|---|
| 5 min | 75.6 | 85.1 · −12.5% [−17.6, −8.7] | **72.7 · +3.9% [+0.9, +6.8]** | 73.4 ± 0.9 · +2.9% [+1.0, +4.7] |
| **15 min** | 137.1 | 149.5 · −9.1% [−15.3, −4.2] | **115.1 · +16.1% [+11.6, +20.2]** | 119.6 ± 2.2 · +12.8% [+8.1, +16.8] |
| 30 min | 194.4 | 194.7 · −0.2% [−7.2, +5.4] | 142.5 · +26.7% [+21.0, +31.5] | 145.3 ± 1.3 · +25.3% [+17.7, +31.9] |
| 60 min | 280.9 | 242.4 · +13.7% [+6.0, +19.2] | 176.5 · +37.1% [+30.8, +42.9] | 169.1 ± 4.1 · +39.8% [+30.3, +48.7] |

![Skill score by curtailment state](results/summary/skill_by_regime.png)

**What the numbers say**

1. **Persistence is hard to beat at short horizons.** At 5 minutes the best models are only about 3–4% better. The advantage of learned models grows with the horizon, to about 40% at 60 minutes.
2. **Model structure matters more than model size.** A linear model given the same features as LightGBM is *worse* than persistence at 15 minutes. It cannot express multiplicative or threshold behaviour ("low sun → low power", "battery full → output flattens"). Trees can, and that is where the big jump comes from.
3. **LightGBM and GRU are close.** At 15 minutes LightGBM is better by 4.5 W (95% CI 1.1–7.8 W). At 30 and 60 minutes the difference cannot be resolved: at 60 minutes GRU is ahead by 7.4 W on average, but the CI is −6.1 to +19.9 W. All 5 GRU seeds lose at 15 minutes and win at 60 minutes, but that only shows the ranking is stable across training runs, not across different test days.
4. **Most of the gain comes from understanding the battery, not the weather.** Splitting the test set by battery state shows this (figure above):
   - **Curtailed** (SOC ≥ 95%): PV output is throttled to match the load. Here LightGBM cuts the 15-min error by 47% (95% CI 41–53%).
   - **Not curtailed**: output follows the weather. Here even the best models improve on persistence by only about 7% at 15 minutes (LightGBM 6.9%, 95% CI 1.6–11.8%).

   Past power alone cannot see an approaching cloud. This sets a clear ceiling for pure time-series methods and is the motivation for adding sky images or weather data.

5. **The gains survive a stronger baseline.** Clear-sky ("smart") persistence scales y(t) by the ratio of clear-sky irradiance (pvlib Ineichen) at the target and issue times. On this system it is *not* stronger than plain persistence (daytime test MAE at 15 min: 138.3 vs 137.1 W; difference CI −0.8 to +3.0 W; at 60 min it is significantly worse, +9.4 W, CI +1.6 to +17.2 W). It helps at dawn and dusk, but it hurts when the battery is full, because curtailed output follows the load, not the sun. Measured against it, model skill is unchanged or slightly higher (LightGBM at 15 min: 0.161 → 0.168, 95% CI 0.124–0.208; GRU: 0.128 → 0.136). So the gain is not just "the model learned that the sun rises". In the weather-driven (not curtailed) subset, LightGBM's skill drops slightly, from 6.9% to 6.1%. Details are in `results/clearsky/`.
6. **Clear-sky-index features do not help at short horizons.** In a fixed-hyper-parameter A/B test on LightGBM, adding 17 clear-sky features (clear-sky index lags, their mean and std, smart persistence) made the pre-registered check (validation, daytime, 15 min) slightly *worse*: 177.0 → 181.3 W, better on only 5 of 20 days. At 60 minutes they help (test, not curtailed: −12.0 W, 95% CI −25.7 to −0.2 W). Within 15 minutes the sun barely moves, so current power already carries the cloud information. We tested one explanation, that the mostly grid-connected training data teaches the model to distrust the clear-sky ratio, with a 2×2 experiment: features × training on all data vs off-grid only. It does not hold. Off-grid-only training leaves the degradation almost unchanged (+4.36 → +4.12 W; the difference, −0.24 W, has a 95% CI of −4.0 to +3.4 W). Details are in `results/clearsky_features/` and `results/clearsky_regime/`.

## Uncertainty

The test set has only 23 days, so every headline number comes with a 95% confidence interval from a **paired, day-level bootstrap** (`src/bootstrap.py`):
- whole days are resampled with replacement, 2,000 times (seed 0, percentile intervals, fixed in advance);
- days are the unit because errors within a day are strongly correlated; resampling single 5-min samples would give falsely narrow intervals;
- all models are scored on the same resampled days, so model differences are paired;
- for GRU, each resample averages the MAE of the 5 seeds.

![Skill with 95% CI](results/bootstrap/skill_ci_test.png)

Full tables are in `results/bootstrap/`; `key_claims.csv` lists every number quoted above. Two caveats apply. With only 20–23 days, percentile intervals tend to be somewhat too narrow. They also describe only the variation over similar summer, off-grid days, not over other seasons or sites.

## Data

- **OpenCEM v1.0.0** ([Zenodo, DOI 10.5281/zenodo.21436223](https://zenodo.org/records/21436223)). Only the SQLite database is used (4.4 GB uncompressed); the sky images are not used.
- **Inverter 1**, target `pv1power` (W). Timestamps are converted from UTC to Asia/Shanghai. Raw sampling is irregular (median 12.6 s), so the data is resampled to 1 min and then 5 min. A 5-min value is kept only if at least 4 of its minutes are valid; gaps are **not** filled.
- Period used: 2025-12-01 to 2026-07-13. Earlier months have large outages.

### Two things about this system that shape everything

- **PV curtailment.** `pv1power` is the power the system *used*, not what the sun could provide. When the battery is nearly full (SOC ≥ ~95%), PV output drops to roughly the household load. ([analysis](results/curtailment/))
- **A regime change on 2026-05-12 18:23.** Before this date the system was **grid-connected**: the grid recharged the battery every night, so PV was curtailed almost all day. After it, the system ran **off-grid**. The validation and test sets are entirely off-grid, while 88% of daytime training samples are grid-connected. All results are therefore reported per regime and per curtailment state.

## Task and evaluation protocol

| Item | Setting |
|---|---|
| Target | 5-min mean PV power, labelled at the interval end |
| Horizons | 1, 3, 6, 12 steps (5, 15, 30, 60 min); **15 min is the main one** |
| Split (by target time, no shuffling) | train 2025-12-01 → 05-31 · validation 06-01 → 06-20 · test 06-21 → 07-13 |
| Daytime | solar elevation > 5° at the target time (pvlib; depends only on time and location, never on power) |
| Reference | persistence: ŷ(t+h) = y(t) |
| Metrics | MAE and RMSE for all hours and for daytime, plus grid/off-grid and curtailed/not-curtailed subsets |

**Leakage controls.**
- Features use only data available at the forecast time t.
- Scalers are fit on training rows only.
- Hyper-parameters and early stopping use the validation set only, and the test set is scored once.
- Lag features are built by timestamp, not by row, so gaps cannot silently shift a lag.
- Results were independently recomputed by a second implementation at every step.
- A label-shuffling test on LightGBM confirms the model fails when the target is randomised (test MAE 313 W vs 136 W for persistence).

## Methods

| Model | Input | Notes |
|---|---|---|
| Persistence | y(t) | the baseline every model must beat |
| Ridge | 21 hand-made features: power lags over the past hour, same time yesterday, solar elevation now and at the target, time of day, SOC, load, battery power, grid flag | trained on off-grid data only (picked on validation) |
| LightGBM | same 21 features | L1 loss, all training data, 31 leaves; early stopping on validation |
| GRU | raw 3-hour sequence of 8 channels, plus 4 known-at-target values | 1 layer, 32 hidden units, L1 loss, CPU; 5 seeds |

Two findings from model selection:
- **L1 loss beat L2** in all 8 paired LightGBM configurations. The metric is MAE, so optimising MAE directly helps.
- **Training-set choice depends on the model.** Ridge did better trained on the small off-grid subset, which matches the test distribution. Tree and sequence models did better with all data, because they can separate the two regimes internally.

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
# put the OpenCEM SQLite file at data/raw/opencem-v1.0.0/data/opencem-v1.0.0.sqlite
# (or set OPENCEM_DB=/path/to/opencem-v1.0.0.sqlite)

.venv/bin/python src/resample_system.py     # raw → 1-min system data
.venv/bin/python src/dataset.py             # 1-min → 5-min modelling dataset with splits
.venv/bin/python src/baseline.py            # persistence + same-time-yesterday
.venv/bin/python src/linear_model.py        # Ridge
.venv/bin/python src/lightgbm_model.py      # LightGBM (~20 s)
.venv/bin/python src/rnn_model.py           # GRU/LSTM search + 5 seeds (~10 min on an M2 CPU)
.venv/bin/python src/summarize_results.py   # final table and figure
.venv/bin/python src/smart_persistence.py    # clear-sky persistence baseline (reads saved predictions)
.venv/bin/python src/lightgbm_clearsky.py    # A/B: LightGBM with vs without clear-sky features (~1 min)
.venv/bin/python src/clearsky_regime_check.py # 2x2 check: clear-sky features x training regime (~1 min)
.venv/bin/python src/bootstrap_claims.py     # day-level bootstrap 95% CIs (~2 min)
.venv/bin/python src/offgrid_curtailment.py  # phase 2: curtailment diagnosis + faithful censoring simulation
.venv/bin/python src/curtailment_aware.py   # phase 2: structured + censoring-augmented forecasters (~1 min)
.venv/bin/python src/surplus_scheduling.py  # phase 2: flexible-load case study
.venv/bin/python src/inverter2_check.py     # phase 2: subsystem-2 contrast
.venv/bin/python paper/make_figures.py      # paper figures; then: cd paper && tectonic main.tex
.venv/bin/python -m pytest tests -q         # alignment / leakage / reproducibility tests
```

## Repository layout

```
src/        data processing, features, models, evaluation (one script per step)
tests/      timestamp alignment, no-future-data, split and reproducibility tests
results/    figures (PNG) and metrics (CSV) for each step; results/summary/ has the final ones
paper/      draft paper (LaTeX, figures, number provenance)
docs/       research survey and paper plan (pre-registered criteria, deviations)
PROGRESS.md full project log in Chinese: decisions, findings, pitfalls
```

## Limitations and next steps

- **One site and a short test period (23 days, summer, off-grid).** The off-grid training data covers only about 20 days. The bootstrap intervals cover sampling over similar days, not other seasons. A rolling-origin evaluation would need more off-grid data than this release contains.
- Hyper-parameters were tuned at 15 minutes only and reused at the other horizons. Some research choices (for example trying L1 loss) were informed by earlier test results, so a new evaluation period would be needed for a fully clean claim.
- The curtailment split uses SOC ≥ 95% at the target time as a proxy label. It is used for evaluation only, never as an input.
- Next directions:
  - an ensemble of LightGBM and GRU (their errors differ by horizon);
  - error analysis on ramp events;
  - multi-task forecasting (PV, battery, load);
  - adding the OpenCEM sky images to see the clouds that time series cannot.

## How this project was built

This is a learning project by an undergraduate electrical engineering student. Development used AI coding agents in a reviewed workflow:
- one agent wrote GitHub issues and reviewed every pull request, including independently recomputing the reported metrics;
- another agent implemented each task;
- the student made the design decisions and approved every merge.

The full history is in the repository's issues and pull requests.
