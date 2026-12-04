# Short-term PV Power Forecasting on the OpenCEM Dataset

> **中文简介**：本项目用 OpenCEM 开放数据集（深圳一个带储能的小型光伏系统），比较持续性模型、线性回归、LightGBM 和 GRU 在 5–60 分钟光伏功率预测上的表现。主要结论：在 15 分钟提前量上，最好的模型比"照抄当前值"（持续性模型）误差低约 16%，但**提升主要来自于学会了电池充满后的限发行为**；由天气主导的时段只改进 6–7%，说明纯时序方法看不到即将到来的云。详细过程见 [`PROGRESS.md`](PROGRESS.md)（中文）。

This project forecasts the **actual PV output** of a small off-grid PV + battery system 5–60 minutes ahead, using only its own past measurements. It compares four methods of increasing complexity under one fixed, leakage-checked evaluation protocol, and asks a simple question: *where does the improvement over a naive forecast actually come from?*

## Key results

Test set: 2026-06-21 to 2026-07-13 (23 days), **daytime only** (solar elevation > 5°). All models are scored on exactly the same samples. MAE in W, with **skill = 1 − MAE / MAE<sub>persistence</sub>** (positive = better than persistence). GRU is reported as the mean ± std over 5 random seeds.

| Horizon | Persistence | Ridge | LightGBM | GRU (5 seeds) |
|---|---|---|---|---|
| 5 min | 75.6 | 85.1 (−0.13) | **72.7 (+0.04)** | 73.4 ± 0.9 (+0.03) |
| **15 min** | 137.1 | 149.5 (−0.09) | **115.1 (+0.16)** | 119.6 ± 2.2 (+0.13) |
| 30 min | 194.4 | 194.7 (−0.00) | **142.5 (+0.27)** | 145.3 ± 1.3 (+0.25) |
| 60 min | 280.9 | 242.4 (+0.14) | 176.5 (+0.37) | **169.1 ± 4.1 (+0.40)** |

![Skill score by curtailment state](results/summary/skill_by_regime.png)

**What the numbers say**

1. **Persistence is hard to beat at short horizons.** At 5 minutes no model is meaningfully better. The advantage of learned models grows with the horizon, to about 40% at 60 minutes.
2. **Model structure matters more than model size.** A linear model given the same features as LightGBM is *worse* than persistence at 15 minutes. It cannot express multiplicative or threshold behaviour ("low sun → low power", "battery full → output flattens"). Trees can, and that is where the big jump comes from.
3. **LightGBM and GRU are close.** LightGBM is slightly but consistently better at 15–30 minutes: all 5 GRU seeds lose. GRU is better at 60 minutes: all 5 seeds win, by 7 W on average.
4. **Most of the gain comes from understanding the battery, not the weather.** Splitting the test set by battery state shows this (figure above):
   - **Curtailed** (SOC ≥ 95%): PV output is throttled to match the load. Here LightGBM cuts the 15-min error by 47%.
   - **Not curtailed**: output follows the weather. Here even the best models improve on persistence by only 6–7% at 15 minutes.

   Past power alone cannot see an approaching cloud. This sets a clear ceiling for pure time-series methods and is the motivation for adding sky images or weather data.

5. **The gains survive a stronger baseline.** Clear-sky ("smart") persistence scales y(t) by the ratio of clear-sky irradiance (pvlib Ineichen) at the target and issue times. On this system it is *not* stronger than plain persistence (daytime test MAE at 15 min: 138.3 vs 137.1 W). It helps at dawn and dusk, but it hurts when the battery is full, because curtailed output follows the load, not the sun. Measured against it, model skill is unchanged or slightly higher (LightGBM at 15 min: 0.161 → 0.168; GRU: 0.128 → 0.136). So the gain is not just "the model learned that the sun rises". In the weather-driven (not curtailed) subset, LightGBM's skill drops slightly, from 6.9% to 6.1%. Details are in `results/clearsky/`.
6. **Clear-sky-index features do not help at short horizons.** In a fixed-hyper-parameter A/B test on LightGBM, adding 17 clear-sky features (clear-sky index lags, their mean and std, smart persistence) made the pre-registered check (validation, daytime, 15 min) slightly *worse*: 177.0 → 181.3 W, better on only 5 of 20 days. At 60 minutes they help (test, not curtailed: −3.6%). Within 15 minutes the sun barely moves, so current power already carries the cloud information. We tested one explanation, that the mostly grid-connected training data teaches the model to distrust the clear-sky ratio, with a 2×2 experiment: features × training on all data vs off-grid only. It does not hold. Off-grid-only training leaves the degradation almost unchanged (+4.36 → +4.12 W). Details are in `results/clearsky_features/` and `results/clearsky_regime/`.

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
.venv/bin/python -m pytest tests -q         # alignment / leakage / reproducibility tests
```

## Repository layout

```
src/        data processing, features, models, evaluation (one script per step)
tests/      timestamp alignment, no-future-data, split and reproducibility tests
results/    figures (PNG) and metrics (CSV) for each step; results/summary/ has the final ones
PROGRESS.md full project log in Chinese: decisions, findings, pitfalls
```

## Limitations and next steps

- **One site and a short test period (23 days, summer, off-grid).** The off-grid training data covers only about 20 days. Seed repeats cover training randomness, but not sampling uncertainty over days. A day-level bootstrap is the next step for confidence intervals.
- The curtailment split uses SOC ≥ 95% at the target time as a proxy label. It is used for evaluation only, never as an input.
- Next directions:
  - an ensemble of LightGBM and GRU, since each wins in a different regime;
  - error analysis on ramp events;
  - multi-task forecasting (PV, battery, load);
  - adding the OpenCEM sky images to see the clouds that time series cannot.

## How this project was built

This is a learning project by an undergraduate electrical engineering student. Development used AI coding agents in a reviewed workflow:
- one agent wrote GitHub issues and reviewed every pull request, including independently recomputing the reported metrics;
- another agent implemented each task;
- the student made the design decisions and approved every merge.

The full history is in the repository's issues and pull requests.
