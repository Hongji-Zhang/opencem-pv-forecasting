# Clean-room replication audit

**Overall verdict.** The paper’s measured-data results are trustworthy to the reported scale. The raw data reproduce the curtailment patterns and clear-sky coefficient. Plausible but unstated rules recover the printed energy estimates and bring persistence and subsystem 1’s overall LightGBM skill very close. The main forecast finding holds across the runs I tested: LightGBM improves much more when the battery is full. Two narrower claims of a gain above zero depend on how the model is trained. The wasted energy and oracle score are estimates against a reconstructed surplus, not direct measurements.

[Saved Markdown report](sandbox:/private/tmp/claude-501/s/267216396104/scratchpad/audit/replication_report.md) · [Rebuilt five-minute dataset](sandbox:/private/tmp/claude-501/s/267216396104/scratchpad/audit/audit_five_minute.parquet)

## Results

The table shows the primary, text-first replication. Relative difference is `(replication − paper) / |paper|` for the point estimate. **Match** means agreement at printed precision, **close** means a small gap in the units that matter, and **mismatch** means the statistical conclusion changes. Brackets show 95% paired day-bootstrap intervals.

| Quantity | Paper value | Replication | Relative difference | Verdict |
|---|---:|---:|---:|---|
| 1 · Subsystem 1 off-grid daylight curtailed | 36.9% | 36.8457% | −0.15% | close |
| 1 · Subsystem 1 grid-connected daylight curtailed | 71.3% | 71.3010% | +0.0014% | match |
| 1 · Off-grid curtailed mean PV | 122 W | 122.18 W | +0.15% | match |
| 1 · Off-grid curtailed mean load | 153 W | 153.04 W | +0.03% | match |
| 1 · Off-grid uncurtailed mean PV | 626 W | 626.32 W | +0.05% | match |
| 2 · Clear-sky coefficient *a* | 2.98 | 2.980155 | +0.005% | match |
| 2 · Retrospective loss, daily mean | 4.10 kWh/day | 4.0066 kWh/day | −2.28% | close |
| 2 · Retrospective loss, share | 43.5% | 43.4050% | −0.22% | close |
| 2 · Clear-sky upper estimate, daily mean | 7.86 kWh/day | 7.8548 kWh/day | −0.07% | close |
| 2 · Clear-sky upper estimate, share | 60.1% | 60.0572% | −0.07% | match |
| 3 · Faithful window start | 11:18 | 11:18 | 0% | match |
| 3 · Faithful validation days | 20 | 20 | 0% | match |
| 3 · Faithful total-energy error | −15% | −15.9540% | −6.36% | close |
| 3 · Faithful mean absolute daily error | 1.6 kWh | 1.6350 kWh | +2.19% | match |
| 4 · Persistence daylight MAE, 5 min | 75.6 W | 74.4565 W | −1.51% | close |
| 4 · Persistence daylight MAE, 15 min | 137.1 W | 135.1325 W | −1.44% | close |
| 4 · Persistence daylight MAE, 30 min | 194.4 W | 191.9499 W | −1.26% | close |
| 4 · Persistence daylight MAE, 60 min | 280.9 W | 277.5369 W | −1.20% | close |
| 5 · Subsystem 2 daylight curtailed, Dec–Mar | 29% | 28.9216% | −0.27% | match |
| 5 · Subsystem 1 daylight curtailed, Dec–Mar | 77% | 76.9806% | −0.03% | match |
| 5 · Subsystem 2 daylight curtailed, March | 14% | 14.5256% | +3.75% | close |
| 6 · Flexible-load oracle, 23 days | 4.46 kWh/day | 4.5385 kWh/day | +1.76% | close |
| 7 · Subsystem 1, 15-min skill, all daylight | 16.1% [11.6, 20.2] | 13.64% [9.01, 17.72] | −15.26% | close |
| 7 · Subsystem 1, curtailed | 47.0% [40.8, 53.0] | 48.39% [43.65, 53.66] | +2.96% | close |
| 7 · Subsystem 1, not curtailed | 6.9% [1.6, 11.8] | 3.11% [−2.60, 7.69] | −54.97% | mismatch |
| 8 · Subsystem 2, March 15-min skill, all daylight | 7.1% [1.0, 12.6] | 4.37% [−1.72, 9.44] | −38.42% | mismatch |
| 8 · Subsystem 2, curtailed | 22.9% | 18.81% [10.19, 25.30] | −17.86% | close |
| 8 · Subsystem 2, not curtailed | −0.3% [−6.3, 4.7] | −2.41% [−8.79, 3.14] | −704.37% | close |

The last relative difference is large because the paper value is near zero. The gap is 2.11 percentage points, and both intervals include zero. The paper gives no comparator for off-grid uncurtailed load, which I measured at **187.69 W**. Subsystem 2’s March share is **14.41%** if counted in five-minute daylight bins instead of daylight minutes, which rounds to the reported 14%.

The rebuilt dataset has **98,652 valid five-minute bins**. Train, validation, and test counts are **52,181 / 5,140 / 6,492** for subsystem 1 and **21,885 / 4,029 / 8,925** for subsystem 2. The primary 15-minute comparisons use 3,390 and 4,157 daylight bins, respectively. The paper does not publish counts to compare.

## What explains the gaps

- **Energy and simulation.** A sensitivity run used clear-sky irradiance above 20 W/m² when fitting the envelope and the daily weather ratio. It also used all recorded off-grid PV in the energy fractions and omitted the May 12 partial day from the retrospective daily mean because it had no estimable ratio. That run gave **4.0957 kWh/day (43.5411%)** and an upper estimate of **7.8593 kWh/day (60.0598%)**, all matching at printed precision. The same irradiance floor recovered Figure 1’s June 23 ratio and loss, and gave faithful validation errors of **−15.13%** and **1.630 kWh/day**. Agreement across those checks points to omitted implementation details, but does not establish what the authors ran.
- **Persistence and overall subsystem 1 skill.** Requiring a complete three-hour PV history, as the GRU comparison suggests, gives persistence MAEs of **75.68 / 137.29 / 194.88 / 281.39 W**. Checking daylight at the target bin end reduces the largest gap to **0.26 W**. The paper’s skill split also implies that curtailed bins contribute 22.94% of persistence absolute error. The three-hour sample gives 22.95%, versus 23.27% with endpoints only. Training and evaluating LightGBM on that sample gives **16.12% [11.26, 20.65]** overall, **53.73%** curtailed, and **4.92%** not curtailed. Applying the rule only at test time leaves overall skill at 13.66%, so the near-match is not explained by filtering test rows alone.
- **Both mismatches are best diagnosed as ambiguities in the description.** The primary confidence intervals cross zero for **subsystem 1 when not curtailed** and **subsystem 2 overall in March**. The published intervals do not. Training on daylight only, while keeping the original test sample, changes those results to **6.51% [1.69, 10.99]** and **6.70% [0.02, 12.32]**, respectively. Both are close to the paper, but the curtailed skill changes too. No single audited run reproduced every split. I found no demonstrated arithmetic error.
- **Oracle.** The paper does not say which power is subtracted from retrospective available power. Subtracting measured PV gives **4.5385 kWh/day**. Subtracting native load gives **4.4751 kWh/day**, just **0.34%** above the paper. Both use a 1 kW cap per bin and no battery draw.

## Replication choices and feedback for the authors

1. **Raw channels and valid bins.** I used `pv1power`, `battsoc`, `outw_a`, and `battchgpower`. I converted fractional UTC timestamps to Asia/Shanghai, used left-labeled one-minute means, then equally weighted the observed minutes in each five-minute mean. Each field needed at least four valid minutes. I did not fill gaps or compress the clock. Date ranges are inclusive and the switch is applied to minute labels. Specify the channels, null rules, and timestamp conventions.
2. **Daylight and curtailment.** I used geometric elevation at the bin label. Descriptive shares use minutes with known PV and SOC. Forecast scores use target-bin daylight and mean target-bin SOC ≥95%. Apparent elevation, bin-end geometry, and five-minute rather than one-minute counts can change rounding. Publish the geometry convention and denominators.
3. **Clear-sky loss.** I used Ineichen global horizontal irradiance with pvlib defaults, including its 82 m site altitude and tabulated turbidity. The primary fit and daily median ratio use uncurtailed daylight without an extra irradiance floor. I integrated positive estimated deficits against measured PV during full daylight minutes, divided daily totals by the 63 represented off-grid dates, and divided pooled loss by loss plus measured daylight PV. Specify the irradiance guard, missing daily ratios, partial-day handling, and fraction denominator.
4. **Artificial curtailment.** I took the median first full daylight minute across 13 off-grid training dates with a detected onset, including the switch date. I required all 282 minutes in `[11:18, 16:00)`, leaving 20 of 22 dates with no observed daylight fullness. I capped PV at load inside the window, excluded the entire window from the daily fit, and compared recovered loss with the known amount clipped. Total error weights by clipped energy, while daily MAE weights dates equally. Publish the eligible dates, window endpoints, and completeness rule.
5. **Forecast samples and features.** Primary persistence needs valid issue and target bins. The tabular model uses the same endpoints and allows missing lag values. I used 12 PV lags including the issue bin, prior-day PV at the issue clock time, linear minutes since midnight, issue and target elevation, and issue-bin SOC, load, and battery power. The operating-mode flag is evaluated at the issue bin’s end, when its mean is known. I used no pre-study history or prediction clipping. Specify feature alignment and whether all methods share the GRU’s complete-history requirement.
6. **Training and bootstrap.** I trained on all hours with the stated L1 configuration and early-stopped on daylight validation MAE. I used LightGBM 4.7.0, 50 rounds of patience, a 2,000-tree cap, seed 20261211, and no validation refit. For each of 2,000 paired draws, I sampled local target dates with replacement and recomputed skill from pooled absolute errors. Days with no subgroup rows contributed zero errors to that subgroup. Both methods and all subgroups shared the draws. I used seed 20261211 and percentile limits. Publish training-hour eligibility, stopping settings, and bootstrap pooling rules.
7. **Scheduling.** I averaged the retrospective available-power curve into valid five-minute bins and set surplus to zero outside full daylight bins. The oracle uses the lesser of the positive surplus and 1 kW, without a workload quota or battery feedback, averaged across all 23 test dates. Publish the surplus equation, aggregation order, and eligible-bin mask.

## Exact file access record

The only pre-existing audit inputs were the five files below. Every database connection used `sqlite3.connect("file:<path>?mode=ro", uri=True)`. No author code, results, or processed data were read or listed.

```text
/private/tmp/claude-501/s/267216396104/scratchpad/audit/main.pdf
/private/tmp/claude-501/s/267216396104/scratchpad/audit/main.tex
/private/tmp/claude-501/s/267216396104/scratchpad/audit/column_dictionary.csv
/private/tmp/claude-501/s/267216396104/scratchpad/audit/schema.sql
/Users/zj/Desktop/时序预测/data/raw/opencem-v1.0.0/data/opencem-v1.0.0.sqlite
```

Named runtime files were the supplied interpreter, the PDF text extractor, and the installed pvlib data tables. Routine package imports did not load author modules.

```text
/Users/zj/Desktop/时序预测/.venv/bin/python
/opt/homebrew/bin/pdftotext
/Users/zj/Desktop/时序预测/.venv/lib/python3.13/site-packages/pvlib/data/Altitude.h5
/Users/zj/Desktop/时序预测/.venv/lib/python3.13/site-packages/pvlib/data/LinkeTurbidities.h5
```

Files created or opened as part of this audit, rather than used as pre-existing inputs:

```text
/private/tmp/claude-501/s/267216396104/scratchpad/audit/dataset_audit.py
/private/tmp/claude-501/s/267216396104/scratchpad/audit/dataset_results.json
/private/tmp/claude-501/s/267216396104/scratchpad/audit/audit_five_minute.parquet
/private/tmp/claude-501/s/267216396104/scratchpad/audit/energy_audit.py
/private/tmp/claude-501/s/267216396104/scratchpad/audit/energy_audit.json
/private/tmp/claude-501/s/267216396104/scratchpad/audit/energy_exploration.txt
/private/tmp/claude-501/s/267216396104/scratchpad/audit/oracle_audit.py
/private/tmp/claude-501/s/267216396104/scratchpad/audit/oracle_audit.txt
/private/tmp/claude-501/s/267216396104/scratchpad/audit/model_audit.py
/private/tmp/claude-501/s/267216396104/scratchpad/audit/model_audit_results.json
/private/tmp/claude-501/s/267216396104/scratchpad/audit/replication_report.md
```