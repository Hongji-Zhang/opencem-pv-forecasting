"""OpenCEM independent energy audit. Run with the supplied Python interpreter."""

from contextlib import closing
import json
import sqlite3

import numpy as np
import pandas as pd
from pvlib.location import Location

DB = "/Users/zj/Desktop/时序预测/data/raw/opencem-v1.0.0/data/opencem-v1.0.0.sqlite"
TZ = "Asia/Shanghai"
START = pd.Timestamp("2025-12-01", tz=TZ)
SWITCH = pd.Timestamp("2026-05-12 18:23:26", tz=TZ)
TRAIN_END = pd.Timestamp("2026-06-01", tz=TZ)
END = pd.Timestamp("2026-07-14", tz=TZ)


def read_minutes():
    sql = """
        SELECT read_ts, pv1power, battsoc, outw_a, outsumw
        FROM analog_measurements
        WHERE inverter = 1 AND read_ts >= ? AND read_ts < ?
        ORDER BY read_ts
    """
    with closing(sqlite3.connect(f"file:{DB}?mode=ro", uri=True)) as db:
        raw = pd.read_sql_query(sql, db, params=(START.timestamp(), END.timestamp()))
    raw.index = pd.to_datetime(raw.pop("read_ts"), unit="s", utc=True).dt.tz_convert(TZ)
    x = raw.resample("1min").mean()
    loc = Location(22.693001, 114.211386, tz=TZ)
    solar = loc.get_solarposition(x.index)
    x["ghi"] = loc.get_clearsky(x.index, model="ineichen", solar_position=solar).ghi
    x["daylight"] = solar.elevation.gt(5)
    x["apparent_daylight"] = solar.apparent_elevation.gt(5)
    x["curtailed"] = x.battsoc.ge(95)
    x["known"] = x.battsoc.notna() & x.pv1power.notna()
    x["off_grid"] = x.index >= SWITCH
    x["day"] = x.index.normalize()
    return x


def curtailment_summary(x, daylight_field="daylight"):
    out = {}
    v = x[x[daylight_field] & x.known]
    for name, selector in (("grid", ~v.off_grid), ("off_grid", v.off_grid)):
        z = v[selector]
        out[name] = {
            "valid_minutes": len(z),
            "curtailed_minutes": int(z.curtailed.sum()),
            "curtailed_share_pct": 100 * z.curtailed.mean(),
        }
    for name, state in (("curtailed", True), ("uncurtailed", False)):
        z = v[v.off_grid & (v.curtailed == state)]
        out["off_grid"][name] = z[["pv1power", "outw_a", "outsumw"]].mean().to_dict()
    return out


def energy_summary(x, floor, require_estimated_day, all_hours_denominator):
    """Change only stated assumptions in the sensitivity check."""
    full = x[x.off_grid & x.known]
    off = full[full.daylight]
    fit = off[~off.curtailed & off.ghi.gt(floor) & (off.index < TRAIN_END)]
    a = (fit.pv1power / fit.ghi).quantile(0.95)
    clear = a * off.ghi
    ratio = (off.pv1power / clear).where(~off.curtailed & off.ghi.gt(floor))
    k = ratio.groupby(off.day).median()
    avail = off.day.map(k) * clear
    lost_w = (avail - off.pv1power).clip(lower=0).where(off.curtailed, 0)
    upper_w = (clear - off.pv1power).clip(lower=0).where(off.curtailed, 0)
    expected_dates = off.day.nunique()
    estimated_dates = int(k.notna().sum())
    denom_days = estimated_dates if require_estimated_day else expected_dates
    observed_sum = (full if all_hours_denominator else off).pv1power.sum()
    fig1_day = pd.Timestamp("2026-06-23", tz=TZ)
    return {
        "ghi_floor_for_ratio_Wm2": floor,
        "fitted_a_W_per_Wm2": a,
        "uncurtailed_training_minutes": len(fit),
        "day_count": expected_dates,
        "estimable_kd_days": estimated_dates,
        "days_with_no_kd": [day.strftime("%Y-%m-%d") for day in k.index[k.isna()]],
        "lost_kWh_day": lost_w.sum() / 60000 / denom_days,
        "lost_share_pct": 100 * lost_w.sum() / (observed_sum + lost_w.sum()),
        "upper_kWh_day": upper_w.sum() / 60000 / expected_dates,
        "upper_share_pct": 100 * upper_w.sum() / (observed_sum + upper_w.sum()),
        "figure_1_day": fig1_day.strftime("%Y-%m-%d"),
        "figure_1_k_d": k[fig1_day],
        "figure_1_lost_kWh": lost_w[off.day == fig1_day].sum() / 60000,
    }


def simulation_summary(x, floor=0, last_inclusive=False):
    off = x[x.off_grid & x.known]
    day = off[off.daylight]
    training = day[day.curtailed & (day.index < TRAIN_END)]
    first = training.index.to_series().groupby(training.day).min()
    onset = int(np.median(first.dt.hour * 60 + first.dt.minute))

    # Have evidence of no full battery at any observed minute, then require
    # complete PV/SOC/load coverage over the whole artificial censoring window.
    full = off.groupby("day").curtailed.max()
    dates = full.index[~full]
    z = day[day.day.isin(dates) & day.outw_a.notna()].copy()
    local_minute = z.index.hour * 60 + z.index.minute
    end = 16 * 60 + int(last_inclusive)
    z["in_window"] = (local_minute >= onset) & (local_minute < end)
    coverage = z.groupby("day").in_window.sum()
    included = coverage.index[coverage == end - onset]
    z = z[z.day.isin(included)]
    exceeds_load = z.pv1power.gt(z.outw_a)
    designs = {
        "cap_allday": (exceeds_load, exceeds_load),
        "cap_inside_window": (z.in_window & exceeds_load, z.in_window & exceeds_load),
        "faithful": (z.in_window, z.in_window & exceeds_load),
    }
    result = {}
    for method, (censor, clip) in designs.items():
        observed = z.pv1power.where(~clip, z.outw_a)
        actual = z.pv1power - observed
        # The factor a cancels between k_d and a*G_cs here.
        k_times_a = (observed / z.ghi).where(~censor & z.ghi.gt(floor)).groupby(z.day).median()
        available = z.day.map(k_times_a) * z.ghi
        est = (available - observed).clip(lower=0).where(censor, 0)
        kwh = pd.DataFrame({"actual": actual, "estimate": est}).groupby(z.day).sum() / 60000
        result[method] = {
            "actual_total_kWh": kwh.actual.sum(),
            "simulated_total_kWh": kwh.estimate.sum(),
            "total_energy_error_pct": 100 * (kwh.estimate.sum() / kwh.actual.sum() - 1),
            "mean_absolute_daily_error_kWh": (kwh.estimate - kwh.actual).abs().mean(),
        }
    return {
        "off_grid_training_days_used_for_onset": len(first),
        "window_start": f"{onset // 60:02d}:{onset % 60:02d}",
        "window_end": "16:00",
        "window_end_inclusive": last_inclusive,
        "ghi_floor_for_ratio_Wm2": floor,
        "never_full_days": len(dates),
        "complete_window_days": len(included),
        "dropped_dates_and_observed_window_min": {
            t.strftime("%Y-%m-%d"): int(coverage[t]) for t in coverage.index.difference(included)
        },
        **result,
    }


def main():
    x = read_minutes()
    print(json.dumps({
        "diagnosis": curtailment_summary(x),
        "apparent_elevation_sensitivity": curtailment_summary(x, "apparent_daylight"),
        "retrospective_literal": energy_summary(x, 0, False, False),
        "retrospective_inferred_floor": energy_summary(x, 20, True, True),
        "validation_literal": simulation_summary(x),
        "validation_inferred_floor": simulation_summary(x, 20),
        "validation_inclusive_end_sensitivity": simulation_summary(x, 20, True),
    }, indent=2))


if __name__ == "__main__":
    main()
