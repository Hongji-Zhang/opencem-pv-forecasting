"""Clean-room five-minute forecasting audit for the OpenCEM paper."""
import argparse
import json
import sqlite3

import lightgbm as lgb
import numpy as np
import pandas as pd
import pvlib

DB = "/Users/zj/Desktop/时序预测/data/raw/opencem-v1.0.0/data/opencem-v1.0.0.sqlite"
TZ = "Asia/Shanghai"
SITE = pvlib.location.Location(22.693001, 114.211386, tz=TZ)
FIRST = "2025-12-01"
SWITCH = pd.Timestamp("2026-05-12 18:23:26", tz=TZ)
# End dates are exclusive local calendar boundaries.
PERIODS = {
    1: (FIRST, "2026-06-01", "2026-06-21", "2026-07-14"),
    2: (FIRST, "2026-02-15", "2026-03-01", "2026-04-01"),
}
COLS = ["pv", "soc", "load", "batt", "batt_i", "batt_v", "load_alt"]


def local(text):
    return pd.Timestamp(text, tz=TZ)


def build_five(inverter):
    lo, _, _, hi = map(local, PERIODS[inverter])
    sql = """
        SELECT read_ts, pv1power, battsoc, outw_a, battchgpower,
               battcurr, battvolt, outsumw
        FROM analog_measurements
        WHERE inverter = ? AND read_ts >= ? AND read_ts < ?
        ORDER BY read_ts
    """
    with sqlite3.connect(f"file:{DB}?mode=ro", uri=True) as conn:
        raw = pd.read_sql_query(sql, conn, params=(inverter, lo.timestamp(), hi.timestamp()))
    raw.index = pd.to_datetime(raw.pop("read_ts"), unit="s", utc=True).dt.tz_convert(TZ)
    raw.columns = COLS
    raw["batt_signed"] = raw["batt_i"] * raw["batt_v"]
    mins = raw.resample("1min", closed="left", label="left").mean().reindex(
        pd.date_range(lo, hi, freq="1min", inclusive="left")
    )
    grouped = mins.resample("5min", closed="left", label="left")
    bins = grouped.mean().where(grouped.count() >= 4)
    bins["elev"] = SITE.get_solarposition(bins.index)["elevation"]
    return bins


def partitions(bins, inverter):
    t = bins.index
    a, b, c, d = map(local, PERIODS[inverter])
    return {"train": (t >= a) & (t < b), "valid": (t >= b) & (t < c),
            "test": (t >= c) & (t < d)}


def features(bins, h, options):
    x = pd.DataFrame(index=bins.index)
    # Row index is always target time, so shift by h additional bins from issue-time features.
    for lag in range(12):
        x[f"pv_lag{lag}"] = bins.pv.shift(h + lag)
    x["previous_day_pv"] = bins.pv.shift(288 + (0 if options.get("previous_target") else h))
    x["sun_issue"], x["sun_target"] = bins.elev.shift(h), bins.elev
    issue = x.index - pd.Timedelta(minutes=5*h)
    minutes = issue.hour * 60 + issue.minute
    if options.get("cyclical"):
        x["time_sin"] = np.sin(minutes * np.pi / 720)
        x["time_cos"] = np.cos(minutes * np.pi / 720)
    else:
        x["time_of_day"] = minutes
    x["soc"] = bins.soc.shift(h)
    x["load"] = bins["load_alt" if options.get("alternate_load") else "load"].shift(h)
    x["batt_power"] = bins["batt_signed" if options.get("battery_signed") else "batt"].shift(h)
    x["is_off_grid"] = (issue + pd.Timedelta(minutes=5) >= SWITCH).astype(int)
    return x


def bootstrap(test, b=2000, seed=20261211):
    totals = test.groupby(test.index.normalize())[["error", "pers_error"]].sum()
    vals = totals.to_numpy()
    indices = np.random.default_rng(seed).integers(0, len(vals), size=(b, len(vals)))
    sampled = vals[indices].sum(axis=1)
    combined = {}
    for name, eligible in [("all", test.index == test.index), ("curtailed", test.soc >= 95),
                           ("not_curtailed", test.soc < 95)]:
        curr = test[eligible]
        point = 100 * (1 - curr.error.sum() / curr.pers_error.sum())
        if name != "all":
            sv = curr.groupby(curr.index.normalize())[["error", "pers_error"]].sum()
            sampled = sv.reindex(totals.index, fill_value=0).to_numpy()[indices].sum(axis=1)
        skill = 100 * (1 - sampled[:, 0] / np.where(sampled[:, 1] > 0, sampled[:, 1], np.nan))
        combined[name] = dict(
            n=int(len(curr)), days=int(curr.index.normalize().nunique()),
            persistence_mae=float(curr.pers_error.mean()), model_mae=float(curr.error.mean()),
            skill=float(point), ci=np.nanpercentile(skill, [2.5, 97.5]).tolist(),
            invalid_bootstrap_draws=int(np.isnan(skill).sum())
        )
    return combined


def run_model(bins, inverter, options):
    h = 3
    split = partitions(bins, inverter)
    x = features(bins, h, options)
    y = bins.pv
    endpoints = y.notna() & bins.soc.notna() & x.pv_lag0.notna()
    if options.get("complete"):
        endpoints &= x.notna().all(axis=1)
    has_3h = bins.pv.notna().rolling(36, min_periods=36).sum().eq(36).shift(h, fill_value=False)
    if options.get("gru_history"):
        # A possible unreported common cohort for the paper's GRU comparison.
        endpoints &= has_3h
    da = bins.elev > 5
    train = endpoints & split["train"] & (da if options.get("daylight_train") else True)
    valid = endpoints & split["valid"] & da
    test = endpoints & split["test"] & da
    model = lgb.LGBMRegressor(
        objective="regression_l1", num_leaves=31, min_child_samples=50,
        learning_rate=0.05, n_estimators=2000, random_state=20261211,
        n_jobs=2, deterministic=True, force_col_wise=True, verbosity=-1,
    )
    model.fit(x[train], y[train], eval_set=[(x[valid], y[valid])],
              eval_metric="l1", callbacks=[lgb.early_stopping(50, verbose=False)])
    raw_pred = model.predict(x[test])
    pred = np.maximum(raw_pred, 0) if options.get("clip_negative") else raw_pred
    audit = pd.DataFrame(dict(
        soc=bins.loc[test, "soc"],
        error=np.abs(pred - y[test]),
        pers_error=(x.loc[test, "pv_lag0"] - y[test]).abs(),
    ))
    stats = dict(
        train_n=int(train.sum()), validation_daylight_n=int(valid.sum()), test_daylight_n=int(test.sum()),
        best_iteration=int(model.best_iteration_),
        validation_mae=float(model.best_score_["valid_0"]["l1"]),
        negative_predictions=int((raw_pred < 0).sum()),
        metrics=bootstrap(audit),
    )
    if not set(options).difference({"daylight_train"}):
        stats["same_fit_common_history_test"] = bootstrap(audit[has_3h.loc[audit.index]])
    return stats


def persistence(bins, inverter):
    test = partitions(bins, inverter)["test"]
    ans = {}
    for h in (1, 3, 6, 12):
        err = (bins.pv - bins.pv.shift(h)).abs().where(test & (bins.elev > 5)).dropna()
        ans[str(5*h)] = {"n": len(err), "mae": float(err.mean())}
    return ans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sensitivity", action="store_true")
    args = ap.parse_args()
    cases = {"primary": {}}
    if args.sensitivity:
        cases.update(
            daylight_train={"daylight_train": True}, cyclic_time={"cyclical": True},
            battery_voltage_current={"battery_signed": True},
            previous_day_at_target={"previous_target": True}, complete_cases={"complete": True},
            daylight_train_cyclic={"daylight_train": True, "cyclical": True},
            summed_load={"alternate_load": True},
            common_gru_history={"gru_history": True},
            common_gru_history_daylight={"gru_history": True, "daylight_train": True},
        )
    results = {
        "versions": {n: mod.__version__ for n, mod in
                     [("numpy", np), ("pandas", pd), ("pvlib", pvlib), ("lightgbm", lgb)]},
        "inverters": {},
    }
    for i in (1, 2):
        bins = build_five(i)
        results["inverters"][i] = dict(
            bins=len(bins), bins_with_pv=int(bins.pv.notna().sum()),
            persistence=persistence(bins, i),
            model={name: run_model(bins, i, options) for name, options in cases.items()},
        )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
