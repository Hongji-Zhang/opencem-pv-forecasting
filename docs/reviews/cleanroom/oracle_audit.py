"""Clean-room reconstruction of the paper's flexible-load oracle."""

import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd
import pvlib


DB = '/Users/zj/Desktop/时序预测/data/raw/opencem-v1.0.0/data/opencem-v1.0.0.sqlite'
TZ = 'Asia/Shanghai'
START = pd.Timestamp('2025-12-01', tz=TZ)
SWITCH = pd.Timestamp('2026-05-12 18:23:26', tz=TZ)
TRAIN_STOP = pd.Timestamp('2026-06-01', tz=TZ)
TEST_START = pd.Timestamp('2026-06-21', tz=TZ)
STOP = pd.Timestamp('2026-07-14', tz=TZ)
TEST_DAYS = pd.date_range(TEST_START, STOP, inclusive='left', freq='1D')
COLS = ['pv', 'soc', 'load']


def read_minutes():
    with closing(sqlite3.connect(f'file:{DB}?mode=ro', uri=True)) as db:
        samples = pd.read_sql_query('''
            SELECT read_ts, pv1power AS pv, battsoc AS soc, outw_a AS load
            FROM analog_measurements
            WHERE inverter = 1 AND read_ts >= ? AND read_ts < ?
            ORDER BY read_ts
        ''', db, params=(START.timestamp(), STOP.timestamp()))
    ts = pd.to_datetime(samples.pop('read_ts'), unit='s', utc=True).dt.tz_convert(TZ)
    return samples.set_index(ts)[COLS].resample('1min').mean()


def solar(index, altitude=None):
    loc = pvlib.location.Location(22.693001, 114.211386, tz=TZ, altitude=altitude)
    sun = loc.get_solarposition(index)
    return loc.get_clearsky(index, model='ineichen', solar_position=sun)['ghi'], sun['elevation'], loc.altitude


def per_day(x, minutes):
    return x.resample('1D').sum(min_count=1).reindex(TEST_DAYS) * minutes / 60 / 1000


def five_min(x):
    group = x.resample('5min')
    return group.mean().where(group.count().ge(4))


def score(name, power, minutes, report_range=False):
    total = per_day(power.clip(0, 1000), minutes)
    assert total.notna().all()
    if report_range:
        print(f'{name}: {total.mean():.6f} kWh/d, sum={total.sum():.6f}, n={total.notna().sum()}, min={total.min():.4f}, max={total.max():.4f}')
    else:
        print(f'{name}: {total.mean():.6f} kWh/d')
    return total


def main():
    raw = read_minutes()
    ghi, elev, altitude = solar(raw.index)
    minute = raw.assign(ghi=ghi, elev=elev).dropna(subset=COLS)
    daylight = minute['elev'].gt(5)
    off_train = (minute.index >= SWITCH) & (minute.index < TRAIN_STOP)
    full = minute['soc'].ge(95)
    a = (minute.loc[daylight & off_train & ~full, 'pv'] / minute.loc[daylight & off_train & ~full, 'ghi']).quantile(.95)
    print(f'library versions: pandas={pd.__version__}, numpy={np.__version__}, pvlib={pvlib.__version__}, SQLite={sqlite3.sqlite_version}')
    print(f'pvlib package: {pvlib.__file__}')
    print(f'altitude={altitude} m; training a={a:.9f}; n={(daylight & off_train & ~full).sum()}')
    kd = (minute['pv'] / (a * minute['ghi'])).where(daylight & ~full).groupby(minute.index.normalize()).median()
    minute_power = minute['ghi'] * a * kd.reindex(minute.index.normalize()).to_numpy()
    test = minute.loc[minute.index >= TEST_START].copy()
    test['p_avail'] = minute_power.loc[test.index]
    test['is_full'] = full.loc[test.index]
    test['is_day'] = daylight.loc[test.index]
    test['lost_pv'] = (test['p_avail'] - test['pv']).clip(lower=0).where(test['is_full'] & test['is_day'], 0)
    test['lost_from_load'] = (test['p_avail'] - test['load']).clip(lower=0).where(test['is_full'] & test['is_day'], 0)
    print(f'test holds {len(test)} complete minutes, {(test.is_day & test.is_full).sum()} full daylight; missing fitted k_d days in test={kd.reindex(TEST_DAYS).isna().sum()}')
    print(f'test retrospectively lost (uncapped, 1min): {per_day(test["lost_pv"], 1).mean():.6f} kWh/d')
    print(f'2026-06-23: k_d={kd.loc["2026-06-23"]:.6f}; lost={per_day(test["lost_pv"], 1).loc["2026-06-23"]:.6f}; measured={per_day(test["pv"], 1).loc["2026-06-23"]:.6f}')

    five = five_min(test[['pv', 'soc', 'load', 'p_avail', 'elev', 'lost_pv', 'lost_from_load']]).dropna(subset=COLS)
    print(f'test contains {len(five)} valid five-minute bins')
    # Aggregate the paper's one-minute retrospective power to the policy cadence.
    # Our primary translation of "retrospective surplus" is the difference from
    # measured PV, not the difference from load. The latter is a sensitivity.
    # Threshold the SOC mean and separately evaluate strict daylight at bin start.
    _, five_elev, _ = solar(five.index, altitude)
    active = five['soc'].ge(95) & five_elev.gt(5)
    print(f'{active.sum()} five-minute bins active (daylight/full)')
    score('Primary: (available minus observed PV), 5min SOC/daylight', (five['p_avail'] - five['pv']).where(active, 0), 5, True)
    score('Sensitivity: (available minus base load), 5min SOC/daylight', (five['p_avail'] - five['load']).where(active, 0), 5)
    score('Sensitivity: average 1min surplus, then apply 5min cap (PV)', five['lost_pv'], 5)
    score('Sensitivity: average 1min surplus, then apply 5min cap (load)', five['lost_from_load'], 5)
    score('Sensitivity: cap and integrate at 1min (PV)', test['lost_pv'], 1)

    # Another plausible reading rebuilds the whole surplus at schedule cadence,
    # estimating the retrospective day ratio from valid five-minute means.
    ghi5, el5, _ = solar(five.index, altitude)
    d5 = el5.gt(5)
    kd5 = (five['pv'] / (a * ghi5)).where(d5 & five['soc'].lt(95)).groupby(five.index.normalize()).median()
    avail5 = a * ghi5 * kd5.reindex(five.index.normalize()).to_numpy()
    score('Sensitivity: re-fit k_d at 5min (PV)', (avail5 - five['pv']).where(active, 0), 5)
    score('Sensitivity: re-fit k_d at 5min (load)', (avail5 - five['load']).where(active, 0), 5)

    # The paper also compares a model with a 3-hour input window. A common
    # complete-history cohort is plausible, but not specified for scheduling.
    observed5 = five_min(raw[['pv']])['pv'].notna()
    print('Sensitivity to a common 3-hour complete-PV history:')
    for before in (0, 5, 15, 30, 60):
        history = observed5.rolling(36, min_periods=36).sum().eq(36).shift(before // 5, fill_value=False).reindex(five.index)
        mask = active & history
        print(f'   end history at target minus {before}min: n={mask.sum()} active, reactive 750W gross={mask.sum() * .75/12/23:.6f} kWh/d')
        score('   surplus from PV', (five['p_avail'] - five['pv']).where(mask, 0), 5)
        score('   surplus from load', (five['p_avail'] - five['load']).where(mask, 0), 5)

    print('Sensitivity to excluding dim minutes from the daily weather coefficient:')
    for floor in (20, 25, 50, 75, 100, 150, 200):
        support = daylight & ~full & minute['ghi'].gt(floor)
        kval = (minute['pv'] / (a * minute['ghi'])).where(support).groupby(minute.index.normalize()).median()
        alternate = (a * test['ghi'] * kval.reindex(test.index.normalize()).to_numpy()).rename('p')
        five_alt = five_min(alternate.to_frame())['p'].reindex(five.index)
        june23 = alternate.index.normalize() == pd.Timestamp('2026-06-23', tz=TZ)
        jloss = (alternate.loc[june23] - test.loc[june23, 'pv']).clip(lower=0).where((test['is_full'] & test['is_day']).loc[june23], 0).sum(min_count=1) / 60000
        print(f'floor={floor} W/m²: June 23 k_d={kval.loc["2026-06-23"]:.6f}, lost={jloss:.6f}')
        score('   surplus from PV', (five_alt - five['pv']).where(active, 0), 5)
        score('   surplus from load', (five_alt - five['load']).where(active, 0), 5)


if __name__ == '__main__':
    main()
