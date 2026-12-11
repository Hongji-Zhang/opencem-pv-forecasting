"""Clean-room five-minute dataset, persistence, and daylight SOC comparisons."""

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from pvlib.solarposition import get_solarposition


ROOT = Path(__file__).resolve().parent
DB = '/Users/zj/Desktop/时序预测/data/raw/opencem-v1.0.0/data/opencem-v1.0.0.sqlite'
TZ = 'Asia/Shanghai'
LATITUDE, LONGITUDE = 22.693001, 114.211386
START = '2025-12-01'
SPLITS = {
    1: ('2026-06-01', '2026-06-21', '2026-07-14'),
    2: ('2026-02-15', '2026-03-01', '2026-04-01'),
}
CHANNELS = ['pv_w', 'soc_pct', 'out_w', 'battery_chg_w']
REFERENCE_W = {5: 75.6, 15: 137.1, 30: 194.4, 60: 280.9}


def load_minutes(con, inverter, stop):
    start_ts = pd.Timestamp(START, tz=TZ).timestamp()
    stop_ts = pd.Timestamp(stop, tz=TZ).timestamp()
    # Epoch-floor minutes are equivalent to local-floor minutes in Asia/Shanghai.
    # Read the release's instantaneous values directly and give equal weight to
    # occupied minutes in the subsequent 5-minute aggregation.
    minute = pd.read_sql_query('''
        SELECT CAST(read_ts / 60 AS INTEGER)*60 AS unix,
               COUNT(*) AS raw_rows,
               AVG(pv1power) AS pv_w, AVG(battsoc) AS soc_pct,
               AVG(outw_a) AS out_w, AVG(battchgpower) AS battery_chg_w,
               AVG(normalloadw_a) AS normal_load_w, AVG(outsumw) AS outsum_w,
               AVG(battvolt * battcurr) AS battery_vi_w,
               SUM(CASE WHEN pv1power < 0 THEN 1 ELSE 0 END) AS raw_negative_pv_rows
        FROM analog_measurements
        WHERE inverter = ? AND read_ts >= ? AND read_ts < ?
        GROUP BY 1 ORDER BY 1
        ''', con, params=(inverter, start_ts, stop_ts))
    minute.index = pd.DatetimeIndex(pd.to_datetime(minute.pop('unix'), unit='s', utc=True)).tz_convert(TZ)
    minute.index.name = 'local_start'
    idx = pd.date_range(START, stop, inclusive='left', freq='min', tz=TZ, name='local_start')
    return minute.reindex(idx)


def solar(index, shift_minutes=0):
    angles = get_solarposition(index + pd.Timedelta(minutes=shift_minutes), LATITUDE, LONGITUDE,
                               altitude=0)
    angles.index = index
    return angles[['elevation','apparent_elevation']]


def share(minute, start, stop):
    t0, t1 = pd.Timestamp(start, tz=TZ), pd.Timestamp(stop, tz=TZ)
    sample = minute.loc[(minute.index >= t0) & (minute.index < t1)
                        & minute['soc_pct'].notna() & minute['daylight']]
    cur = sample['soc_pct'] >= 95
    return {'curtailed_minutes': int(cur.sum()), 'valid_daylight_minutes': len(sample),
            'share_pct': float(100 * cur.mean()),
            'mean_pv_curtailed_w': sample.loc[cur, 'pv_w'].mean(),
            'mean_pv_uncurtailed_w': sample.loc[~cur, 'pv_w'].mean(),
            'mean_load_curtailed_w': sample.loc[cur, 'out_w'].mean(),
            'mean_normal_load_curtailed_w': sample.loc[cur, 'normal_load_w'].mean(),
            'mean_outsum_curtailed_w': sample.loc[cur, 'outsum_w'].mean()}


def prepare_five(minute, split):
    samples = minute[CHANNELS].resample('5min', closed='left', label='left')
    five = samples.mean()
    for channel in CHANNELS:
        five['valid_min_' + channel] = samples[channel].count()
    five['joint_valid_min'] = minute[CHANNELS].notna().all(axis=1).resample('5min').sum()
    five['valid'] = five['joint_valid_min'].ge(4)
    five = five.join(solar(five.index))
    five['daylight'] = five.elevation.gt(5)
    five['curtailed'] = five.soc_pct.ge(95).where(five.valid).astype('boolean')
    val, test, _ = (pd.Timestamp(d, tz=TZ) for d in split)
    five['split_by_target'] = np.select([five.index < val, five.index < test], ['train', 'validation'], default='test')
    five['off_grid_at_bin_start'] = five.index >= pd.Timestamp('2026-05-12 18:23:26', tz=TZ)
    return five


def persistence(five, inverter):
    y = five.pv_w.where(five.valid)
    valid_history = y.notna().rolling(12, min_periods=12).sum().eq(12)
    valid_gru_history = y.notna().rolling(36, min_periods=36).sum().eq(36)
    valid_previous_day = y.shift(288).notna()
    valid_prev_36 = y.notna().rolling(37, min_periods=37).sum().eq(37)
    common_all_from_target = pd.concat([valid_gru_history.shift(x, fill_value=False)
                                        for x in (1, 3, 6, 12)], axis=1).all(axis=1)
    target_solar_center = solar(five.index, 2.5).elevation.gt(5)
    target_solar_end = solar(five.index, 5).elevation.gt(5)
    tests = five.split_by_target.eq('test')
    result = {}
    for h in (1, 3, 6, 12):
        diff = (y - y.shift(h)).abs()
        daylight = five.daylight
        is_36 = valid_gru_history.shift(h, fill_value=False)
        daylight_variants = {
            'endpoints': daylight,
            'all_12_lags': daylight & valid_history.shift(h, fill_value=False),
            'all_lags_and_previous_day': daylight & (valid_history & valid_previous_day).shift(h, fill_value=False),
            'all_36_lags': daylight & is_36,
            'all_36_lags_and_previous_day': daylight & (valid_gru_history & valid_previous_day).shift(h, fill_value=False),
            'including_36th_prior_lag': daylight & valid_prev_36.shift(h, fill_value=False),
            'all_36_lags_common_target': daylight & common_all_from_target,
            'also_daylight_at_issue': daylight & daylight.shift(h, fill_value=False),
            'apparent_elevation_at_bin_start': five.apparent_elevation.gt(5),
            'elevation_at_bin_center': target_solar_center,
            'elevation_at_bin_end': target_solar_end,
            'all_36_lags_apparent_elevation': is_36 & five.apparent_elevation.gt(5),
            'all_36_lags_elevation_at_bin_center': is_36 & target_solar_center,
            'all_36_lags_elevation_at_bin_end': is_36 & target_solar_end,
        }
        res = {}
        for variant, eligible in daylight_variants.items():
            days = diff[tests & eligible].dropna()
            cur = five.loc[days.index, 'curtailed']
            metrics = {'n': len(days), 'n_days': days.index.normalize().nunique(), 'mae_w': days.mean(),
                       'n_curtailed': int(cur.sum()), 'n_uncurtailed': int((~cur).sum()),
                       'curtailed_mae_w': days[cur].mean(), 'uncurtailed_mae_w': days[~cur].mean()}
            if inverter == 1:
                metrics['relative_diff_pct'] = (metrics['mae_w'] - REFERENCE_W[h * 5]) / REFERENCE_W[h * 5] * 100
            res[variant] = metrics
        result[h * 5] = res
    return result


def run():
    result = {}
    five_artifact = []
    uri = f'file:{DB}?mode=ro'
    with sqlite3.connect(uri, uri=True) as con:
        for inv, split in SPLITS.items():
            minute = load_minutes(con, inv, split[-1])
            minute['daylight'] = solar(minute.index).elevation.gt(5)
            five = prepare_five(minute, split)
            five_artifact.append(five.assign(inverter=inv))
            counts = {name: {'calendar_bins': len(f), 'retained_bins': int(f.valid.sum()),
                             'retained_daylight_bins': int((f.valid & f.daylight).sum()),
                             'retained_four_valid_min_bins': int(f.joint_valid_min.eq(4).sum())}
                      for name, f in five.groupby('split_by_target', sort=False)}
            result[str(inv)] = {'negative_raw_pv_rows': int(minute.raw_negative_pv_rows.sum()),
                                'raw_rows': int(minute.raw_rows.sum()),
                                'minutes_with_raw': int(minute.raw_rows.notna().sum()),
                                'valid_minute_counts': minute[CHANNELS].count().to_dict(),
                                'min_by_channel': minute[CHANNELS].min().to_dict(),
                                'max_by_channel': minute[CHANNELS].max().to_dict(),
                                'counts': counts,
                                'persistence': persistence(five, inv),
                                'dec_through_march': share(minute, START, '2026-04-01'),
                                'march': share(minute, '2026-03-01', '2026-04-01')}
            if inv == 2:
                march = five.loc[five.split_by_target.eq('test') & five.valid & five.daylight, 'curtailed']
                result[str(inv)]['five_minute_march'] = {'curtailed_bins': int(march.sum()),
                                                        'valid_daylight_bins': int(march.size),
                                                        'share_pct': float(100 * march.mean())}
            if inv == 1:
                result[str(inv)].update({
                    'grid': share(minute, START, '2026-05-12 18:23:26'),
                    'offgrid': share(minute, '2026-05-12 18:23:26', split[-1]),
                })
            alt_daylight = minute.assign(daylight=solar(minute.index).apparent_elevation.gt(5))
            result[str(inv)]['apparent_elevation_share'] = {
                'dec_through_march': share(alt_daylight, START, '2026-04-01'),
                'march': share(alt_daylight, '2026-03-01', '2026-04-01'),
            }
            if inv == 1:
                result[str(inv)]['apparent_elevation_share'].update({
                    'grid': share(alt_daylight, START, '2026-05-12 18:23:26'),
                    'offgrid': share(alt_daylight, '2026-05-12 18:23:26', split[-1]),
                })
    combined = pd.concat(five_artifact).reset_index()
    combined = combined.loc[combined.valid].reset_index(drop=True)
    combined.to_parquet(ROOT / 'audit_five_minute.parquet', index=False)
    with (ROOT / 'dataset_results.json').open('w') as out:
        json.dump(result, out, indent=2)
        out.write('\n')
    for inv, res in result.items():
        print('INVERTER', inv, 'DATASET', res['counts'])
        print('DEC–MAR', res['dec_through_march'], 'MARCH', res['march'])
        print('APPARENT-ELEVATION SHARES', {k: v['share_pct'] for k, v in res['apparent_elevation_share'].items()})
        print('PV', res['negative_raw_pv_rows'], 'negative raw; valid minutes', res['valid_minute_counts'])
        print('PERSISTENCE', {h: r['endpoints'] for h, r in res['persistence'].items()})
        if inv == '1':
            print('PERSISTENCE SENSITIVITY', {h: {k: (m['n'], round(m['mae_w'], 4)) for k, m in r.items()}
                                             for h, r in res['persistence'].items()})
    print('SYSTEM 1 GRID', result['1']['grid'], 'OFFGRID', result['1']['offgrid'])


if __name__ == '__main__':
    run()
