"""Shared loading and aggregation for the analysis notebook and the dashboard.

Data facts the functions rely on (checked 15 Nov 2026):
- 100 cameras, 7 days (Tue 25 - Mon 31 Aug 2026), images only 06:00-21:00, one every ~10 min.
- 21:00 holds a single frame per camera per day, so hourly profiles use HOURS = 06-20.
- Vehicle *type* counts are unreliable (motorcycles ~66% found by day, ~25% after dark; trucks
  over-counted 3-5x by day). Main metrics are n_vehicles and congestion_idx.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
DERIVED = DATA / 'derived'

HOURS = list(range(6, 21))        # 06-20; 21:00 is a single frame per day
DAY_HOURS = list(range(7, 19))    # full daylight in Bangkok in late August (sunrise ~06:00, sunset ~18:40)
VEH_TYPES = ['car', 'motorcycle', 'bus', 'truck']
STATIC_COLS = ['lat', 'lon', 'coord_source', 'road_class', 'road_name', 'nearest_station', 'dist_station_m',
               'n_mall_1km', 'n_large_mall_1km', 'n_school_500m']
MIDDAY_HOURS = list(range(10, 17))   # between the rush hours: the camera's normal daytime level
EVENING_HOURS = [19, 20]             # after dark (sunset ~18:40); 21:00 has one frame per day
NEAR_RAIL_M = 500


def _prep(df):
    df = df.copy()
    df['is_dark'] = (df.hour >= 19) | (df.hour < 6)   # by clock: is_low_light flags only ~0.2% of images
    df['day_type'] = np.where(df.is_weekend, 'weekend', 'weekday')
    return df


def load_clean():
    return _prep(pd.read_parquet(DATA / 'cctv_clean.parquet'))


def load_enriched():
    return _prep(pd.read_parquet(DERIVED / 'cctv_enriched.parquet'))


def load_cameras():
    return pd.read_csv(DATA / 'cameras.csv', dtype={'camera_id': str}, encoding='utf-8-sig')


def map_view(lat, lon, width_px=650, height_px=480, pad=0.25):
    """center + zoom that fit all points, for px.scatter_map(**map_view(...)).
    Explicit values work in every plotly.js version (VS Code and Streamlit bundle their own; older ones ignore fitbounds)."""
    merc = lambda la: np.degrees(np.log(np.tan(np.pi / 4 + np.radians(la) / 2)))   # Web Mercator y, in degrees
    lon_span = max(lon.max() - lon.min(), 1e-3)
    lat_span = max(merc(lat.max()) - merc(lat.min()), 1e-3)
    zoom = np.log2(min(width_px * 360 / (256 * lon_span), height_px * 360 / (256 * lat_span))) - pad
    return dict(center=dict(lat=float((lat.min() + lat.max()) / 2), lon=float((lon.min() + lon.max()) / 2)),
                zoom=float(zoom))


# ---------- Part A: CCTV only ----------

def hourly_profile(df):
    """camera x day_type x hour means; day_type 'all' covers every day."""
    d = df[df.hour.isin(HOURS)]
    agg = dict(n_images=('rel_path', 'size'), n_vehicles=('n_vehicles', 'mean'),
               congestion_idx=('congestion_idx', 'mean'), moto_share=('moto_share', 'mean'),
               **{f'n_{v}': (f'n_{v}', 'mean') for v in VEH_TYPES})
    parts = [d.assign(day_type='all'), d]
    return (pd.concat(parts).groupby(['camera_id', 'day_type', 'hour'], observed=True)
            .agg(**agg).reset_index())


def city_hourly(hp, value='n_vehicles', day_type='all'):
    """Mean over cameras of the camera x hour means (each camera weighs the same)."""
    return hp[hp.day_type == day_type].groupby('hour')[value].mean()


def profile_matrix(hp, value='n_vehicles', day_type='all'):
    """camera x hour, each row divided by its own mean -> the *shape* of the day, not its volume."""
    m = hp[hp.day_type == day_type].pivot(index='camera_id', columns='hour', values=value)
    return m.div(m.mean(axis=1), axis=0)


def cluster_profiles(X, ks=range(2, 7), seed=0):
    """KMeans on profile shapes for each k. Returns (silhouette per k, labels for the best k).
    Labels are renumbered by the hour of the cluster's peak, so they are stable across runs."""
    X = X.dropna()
    fits = {k: KMeans(n_clusters=k, n_init=20, random_state=seed).fit(X.values) for k in ks}
    sil = pd.Series({k: silhouette_score(X.values, f.labels_) for k, f in fits.items()}, name='silhouette')
    best = fits[sil.idxmax()]
    peak = pd.DataFrame(best.cluster_centers_, columns=X.columns).idxmax(axis=1)
    order = {old: new for new, old in enumerate(peak.sort_values(kind='stable').index)}
    return sil, pd.Series([order[l] for l in best.labels_], index=X.index, name='cluster')


def camera_summary(df, hp, clusters=None):
    """One row per camera: volume, congestion, daytime motorcycle share, peak hour, location + OSM features."""
    allp = hp[hp.day_type == 'all']
    peak = allp.loc[allp.groupby('camera_id').n_vehicles.idxmax(), ['camera_id', 'hour', 'n_vehicles']]
    day = df[df.hour.isin(DAY_HOURS)]
    s = df.groupby('camera_id').agg(n_images=('rel_path', 'size'), mean_vehicles=('n_vehicles', 'mean'),
                                    mean_congestion=('congestion_idx', 'mean'),
                                    first_image=('timestamp', 'min'), last_image=('timestamp', 'max'))
    s['moto_share_day'] = day.groupby('camera_id').n_motorcycle.sum() / day.groupby('camera_id').n_vehicles.sum()
    s = s.join(peak.set_index('camera_id').rename(columns={'hour': 'peak_hour', 'n_vehicles': 'peak_vehicles'}))
    static = [c for c in STATIC_COLS if c in df]
    if static:
        s = s.join(df.groupby('camera_id')[static].first())
    names = load_cameras().set_index('camera_id').name
    s['name'] = names.reindex(s.index)
    if clusters is not None:
        s['cluster'] = clusters.reindex(s.index)
    return s.reset_index()


def anomalies(df, z=3.0, min_n=20):
    """Images whose n_vehicles is |z| >= z away from the same camera's mean at the same hour of day."""
    g = df.groupby(['camera_id', 'hour']).n_vehicles
    out = df.assign(expected=g.transform('mean'), sd=g.transform('std'), n_same=g.transform('size'))
    out = out[(out.n_same >= min_n) & (out.sd > 0)]
    out['z'] = (out.n_vehicles - out.expected) / out.sd
    cols = [c for c in ['rel_path', 'camera_id', 'timestamp', 'hour', 'n_vehicles', 'expected', 'sd', 'z', 'boxes'] if c in out]
    return out.loc[out.z.abs() >= z, cols].sort_values('z', key=abs, ascending=False).reset_index(drop=True)


# ---------- Part B: with external data ----------

def evening_table(df):
    """One row per camera: mean vehicles at midday and after dark, evening_kept = evening / midday
    (a ratio within one camera, so how much road it sees cancels out), evening brightness, location features.
    Pass the days to use, e.g. weekdays only."""
    eve = df[df.hour.isin(EVENING_HOURS)].groupby('camera_id')
    ev = pd.DataFrame({'midday': df[df.hour.isin(MIDDAY_HOURS)].groupby('camera_id').n_vehicles.mean(),
                       'evening': eve.n_vehicles.mean(), 'evening_brightness': eve.brightness.mean(),
                       'evening_low_light': eve.is_low_light.mean()})
    ev['evening_kept'] = ev.evening / ev.midday
    static = [c for c in STATIC_COLS if c in df]
    if static:
        ev = ev.join(df.groupby('camera_id')[static].first())
    return ev.reset_index()


def camera_hours(enriched):
    """One row per camera x clock hour, with the expected volume for that camera, hour of day and day type.
    ratio = actual / expected (1.0 = normal for that camera at that time)."""
    d = enriched[enriched.hour.isin(HOURS)]
    first = ['hour', 'day_type', 'precipitation', 'rain', 'pm2_5', 'pm2_5_lead1h', 'pm2_5_lead2h', 'pm2_5_lead3h']
    ch = d.groupby(['camera_id', 'ts_hour']).agg(n_vehicles=('n_vehicles', 'mean'), n_images=('rel_path', 'size'),
                                                 **{c: (c, 'first') for c in first}).reset_index()
    ch['expected'] = ch.groupby(['camera_id', 'hour', 'day_type']).n_vehicles.transform('mean')
    ch['ratio'] = ch.n_vehicles / ch.expected.replace(0, np.nan)
    return ch


RAIN_BINS = [-np.inf, 0, 0.5, 2, np.inf]
RAIN_LABELS = ['dry (0 mm)', 'light (<0.5 mm)', 'moderate (0.5-2 mm)', 'heavy (>=2 mm)']


def rain_effect(ch):
    """Traffic vs the camera's usual level at the same hour and day type, by rain in the preceding hour.
    effect = sum(actual) / sum(expected) - 1, pooled over camera-hours."""
    b = ch.assign(rain_bin=pd.cut(ch.precipitation, RAIN_BINS, labels=RAIN_LABELS))
    g = b.groupby('rain_bin', observed=True)
    out = pd.DataFrame({'camera_hours': g.size(), 'effect': g.n_vehicles.sum() / g.expected.sum() - 1})
    per_cam = b.groupby(['rain_bin', 'camera_id'], observed=True).apply(
        lambda x: x.n_vehicles.sum() / x.expected.sum() - 1, include_groups=False)
    out['share_cameras_lower'] = (per_cam < 0).groupby(level=0, observed=True).mean()
    return out


def pm25_lag_corr(ch, dry_only=False):
    """Correlation between traffic (vs normal) now and PM2.5 (vs normal) 0-3 h later, pooled over camera-hours.
    Both are de-seasoned by the camera x hour-of-day mean so the shared daily cycle doesn't create a correlation."""
    d = ch[ch.precipitation == 0] if dry_only else ch
    rows = {}
    for k, col in enumerate(['pm2_5', 'pm2_5_lead1h', 'pm2_5_lead2h', 'pm2_5_lead3h']):
        pm_resid = d[col] - d.groupby(['camera_id', 'hour'])[col].transform('mean')
        rows[f'+{k} h'] = d.ratio.corr(pm_resid)
    return pd.Series(rows, name='corr')


if __name__ == '__main__':   # self-check on a tiny fake table
    fake = pd.DataFrame({'camera_id': ['a'] * 4 + ['b'] * 4, 'hour': [7, 7, 8, 8] * 2,
                         'n_vehicles': [2, 4, 10, 10, 1, 1, 1, 9], 'congestion_idx': 0.5, 'moto_share': 0.1,
                         **{f'n_{v}': 1 for v in VEH_TYPES}, 'rel_path': list('abcdefgh'), 'is_weekend': False})
    hp = hourly_profile(_prep(fake))
    assert len(hp) == 8 and hp[(hp.camera_id == 'a') & (hp.hour == 7) & (hp.day_type == 'all')].n_vehicles.item() == 3
    pm = profile_matrix(hp)
    assert np.allclose(pm.loc['a'].values, [3 / 6.5, 10 / 6.5])
    big = fake.loc[fake.index.repeat(30)].assign(n_vehicles=lambda x: np.r_[np.ones(len(x) - 1), 50])
    assert anomalies(_prep(big)).z.iloc[0] > 3
    v = map_view(pd.Series([13.70, 13.82]), pd.Series([100.39, 100.63]))   # Bangkok cameras' extent
    assert abs(v['center']['lon'] - 100.51) < 1e-9 and 11 < v['zoom'] < 12.5, v
    ev = evening_table(pd.DataFrame({'camera_id': 'a', 'hour': [12, 12, 19, 20], 'n_vehicles': [10, 10, 5, 3],
                                     'brightness': [150, 150, 90, 70], 'is_low_light': False}))
    assert ev.evening_kept.item() == 0.4 and ev.evening_brightness.item() == 80
    print('features.py self-check OK')
