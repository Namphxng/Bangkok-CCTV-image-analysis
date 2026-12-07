"""CCTV images + all scraped data -> data/derived/cctv_enriched.parquet (one row per image, same rows as cctv_clean)

Joins (all on Asia/Bangkok time):
- cameras.csv            on camera_id: lat, lon, coord_source
- osm_features.parquet   on camera_id: road class, nearest station, POI counts
- weather.parquet        on camera_id + ts_hour. precipitation/rain at hour H cover H-1..H, so they are
                         attached to images in ts_hour = H-1; temperature etc. are instant values at H.
- air_quality.parquet    on camera_id + ts_hour, plus pm2_5_lead{1,2,3}h = PM2.5 1-3 h later (analysis lag test).

Run after the scrapers: python scraping/join_external.py
"""
import pandas as pd

from common import RAW, ROOT

OUT = ROOT / 'data' / 'derived' / 'cctv_enriched.parquet'
RAIN = ['precipitation', 'rain']
LEADS = [1, 2, 3]


def hourly(path, drop=('grid_lat', 'grid_lon')):
    df = pd.read_parquet(path).drop(columns=list(drop)).rename(columns={'time': 'ts_hour'})
    df['ts_hour'] = df.ts_hour.astype('datetime64[ns, Asia/Bangkok]')  # match cctv_clean's unit for the merge
    return df


def main():
    cctv = pd.read_parquet(ROOT / 'data' / 'cctv_clean.parquet')
    cctv['camera_id'] = cctv.camera_id.astype(str)
    cams = pd.read_csv(ROOT / 'data' / 'cameras.csv', dtype={'camera_id': str}, usecols=['camera_id', 'lat', 'lon', 'source'])
    osm = pd.read_parquet(RAW / 'osm_features.parquet')

    weather = hourly(RAW / 'weather.parquet')
    rain = weather[['camera_id', 'ts_hour', *RAIN]].assign(ts_hour=lambda d: d.ts_hour - pd.Timedelta(hours=1))
    aq = hourly(RAW / 'air_quality.parquet')
    pm = aq[['camera_id', 'ts_hour', 'pm2_5']]

    out = (cctv
           .merge(cams.rename(columns={'source': 'coord_source'}), on='camera_id', how='left')
           .merge(osm, on='camera_id', how='left')
           .merge(weather.drop(columns=RAIN), on=['camera_id', 'ts_hour'], how='left')
           .merge(rain, on=['camera_id', 'ts_hour'], how='left')
           .merge(aq, on=['camera_id', 'ts_hour'], how='left'))
    for k in LEADS:
        lead = pm.assign(ts_hour=pm.ts_hour - pd.Timedelta(hours=k)).rename(columns={'pm2_5': f'pm2_5_lead{k}h'})
        out = out.merge(lead, on=['camera_id', 'ts_hour'], how='left')

    assert len(out) == len(cctv), 'join duplicated rows'
    must_fill = ['lat', 'dist_station_m', 'temperature_2m', *RAIN, 'pm2_5']
    assert not out[must_fill].isna().any().any(), out[must_fill].isna().sum()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT, index=False)

    print(f'{len(out)} rows x {out.shape[1]} cols -> {OUT}')
    print('missing values in new columns:', out.iloc[:, cctv.shape[1]:].isna().sum().loc[lambda s: s > 0].to_dict())


if __name__ == '__main__':
    main()
