"""Shared HTTP helper for the scrapers: polite retries + a JSON cache keyed on the request."""
import json
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'external'
HEADERS = {'User-Agent': 'chula-ds-course-project/1.0 (student traffic study)'}


def fetch(url, params, post=False):
    for attempt in range(3):
        try:
            if post:
                r = requests.post(url, data=params, headers=HEADERS, timeout=300)
            else:
                r = requests.get(url, params=params, headers=HEADERS, timeout=120)
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(10 * (attempt + 1))  # Overpass answers 429 when busy; back off


def cached_json(path, url, params, post=False):
    """Return the API response, downloading only if `path` is missing or holds a different request."""
    cached = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    if cached.get('params') != params:
        RAW.mkdir(parents=True, exist_ok=True)
        cached = {'params': params, 'response': fetch(url, params, post)}
        path.write_text(json.dumps(cached), encoding='utf-8')
    return cached['response']


def open_meteo_hourly(url, variables, raw_json):
    """Hourly Open-Meteo series for every camera over the CCTV date range (one request for all cameras)."""
    tz = 'Asia/Bangkok'
    cams = pd.read_csv(ROOT / 'data' / 'cameras.csv', dtype={'camera_id': str})
    ts = pd.read_parquet(ROOT / 'data' / 'cctv_clean.parquet', columns=['timestamp']).timestamp
    params = dict(latitude=','.join(map(str, cams.lat)), longitude=','.join(map(str, cams.lon)),
                  start_date=str(ts.min().date()), end_date=str(ts.max().date()),
                  hourly=','.join(variables), timezone=tz)

    data = cached_json(raw_json, url, params)
    assert len(data) == len(cams), 'API returned a different number of locations'
    df = pd.concat([
        pd.DataFrame(loc['hourly']).assign(camera_id=cid, grid_lat=loc['latitude'], grid_lon=loc['longitude'])
        for cid, loc in zip(cams.camera_id, data)])  # same order as the request
    df['time'] = pd.to_datetime(df.time).dt.tz_localize(tz)
    df = df[['camera_id', 'time', *variables, 'grid_lat', 'grid_lon']].reset_index(drop=True)

    hours = ((ts.max().floor('D') - ts.min().floor('D')).days + 1) * 24
    assert len(df) == len(cams) * hours, f'expected {len(cams) * hours} rows, got {len(df)}'
    assert not df[variables].isna().any().any(), 'missing values'
    return df
