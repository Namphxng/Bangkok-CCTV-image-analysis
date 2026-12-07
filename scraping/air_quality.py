"""Hourly PM2.5 / PM10 / NO2 / CO for every camera -> data/external/air_quality.parquet

Source: Open-Meteo air-quality API (CAMS global model, free, no key), same request style as weather.py.

Why not Air4Thai (Pollution Control Dept.)? Its history endpoint
https://air4thai.com/forweb/getHistoryData.php?stationID=05t&param=PM25&type=hr&sdate=...&edate=...
only returned hourly data from 1 Sep 2026 onward when checked on 13 Nov 2026: every Bangkok station
gave an empty `data` list for our CCTV window (25-31 Aug 2026). So we use modelled values instead.

Values are instant at hour H (no shift needed when joining on ts_hour).

Run from anywhere: python scraping/air_quality.py
"""
from common import RAW, open_meteo_hourly

RAW_JSON = RAW / 'openmeteo_air_quality.json'
OUT = RAW / 'air_quality.parquet'
URL = 'https://air-quality-api.open-meteo.com/v1/air-quality'
VARS = ['pm2_5', 'pm10', 'nitrogen_dioxide', 'carbon_monoxide']  # all µg/m³; NO2/CO are traffic exhaust markers


def main():
    aq = open_meteo_hourly(URL, VARS, RAW_JSON)
    aq.to_parquet(OUT, index=False)

    cells = aq[['grid_lat', 'grid_lon']].drop_duplicates()
    print(f'{len(aq)} rows ({aq.time.min()} to {aq.time.max()}) -> {OUT}')
    print(f'{len(cells)} distinct grid cells | PM2.5 {aq.pm2_5.min():.1f}-{aq.pm2_5.max():.1f} µg/m³, '
          f'mean {aq.pm2_5.mean():.1f}')


if __name__ == '__main__':
    main()
