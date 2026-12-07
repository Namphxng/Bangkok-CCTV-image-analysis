"""Hourly weather for every camera -> data/external/weather.parquet

Source: Open-Meteo historical archive API (free, no key). One request covers all cameras:
the API takes comma-separated latitude/longitude lists and returns one block per location.
The raw response is cached in data/external/openmeteo_weather.json and re-downloaded only
if the request changes (e.g. data/cameras.csv was edited).

Joining note: precipitation/rain at hour H is the total of the PRECEDING hour (H-1 to H),
so CCTV images with ts_hour = H-1 should get that value. Temperature etc. are instant values at H.

Run from anywhere: python scraping/weather.py
"""
from common import RAW, open_meteo_hourly

RAW_JSON = RAW / 'openmeteo_weather.json'
OUT = RAW / 'weather.parquet'
URL = 'https://archive-api.open-meteo.com/v1/archive'
VARS = ['precipitation', 'rain', 'temperature_2m', 'relative_humidity_2m', 'cloud_cover', 'weather_code']


def main():
    weather = open_meteo_hourly(URL, VARS, RAW_JSON)
    weather.to_parquet(OUT, index=False)

    cells = weather[['grid_lat', 'grid_lon']].drop_duplicates()
    rain = weather.groupby('camera_id').precipitation.sum()
    print(f'{len(weather)} rows ({weather.time.min()} to {weather.time.max()}) -> {OUT}')
    print(f'{len(cells)} distinct grid cells | total rain per camera: {rain.min():.1f}-{rain.max():.1f} mm')


if __name__ == '__main__':
    main()
