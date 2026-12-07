"""Static OpenStreetMap features per camera -> data/external/osm_features.parquet

Source: Overpass API (https://overpass-api.de/api/interpreter), two POST queries, raw answers cached in
data/external/osm_roads.json and osm_pois.json (re-downloaded only if cameras.csv changes).

Features:
- road_class / road_name: highest-ranked OSM `highway` within ROAD_RADIUS_M of the camera
  (cameras sit at intersections, so the biggest road there wins). Elevated roads (bridge=viaduct,
  i.e. expressways and flyovers) are skipped: BMA cameras film the street below them.
- nearest_station / dist_station_m: nearest `railway=station` (BTS, MRT, ARL, SRT Red Line and SRT stations)
- n_school_500m, n_mall_1km: count of `amenity=school` / `shop=mall` within that distance
- n_large_mall_1km: malls whose mapped outline covers >= LARGE_MALL_M2 (a third query, `out bb`, cached in
  osm_mall_bounds.json). Malls mapped as a single point have no size and count as small.
Also writes osm_points.parquet (every station / school / mall with lat, lon, name, large) for the dashboard map.

Run from anywhere: python scraping/osm.py
"""
import numpy as np
import pandas as pd

from common import RAW, ROOT, cached_json

URL = 'https://overpass-api.de/api/interpreter'
OUT = RAW / 'osm_features.parquet'
ROAD_RADIUS_M = 100  # 22 cameras are geocoded / 6 estimated, often 50-100 m off the road
ROAD_RANK = ['motorway', 'trunk', 'primary', 'secondary', 'tertiary', 'unclassified', 'residential']
LARGE_MALL_M2 = 10_000  # 1 ha site: above it Central / The Mall / Siam Center, below it community malls and plazas
POIS = {'station': '["railway"="station"]', 'school': '["amenity"="school"]', 'mall': '["shop"="mall"]'}


def haversine_m(lat1, lon1, lat2, lon2):
    """Distance matrix in metres between points (lat1, lon1) and (lat2, lon2) (broadcasts)."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6_371_000 * 2 * np.arcsin(np.sqrt(a))


def road_features(cams):
    # One query: a marker element per camera, followed by the roads around it.
    road_re = '^(' + '|'.join(ROAD_RANK) + ')$'  # *_link ramps say nothing about the street filmed
    blocks = ''.join(f'make cam cid="{c.camera_id}";out;'
                     f'way(around:{ROAD_RADIUS_M},{c.lat},{c.lon})["highway"~"{road_re}"]["bridge"!="viaduct"];out tags;'
                     for c in cams.itertuples())
    elements = cached_json(RAW / 'osm_roads.json', URL, {'data': f'[out:json][timeout:300];{blocks}'}, post=True)['elements']

    best, cid = {}, None
    for e in elements:
        if e['type'] == 'cam':
            cid = e['tags']['cid']
            continue
        t = e['tags']
        rank = ROAD_RANK.index(t['highway'])
        if cid not in best or rank < best[cid][0]:
            best[cid] = (rank, ROAD_RANK[rank], t.get('name:en') or t.get('name'))
    return pd.DataFrame([(k, v[1], v[2]) for k, v in best.items()], columns=['camera_id', 'road_class', 'road_name'])


def area_bbox(cams, pad=0.05):  # ~5 km around the camera extent, so the nearest station is never cut off
    return f'{cams.lat.min() - pad},{cams.lon.min() - pad},{cams.lat.max() + pad},{cams.lon.max() + pad}'


def bounds_m2(b):
    # shortcut: bounding-box area, up to ~2x the true footprint for a rotated outline; fine for a 1 ha cut-off
    return (b['maxlat'] - b['minlat']) * 111_195 * (b['maxlon'] - b['minlon']) * 111_195 * np.cos(np.radians(b['minlat']))


def large_mall_ids(cams):
    query = f'[out:json][timeout:120];nwr["shop"="mall"]({area_bbox(cams)});out ids bb;'
    elements = cached_json(RAW / 'osm_mall_bounds.json', URL, {'data': query}, post=True)['elements']
    return {(e['type'], e['id']) for e in elements if 'bounds' in e and bounds_m2(e['bounds']) >= LARGE_MALL_M2}


def poi_features(cams):
    bbox = area_bbox(cams)
    query = '[out:json][timeout:300];(' + ''.join(f'nwr{f}({bbox});' for f in POIS.values()) + ');out tags center;'
    elements = cached_json(RAW / 'osm_pois.json', URL, {'data': query}, post=True)['elements']

    rows = []
    for e in elements:
        t, pt = e['tags'], e.get('center', e)  # ways/relations carry a center, nodes their own lat/lon
        kind = 'station' if t.get('railway') == 'station' else 'school' if t.get('amenity') == 'school' else 'mall'
        rows.append((kind, pt['lat'], pt['lon'], t.get('name:en') or t.get('name'), (e['type'], e['id'])))
    pois = pd.DataFrame(rows, columns=['kind', 'lat', 'lon', 'name', 'key'])
    large = large_mall_ids(cams)

    out = pd.DataFrame({'camera_id': cams.camera_id})
    for kind, g in pois.groupby('kind'):
        d = haversine_m(cams.lat.values[:, None], cams.lon.values[:, None], g.lat.values[None], g.lon.values[None])
        if kind == 'station':
            out['nearest_station'] = g.name.values[d.argmin(1)]
            out['dist_station_m'] = d.min(1).round()
        elif kind == 'school':
            out['n_school_500m'] = (d <= 500).sum(1)
        else:
            out['n_mall_1km'] = (d <= 1000).sum(1)
            out['n_large_mall_1km'] = (d[:, g.key.isin(large).values] <= 1000).sum(1)
    print(pois.kind.value_counts().to_dict(), 'POIs in bbox')
    pois.assign(large=pois.key.isin(large)).drop(columns='key').to_parquet(RAW / 'osm_points.parquet', index=False)
    return out


def main():
    cams = pd.read_csv(ROOT / 'data' / 'cameras.csv', dtype={'camera_id': str})
    feats = poi_features(cams).merge(road_features(cams), on='camera_id', how='left')
    assert len(feats) == len(cams) and feats.camera_id.is_unique
    feats.to_parquet(OUT, index=False)

    print(f'{len(feats)} cameras -> {OUT}')
    print('road_class:', feats.road_class.value_counts(dropna=False).to_dict())
    print(feats.describe().round(0).to_string())


if __name__ == '__main__':
    # self-check: 1° of latitude ≈ 111.2 km
    assert abs(haversine_m(13, 100, 14, 100) - 111_195) < 50
    assert abs(bounds_m2(dict(minlat=0, maxlat=0.001, minlon=0, maxlon=0.001)) - 12_364) < 1  # ~111 m x 111 m at the equator
    main()
