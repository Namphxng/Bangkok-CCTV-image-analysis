"""Camera coordinates -> data/cameras.csv (camera_id, lat, lon, name, source, note).

Our 100 camera IDs and Thai names come from the image filenames (data/cctv_clean.parquet). Locations, in this order:
1. bma_exact          the camera is on bmatraffic.com: the home page writes every camera into a JavaScript array
                      `var locations = [[id, thai name, english name, ..., lat, lon, ...], ...]`, parsed here.
2. bma_same_location  the ID is gone from the site, but another BMA camera films the same footbridge/intersection.
3. osm_geocode        a place in the camera name (intersection, school, hospital, soi) searched on OpenStreetMap
                      Nominatim, limited to Bangkok, 1 request per second.
4. manual_estimate    Nominatim found nothing or the wrong place: estimated from nearby cameras and roads.

Steps 2-4 were matched by hand (filenames cut names at ~27 characters, so automatic matching picked wrong places);
the decisions are the three tables below. Every Nominatim result was checked against nearby BMA cameras.

Raw downloads are saved untouched in data/external/ and never downloaded again while they exist:
bmatraffic_index.html (the page) and nominatim_cameras.json (query -> results). Delete them to fetch fresh copies.

Run: python scraping/cameras.py
"""
import ast
import json
import re
import time

import pandas as pd
import requests

from common import HEADERS, RAW, ROOT

BMA_URL = 'http://www.bmatraffic.com/'   # the site refuses HTTPS
NOMINATIM_URL = 'https://nominatim.openstreetmap.org/search'
BANGKOK_VIEWBOX = '100.30,13.95,100.95,13.50'   # lon/lat box around Bangkok: keeps same-named places elsewhere out
OUT = ROOT / 'data' / 'cameras.csv'

# our camera -> BMA camera at the same footbridge / intersection
SAME_LOCATION = {'194': '195', '206': '207', '212': '1793', '230': '229', '432': '1667', '569': '1423',
                 '1063': '233', '1071': '1107', '1361': '70'}

# our camera -> Nominatim query (place name taken from the camera name, spelling fixed where needed)
GEOCODE = {'82': 'ซอยราชปรารภ 3', '150': 'โรงเรียนสามเสนวิทยาลัย', '178': 'โรงพยาบาลพญาไท 2',
           '179': 'โรงพยาบาลพญาไท 2', '196': 'แม็คโคร สาทร', '228': 'โรงพยาบาลกลาง', '250': 'ซอยเพชรบุรี 38',
           '251': 'วัดดิสหงษาราม', '370': 'แยกเทเวศร์', '371': 'แยกเทเวศร์', '411': 'ถนนพระอาทิตย์',
           '412': 'ถนนพระอาทิตย์', '413': 'ถนนตะนาว', '414': 'สะพานพระพุทธยอดฟ้า', '500': 'แยกมิตรสัมพันธ์',
           '542': 'แยกหลังสวน', '576': 'แยกบางลำพู', '619': 'แยกอังรีดูนังต์', '1060': 'โรงเรียนสายปัญญา',
           '1362': 'แยกสามเสน', '1589': 'แยกแม้นศรี', '1804': 'ซอยอ่อนนุช 33'}

# our camera -> (lat, lon, note): no reliable match anywhere, placed from nearby cameras and roads
MANUAL = {'32': (13.7225, 100.486, 'Bang Yi Ruea intersection, low confidence'),
          '68': (13.747, 100.5075, 'Bangkok Bank Worachak, low confidence'),
          '75': (13.6995, 100.541, 'Ratchada-Narathiwat intersection, low confidence'),
          '256': (13.7503, 100.544, 'between Pratunam and Phetchaburi 35 (BMA 254), low confidence'),
          '556': (13.781, 100.509, 'Wachira intersection, low confidence'),
          '938': (13.75, 100.633, 'Ramkhamhaeng x Rama 9, low confidence')}


def our_cameras():
    """camera_id + Thai name, from filenames like '1028_<name>_20260825_060012.jpg'."""
    f = pd.read_parquet(ROOT / 'data' / 'cctv_clean.parquet', columns=['camera_id', 'filename']).drop_duplicates('camera_id')
    f['name'] = f.filename.str.replace(r'^\d+_', '', regex=True).str.replace(r'_\d{8}_\d{6}\.jpg$', '', regex=True)
    return f[['camera_id', 'name']].astype({'camera_id': str})


def bma_locations():
    """{camera_id: row} from the BMA home page's `var locations = [...]` array. Row [1] = Thai name, [5] lat, [6] lon."""
    page = RAW / 'bmatraffic_index.html'
    if not page.exists():
        r = requests.get(BMA_URL, headers=HEADERS, timeout=60)
        r.raise_for_status()
        RAW.mkdir(parents=True, exist_ok=True)
        page.write_bytes(r.content)
    html = page.read_text(encoding='utf-8', errors='replace')
    array = re.search(r'var\s+locations\s*=\s*(\[.*?\]);', html, re.S)
    assert array, 'camera array not found: the page layout changed'
    return {str(row[0]): row for row in ast.literal_eval(array.group(1))}


def nominatim(queries):
    """{query: results}; only queries missing from the cache are sent, 1 per second (Nominatim's usage policy)."""
    path = RAW / 'nominatim_cameras.json'
    cache = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    for q in sorted(set(queries) - set(cache)):
        r = requests.get(NOMINATIM_URL, headers=HEADERS, timeout=60, params=dict(
            q=q, format='jsonv2', limit=1, countrycodes='th', viewbox=BANGKOK_VIEWBOX, bounded=1))
        r.raise_for_status()
        cache[q] = r.json()
        path.write_text(json.dumps(cache, ensure_ascii=False), encoding='utf-8')
        time.sleep(1)
    return cache


def locate(cams, bma, geo):
    rows = []
    for cid in cams.camera_id:
        if cid in bma:
            b = bma[cid]; rows.append((b[5], b[6], 'bma_exact', None))
        elif cid in SAME_LOCATION:
            b = bma[SAME_LOCATION[cid]]; rows.append((b[5], b[6], 'bma_same_location', f'BMA camera {b[0]}: {b[1]}'))
        elif cid in GEOCODE:
            hit = geo[GEOCODE[cid]]
            assert hit, f'Nominatim found nothing for camera {cid} ({GEOCODE[cid]})'
            rows.append((round(float(hit[0]['lat']), 5), round(float(hit[0]['lon']), 5), 'osm_geocode',
                         hit[0]['display_name'][:60]))
        elif cid in MANUAL:
            rows.append((*MANUAL[cid][:2], 'manual_estimate', MANUAL[cid][2]))
        else:
            raise ValueError(f'camera {cid} has no location: add it to one of the tables')
    out = cams.assign(**dict(zip(['lat', 'lon', 'source', 'note'], zip(*rows))))
    return out.sort_values('camera_id', key=lambda s: s.astype(int))[['camera_id', 'lat', 'lon', 'name', 'source', 'note']]


if __name__ == '__main__':
    cams, bma = our_cameras(), bma_locations()
    assert not set(SAME_LOCATION) & set(bma), 'a SAME_LOCATION camera is back on the BMA site: drop it from the table'
    out = locate(cams, bma, nominatim(GEOCODE.values()))
    assert out.lat.between(13.5, 14.0).all() and out.lon.between(100.3, 100.95).all(), 'a camera lies outside Bangkok'
    out.to_csv(OUT, index=False, encoding='utf-8-sig')
    print(f'{len(out)} cameras -> {OUT.relative_to(ROOT)} |', out.source.value_counts().to_dict(),
          f'| BMA page lists {len(bma)} cameras')
