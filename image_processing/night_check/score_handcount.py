"""How well YOLO counts, scored against the human hand count -> data/derived/handcount_check.csv

Reads to_label.csv (the 160 images) and the hand-count CSVs downloaded from label.html, joins YOLO's count
for the same image (data/cctv_clean.parquet) and each camera's group (data/derived/camera_evening.parquet).
One row per time slot x place: n images, human total, YOLO total, found (= YOLO / human), MAE, correlation.
Also writes handcount_images.csv (rel_path, human): the per-image hand count, shown under dashboard photos.
'night_over_midday' rows hold found(19-20 h) / found(10-16 h): what evening_kept is multiplied by.

Run from anywhere: python image_processing/night_check/score_handcount.py
"""
import sys
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import features as F   # noqa: E402

HERE = Path(__file__).resolve().parent
# shortcut: one counter so far; add teammates' files here (images counted twice are averaged)
HANDCOUNTS = ['handcount_np_1of1_v2.csv']   # v1 (handcount_np_1of1.csv) was rushed, 4 s per image: not used
NFC = lambda s: unicodedata.normalize('NFC', s)


def score(d):
    return pd.Series(dict(n=len(d), human=d.human.sum(), yolo=d.yolo.sum(), found=d.yolo.sum() / d.human.sum(),
                          mae=(d.yolo - d.human).abs().mean(), corr=d.yolo.corr(d.human)))


def main():
    items = pd.read_csv(HERE / 'to_label.csv', encoding='utf-8-sig', dtype={'camera_id': str})
    hc = pd.concat([pd.read_csv(HERE / f, encoding='utf-8-sig') for f in HANDCOUNTS])
    hc = hc[hc.flag.isna()].groupby('item', as_index=False)['count'].mean().rename(columns={'count': 'human'})
    yolo = pd.read_parquet(ROOT / 'data' / 'cctv_clean.parquet', columns=['rel_path', 'n_vehicles'])
    groups = pd.read_parquet(F.DERIVED / 'camera_evening.parquet', columns=['camera_id', 'near_rail'])
    for t in (items, yolo):
        t['rel_path'] = t.rel_path.map(NFC)   # Thai file names: one Unicode form for the join
    d = (items.drop(columns='group').merge(hc, on='item').merge(yolo.rename(columns={'n_vehicles': 'yolo'}), on='rel_path')
         .merge(groups, on='camera_id'))
    assert len(d) == len(hc), 'an image is missing from cctv_clean or camera_evening'

    d['slot'] = d.hour.map(lambda h: '19-20 h' if h in F.EVENING_HOURS else 'midday 10-16 h' if h in F.MIDDAY_HOURS else 'other')
    d['place'] = d.near_rail.map({True: 'near rail', False: 'far from rail'})
    rows = []
    for slot in ['all', 'midday 10-16 h', '19-20 h']:
        s = d if slot == 'all' else d[d.slot == slot]
        for place in ['all', 'near rail', 'far from rail']:
            rows.append(dict(slot=slot, place=place, **score(s if place == 'all' else s[s.place == place])))
    out = pd.DataFrame(rows)
    ratio = out[out.slot == '19-20 h'].set_index('place').found / out[out.slot == 'midday 10-16 h'].set_index('place').found
    out = pd.concat([out, ratio.rename('found').reset_index().assign(slot='night_over_midday')], ignore_index=True)
    out.to_csv(F.DERIVED / 'handcount_check.csv', index=False)
    d[['rel_path', 'human']].to_csv(F.DERIVED / 'handcount_images.csv', index=False)
    assert abs(score(pd.DataFrame(dict(human=[4, 6], yolo=[2, 3]))).found - 0.5) < 1e-9
    print(f'{len(d)} images scored against {len(HANDCOUNTS)} hand-count file(s) -> {F.DERIVED / "handcount_check.csv"}')
    print(out.round(2).to_string(index=False))


if __name__ == '__main__':
    main()
