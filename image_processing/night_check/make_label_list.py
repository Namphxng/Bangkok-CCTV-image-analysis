"""Images for the human hand count -> image_processing/night_check/to_label.csv

Set A (100): the existing validation images (image_processing/validation/images/), recounted by people
             without seeing YOLO's boxes or the earlier labels. Gives YOLO's day / night accuracy.
Set B (60):  10 'Rail + big mall' and 10 'Neither' cameras not yet in the validation set (or least covered),
             each with a weekday 19:00 image, a 20:00 image and one midday (10-16 h) image, taken from
             dashboard/sample_images/ (already local). Gives the night detection rate per group,
             to correct the evening finding.
Also writes to_label.js (the same list, without group or hour, so counting stays blind) for label.html.
Set B images are the dashboard's "typical" frames (closest to that hour's average count), not random ones.

Run from anywhere: python image_processing/night_check/make_label_list.py
"""
import json
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import features as F   # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / 'to_label.csv'
GROUPS = ['Rail + big mall', 'Neither']
PER_GROUP, SEED, N_OVERLAP = 10, 0, 10


def local(rel):
    """Path relative to this folder (where the counting page lives), in whichever Unicode form exists on disk."""
    for form in ('NFC', 'NFD'):   # zip tools may store Thai names in either form
        q = unicodedata.normalize(form, rel)
        if (HERE / q).exists():
            return q
    raise FileNotFoundError(rel)


def main():
    val = pd.read_csv(ROOT / 'image_processing' / 'validation' / 'labels_template.csv', encoding='utf-8-sig',
                      dtype={'camera_id': str})
    ev = pd.read_parquet(F.DERIVED / 'camera_evening.parquet')[['camera_id', 'group']]
    samples = pd.read_parquet(F.DERIVED / 'sample_images.parquet').query("kind == 'hourly'")
    rng = np.random.default_rng(SEED)

    a = val.merge(ev, on='camera_id', how='left').assign(
        set='A', image=lambda d: [local('../validation/images/' + f) for f in d.image_file], slot=lambda d: np.where(d.hour >= 19, 'evening', 'other'))

    in_val = val.camera_id.value_counts()
    rows = []
    for group in GROUPS:
        cams = ev[ev.group == group].camera_id
        cams = cams.to_frame().assign(n_val=cams.map(in_val).fillna(0), tie=rng.random(len(cams)))
        for cid in cams.sort_values(['n_val', 'tie']).camera_id.head(PER_GROUP):   # uncovered cameras first
            s = samples[samples.camera_id == cid]
            midday = int(rng.choice(s[s.hour.between(10, 16)].hour.unique()))
            for hour, slot in [(19, 'evening'), (20, 'evening'), (midday, 'midday')]:
                r = s[s.hour == hour]
                assert len(r) == 1, (cid, hour)
                rows.append(dict(set='B', camera_id=cid, group=group, hour=hour, slot=slot,
                                 rel_path=r.rel_path.item(), image=local('../../dashboard/sample_images/' + r.sample_path.item())))
    b = pd.DataFrame(rows)

    out = pd.concat([a[['set', 'camera_id', 'group', 'hour', 'slot', 'rel_path', 'image']], b], ignore_index=True)
    out = out.sample(frac=1, random_state=SEED).reset_index(drop=True)   # mixed order: no counting in runs of one camera
    out.insert(0, 'item', range(1, len(out) + 1))
    out['overlap'] = out.item.isin(rng.choice(out.item, N_OVERLAP, replace=False))   # counted by two people
    out.to_csv(OUT, index=False, encoding='utf-8-sig')
    items = out[['item', 'image', 'overlap', 'rel_path']].to_dict('records')   # a <script> loads from disk; fetch() of a CSV doesn't
    (HERE / 'to_label.js').write_text('const ITEMS = ' + json.dumps(items, ensure_ascii=False) + ';\n', encoding='utf-8')

    assert out.rel_path.is_unique and len(b) == 3 * PER_GROUP * len(GROUPS)
    print(f'{len(out)} images -> {OUT}')
    print(pd.crosstab([out.set, out.group], out.slot))


if __name__ == '__main__':
    main()
