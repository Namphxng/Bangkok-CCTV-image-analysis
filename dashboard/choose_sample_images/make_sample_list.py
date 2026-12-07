"""Choose the images the dashboard shows -> dashboard/sample_list.csv (for the Colab copy)
and data/derived/sample_images.parquet (same rows + YOLO boxes, read by the dashboard).

- hourly: per camera x hour 06-20, the weekday image whose n_vehicles is closest to that camera-hour's weekday mean
  (a typical moment, not a random one)
- anomaly: every image in data/derived/anomalies.parquet
The images themselves are copied out of cctv_images.zip on Colab (see the cell printed at the end).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import pandas as pd   # noqa: E402
from src import features as F   # noqa: E402

OUT = Path(__file__).resolve().parents[1] / 'sample_list.csv'
OUT_BOXES = F.DERIVED / 'sample_images.parquet'

df = F.load_clean()
d = df[df.hour.isin(F.HOURS) & (df.day_type == 'weekday')].copy()
d['gap'] = (d.n_vehicles - d.groupby(['camera_id', 'hour']).n_vehicles.transform('mean')).abs()
hourly = d.sort_values(['gap', 'timestamp']).groupby(['camera_id', 'hour']).head(1).assign(kind='hourly')

an = F.anomalies(df)
anom = df[df.rel_path.isin(an.rel_path)].assign(kind='anomaly')

pick = pd.concat([hourly, anom]).drop_duplicates('rel_path')[['rel_path', 'camera_id', 'hour', 'timestamp', 'n_vehicles', 'kind', 'size_bytes', 'boxes']]
# path inside dashboard/sample_images/: <camera_id>/<filename>
pick['sample_path'] = pick.camera_id + '/' + pick.rel_path.str.rsplit('/', n=1).str[-1]
assert pick.sample_path.is_unique
pick = pick.sort_values(['camera_id', 'hour', 'kind'])
pick.drop(columns='boxes').to_csv(OUT, index=False, encoding='utf-8')
pick.drop(columns='size_bytes').to_parquet(OUT_BOXES, index=False)

missing = 100 * len(F.HOURS) - len(hourly)
print(f'{len(pick)} images ({(pick.kind == "hourly").sum()} hourly, {(pick.kind == "anomaly").sum()} anomaly only), '
      f'~{pick.size_bytes.sum() / 1e6:.0f} MB | camera-hours with no weekday image: {missing}')
print('Wrote', OUT.relative_to(ROOT), 'and', OUT_BOXES.relative_to(ROOT))
