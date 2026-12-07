# Colab cell: copy the dashboard images listed in sample_list.csv out of cctv_images.zip
# -> MyDrive/ds_project/c1/dashboard_samples.zip (~44 MB). Upload dashboard/sample_list.csv to MyDrive/ds_project/c1/ first.
import sys, shutil, zipfile, unicodedata
from pathlib import Path
import pandas as pd

if 'google.colab' in sys.modules:
    from google.colab import drive
    drive.mount('/content/drive')
DRIVE_DIR = Path(globals().get('DRIVE_DIR', '/content/drive/MyDrive/ds_project/c1'))   # Drive folder (old name kept)
OUT = Path(globals().get('OUT', '/content/dashboard_samples.zip'))

want = pd.read_csv(DRIVE_DIR / 'sample_list.csv', dtype={'camera_id': str})
key = lambda p: unicodedata.normalize('NFC', '/'.join(p.split('/')[-2:]))   # <camera folder>/<filename>
need = dict(zip(want.rel_path.map(key), want.sample_path))

found = set()
with zipfile.ZipFile(DRIVE_DIR / 'cctv_images.zip') as src, zipfile.ZipFile(OUT, 'w', zipfile.ZIP_STORED) as dst:
    for info in src.infolist():
        name = info.filename
        if not info.flag_bits & 0x800:   # zip made without the UTF-8 flag: Thai names arrive as cp437
            try:
                name = name.encode('cp437').decode('utf-8')
            except UnicodeError:
                pass
        k = key(name)
        if k in need and k not in found:
            dst.writestr(need[k], src.read(info))
            found.add(k)

missing = [k for k in need if k not in found]
print(f'copied {len(found)} / {len(need)} images | missing {len(missing)}', missing[:3])
if 'google.colab' in sys.modules:
    shutil.copy(OUT, DRIVE_DIR / OUT.name)
    print('Saved', DRIVE_DIR / OUT.name, f'({OUT.stat().st_size / 1e6:.0f} MB)')
