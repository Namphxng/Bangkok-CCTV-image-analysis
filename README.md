# Bangkok CCTV Traffic Analysis

Data Science project (2190513, Chula ISE, 2026/1).

We turn **61,319 images from 100 Bangkok (BMA) traffic cameras** (one every ~10 min, 25–31 Aug 2026, 06:00–21:00) into a table of vehicle counts with YOLO, add scraped weather, air-quality and map data, find patterns by place and time of day, and show them in a Streamlit dashboard.

How the project was built step by step, including the YOLO tests and the fine-tune, is in [project_history.md](project_history.md).

## Pipeline

```
 CCTV images (Drive, 1.5 GB)
        │
        ▼
 Image cleaning + vehicle counting   Colab, GPU: clean images → YOLO11m counts ──► data/cctv_clean.parquet
                                                                                  │
 Web scraping + join                 local: camera locations, weather, PM2.5, OSM ──► data/derived/cctv_enriched.parquet
                                                                                  │
 Traffic analysis                    local: analysis notebook ──► data/derived/*.parquet (summary tables)
                                                                                  │
 Dashboard                           local: Streamlit app ◄──────────────────────┘  (+ 1,697 sample images)
```

## Quick start: run the dashboard

Live: https://bangkok-cctv-image-analysis-acgtdkconcmaue7kpwituw.streamlit.app

Needs Python 3.11+.

```bash
pip install -r requirements.txt
streamlit run dashboard/app_v2.py
```

It opens at http://localhost:8501. Everything it needs is already in the folder; nothing has to be re-run first.

## Code structure

Folders follow the order the work was done (step 1 to 4); each step uses the output of the one before.

```
image_processing/         step 1, Colab (needs the images and a GPU): clean images, count vehicles with YOLO
  1_clean_and_count.ipynb   cleaning rules + first YOLO run
  2_yolo_tuning.ipynb       YOLO settings sweep; the final counts come from here
  3_yolo_finetune.ipynb     fine-tune attempt (not used, see history)
  validation/               100 validation images + their first (Gen AI-drafted) labels, used for tuning
  night_check/              human hand count: label.html (counting page), make_label_list.py, score_handcount.py
  tuning_results/           sweep results and the chosen settings
  finetune_labels/          the 191 labelled images for the fine-tune
scraping/                 step 2, local: one script per web source
  common.py                 shared download, retry and cache code
  cameras.py                camera coordinates: BMA site + Nominatim + hand-checked matches → data/cameras.csv
  weather.py                Open-Meteo hourly weather       → data/external/weather.parquet
  air_quality.py            Open-Meteo CAMS PM2.5/PM10/NO2  → data/external/air_quality.parquet
  osm.py                    OpenStreetMap Overpass: road class, nearest rail station, schools, malls
  join_external.py          CCTV table + all sources        → data/derived/cctv_enriched.parquet
  bma_locations_console.js  browser-console helper to export the BMA camera list
analysis/                 step 3, local
  traffic_analysis.ipynb    time patterns, hotspots, clusters, anomalies, rain, PM2.5, roads
  view_clean_data.ipynb     quick look at the clean table
dashboard/                step 4, local
  app_v2.py                 the dashboard (3 pages: the finding, Bangkok's week, explore); this is the deployed version
  app.py                    first version (story, explore, details); app_v2.py imports its tables, helpers and Explore page, so keep it
  sample_images/            1,697 images shown on the Explore page
  choose_sample_images/     picks those images and copies them out of the Drive zip (Colab)
  dashboard_findings.md     what each graph of app_v2.py shows, with numbers (notes for the script and slides)
src/features.py           shared loading and analysis functions (used by steps 3 and 4)
data/
  cameras.csv               camera_id, lat, lon, name, how the location was found
  cctv_clean.parquet        one row per kept image: time, quality, vehicle count, YOLO boxes
  cctv_all_flags.parquet    every image incl. dropped ones, with the cleaning flags
  cleaning_report.csv       images dropped per rule
  external/                 raw scraped data, saved untouched
  derived/                  tables built by the join, the analysis and the dashboard scripts
project_history.md        how the project was built
requirements.txt
```

On Google Drive the Colab files still live in `MyDrive/ds_project/c1/` (the notebooks read and write there).

## Re-running each part

| Part | Where | How |
|---|---|---|
| Image cleaning + vehicle counting | Colab (GPU) | Run `image_processing/1_clean_and_count.ipynb`, then `image_processing/2_yolo_tuning.ipynb`; copy `cctv_clean.parquet`, `cctv_all_flags.parquet`, `cleaning_report.csv` from Drive into `data/` |
| Web scraping | local | `python scraping/cameras.py` first, then `weather.py`, `air_quality.py`, `osm.py`, then `join_external.py` (downloads are cached; delete a file in `data/external/` to fetch it again) |
| Traffic analysis | local | Run all cells in `analysis/traffic_analysis.ipynb` (writes `data/derived/`) |
| Dashboard images | local + Colab | `python dashboard/choose_sample_images/make_sample_list.py`, then run `colab_copy_samples.py` in Colab and unzip the result into `dashboard/sample_images/` |
| Dashboard | local | `streamlit run dashboard/app_v2.py` (first version: `dashboard/app.py`) |

## Things to know about the data

- **7 days only, 06:00–21:00.** Compare cameras and hours of the day; weekday vs weekend rests on one weekend.
- **YOLO counts high by day and low after dark.** Against a human hand count of 159 images it gives 1.16× the true count at midday and 0.81× at 19–20 h, the same near rail and far from it. So every night-to-day ratio is about ×1.4 too low, but the gap between groups holds.
- **Only total vehicles are analysed.** Vehicle type (car / motorcycle / bus / truck) is too unreliable on these 352×288 images.
- Weather and PM2.5 are model data on coarse grids (9 and 5 cells), not street sensors.
