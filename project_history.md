# Project history

How the project was built, in the order we did it: what we tried, what worked, what we dropped, and which parts ran in Google Colab. For the code layout see the [README](README.md).

## Where each part runs

The images (61,319 files, ~1.5 GB) live on Google Drive and YOLO needs a GPU, so everything that touches the images runs in **Colab**. Everything else uses the small tables and runs **locally** in VS Code.

| Part | Where | Why | Input → output |
|---|---|---|---|
| `image_processing/1_clean_and_count.ipynb` | Colab, GPU | needs every image + GPU | `MyDrive/cctv_images/` → `MyDrive/ds_project/c1/cctv_clean.parquet`, `cctv_all_flags.parquet`, `cleaning_report.csv` |
| `image_processing/2_yolo_tuning.ipynb` | Colab, GPU | re-runs YOLO on every image | validation labels + images → sweep results, rebuilt parquets |
| `image_processing/3_yolo_finetune.ipynb` | Colab, GPU | model training | `image_processing/finetune_labels/labelled.zip` → `yolo11_bkk.pt` |
| Dashboard images `colab_copy_samples.py` | Colab | reads the 1.5 GB zip on Drive | `cctv_images.zip` + `sample_list.csv` → `dashboard_samples.zip` (44 MB) |
| `scraping/` (all scripts + join) | local | small API downloads | → `data/external/`, `data/derived/cctv_enriched.parquet` |
| `analysis/traffic_analysis.ipynb` | local | tables only | → `data/derived/*.parquet` |
| `dashboard/app_v2.py` (+ `app.py`) | local | tables + 1,697 images | → the dashboard |

**Moving files between Drive and the project folder:** after each Colab run, download the outputs from `MyDrive/ds_project/c1/` into `data/` (parquets, cleaning report) or `image_processing/tuning_results/` (sweep results). In the other direction, upload edited notebooks, `image_processing/finetune_labels/labelled.zip` and `dashboard/sample_list.csv` to the same Drive folder before running them in Colab.

## 1. Starting point

- **Given:** CCTV images from 100 BMA traffic cameras, one image every ~10 min, Tue 25 – Mon 31 Aug 2026, 06:00–21:00 only. Images are small (352×288 px).
- **Goal:** turn the images into data, add 3+ scraped sources, analyse traffic by place and time, build a dashboard, and present it in a 15-minute video (deadline 10 Dec 2026).

## 2. Cleaning and the first YOLO run (Colab)

1. Copied the images from Drive to the Colab disk first. Reading 62k small files from mounted Drive is very slow; the copy takes 20–40 min and is skipped on a re-run.
2. Built an inventory: camera from the folder name, timestamp from the filename.
3. Measured image quality (brightness, contrast, sharpness, perceptual hash) and applied cleaning rules:

   | Rule | Images dropped |
   |---|---|
   | frozen feed (same image as the previous frame) | 1,016 |
   | blank / no signal | 504 |
   | tiny file | 504 (largely the same images as blank) |
   | unreadable, black, duplicate time | 0 |
   | **total dropped** | **1,501 (2.45 %)** → **59,818 kept** |

   Low-light (101) and blurry (546) images are flagged but kept.
4. Ran **YOLO11s** (COCO pre-trained, confidence 0.25, 640 px) and saved counts of car, motorcycle, bus and truck plus every box.

## 3. Checking YOLO against hand counts

To know how far to trust the counts, we built a validation set: **100 images, 50 by day and 50 in low light**, with the true number of each vehicle type per image (`image_processing/validation/`).

- These first labels were drafted with Gen AI (Claude, two passes over each image) to save time, and were used for the YOLO tuning below (state this in the Gen AI disclosure). They were later replaced by a human hand count for every accuracy number we report (section 4b).
- Result for the first model (test half): YOLO found only **50 % of vehicles** (59 % by day, 39 % in low light) and **13 % of motorcycles**.

The images are tiny: a motorcycle is a few pixels wide, and at night it is often just a headlight.

## 4. Tuning YOLO settings (Colab)

The validation set was split 50/50 into a **tune** half (used for every choice) and a **test** half (used once, at the end), each with the same day/low-light mix.

The sweep tried model size (11s / 11m / 11x) × input size (640 / 960) × low-light enhancement × test-time augmentation × confidence threshold × a separate, lower threshold for motorcycles.

- **Run 1** ranked settings by the error in the *total* count and picked yolo11x at 960 px. It over-counted by 11 % and still found only 37 % of motorcycles: missed motorcycles were hidden by extra cars, because only the total was scored.
- **Run 2** ranked by the error *per vehicle type* (`MAE_cls`), so those mistakes could no longer cancel. It picked **yolo11m, 640 px, confidence 0.10, motorcycle confidence 0.05** (10 ms per image).

| Test half, vs the Gen AI-drafted labels (superseded by 4b) | First run | Final (tuning run 2) |
|---|---|---|
| Vehicles found (count ÷ true) | 50 % | **85 %** (day 89 %, low light 79 %) |
| Mean absolute error per image | 4.94 | **2.66** |
| Correlation with true count | 0.68 | **0.88** |
| Motorcycles found | 13 % | 53 % (day 66 %, night 25 %) |

- We also tested multiplying counts by a correction factor; it made the test error worse, so it is not used.
- The final setting was re-run on all 59,818 images, and `cctv_clean.parquet` / `cctv_all_flags.parquet` were rebuilt (mean 10.65 vehicles per image). Results: `data/derived/yolo_validation.csv`, `image_processing/tuning_results/`.

## 4b. Human hand count (7 Dec)

A team member counted vehicles in **160 images** with `image_processing/night_check/label.html` (click each vehicle; no YOLO boxes shown): the 100 validation images plus 60 new ones from 10 'Rail + big mall' and 10 'Neither' cameras at 19 h, 20 h and midday (`make_label_list.py`). A first pass (4 s per image) missed about half the vehicles and was redone (10 s per image, 28 min); only the redo is used. 1 image was unusable.

`score_handcount.py` → `data/derived/handcount_check.csv`:

| YOLO ÷ hand count | All | Near rail | Far from rail |
|---|---|---|---|
| Midday 10–16 h | 1.16 | 1.18 | 1.13 |
| 19–20 h | 0.81 | 0.82 | 0.78 |
| Night ÷ midday | 0.70 | 0.70 | 0.69 |

Correlation 0.82, mean error 2.9 vehicles per image. YOLO counts high by day and low after dark, **by the same amount near rail and far**, so the evening finding is not a detection effect: every camera's `evening_kept` is about ×1.4 too low, and the gap between groups stays. Only one person counted, so the 10 overlap images have not been checked by a second counter.

## 5. Fine-tuning YOLO on our own images (Colab, not used)

Thresholds can't teach the COCO model that a Thai pickup is a car rather than a truck, or what a motorcycle looks like at night, so we tried fine-tuning.

1. Sampled 200 images from all 100 cameras, 60 % of them after dark where YOLO struggles most (`image_processing/finetune_labels/to_label_index.csv`).
2. Pre-drew boxes with yolo11x.
3. Corrected the boxes. Corrections were written as short edit commands (`image_processing/finetune_labels/corrections.txt`: delete box, change class, add box) and applied with `image_processing/finetune_labels/apply_corrections.py`. The corrections were made with Gen AI (Claude) looking at each image. 8 images that were too dark or dense to label reliably were dropped (`dropped.txt`), leaving 191 labelled images (1,514 cars, 524 motorcycles, 37 trucks, 22 buses) in `image_processing/finetune_labels/labelled.zip`.
4. Trained `yolo11_bkk.pt` in Colab and added it to the tuning sweep.

**Result: broken.** The fine-tuned model drew ~80 boxes per image (≈7× too many), so it was not used. The labels themselves check out; the cause was not found in the time available.

## 6. Decision: count vehicles, don't classify them

Even after tuning, per-type accuracy stays poor: motorcycles 66 % found by day and 25 % at night, and trucks over-counted 3–5× by day (pickups). Total counts, on the other hand, are good (85 % found, correlation 0.88).

So the analysis and dashboard use only **total vehicles** (`n_vehicles`) and **congestion** (vehicles ÷ that camera's busiest 5 %). The type columns stay in the data, but the vehicle-mix analyses ("trucks at night", "rain vs motorcycle share", vehicle mix by hour) were removed.

## 7. Web scraping (local)

| Source | Method | What we got |
|---|---|---|
| BMA Traffic website | camera list parsed from the page HTML | exact coordinates for 63 cameras, +9 at the same location |
| OpenStreetMap Nominatim | geocoding the Thai place names, 1 request/s | 22 more cameras; 6 placed by hand from nearby cameras |
| Open-Meteo weather archive | API, all cameras in one request | hourly rain, temperature, humidity, cloud (9 grid cells) |
| Open-Meteo air quality (CAMS) | API | hourly PM2.5, PM10, NO₂, CO (5 grid cells) |
| OpenStreetMap Overpass | API, 3 queries | road class, nearest rail station and distance, schools, malls, mall size (big mall = outline ≥ 1 ha) |

Problems we hit:
- bmatraffic.com only answers over HTTP, has no API, and 37 of our camera IDs were no longer listed (the list changes daily).
- Place names in filenames are cut at ~27 characters and some matched the wrong place, so every geocode was checked by hand.
- **Air4Thai** (measured PM2.5, the original plan) has hourly history only from 1 Sep 2026: empty for our dates, so we switched to modelled data.
- Elevated expressways over intersections were first picked up as the camera's road; viaducts and ramps are now skipped.
- No public holidays fell in 25–31 Aug, so the holiday source was skipped.

Camera locations come from `scraping/cameras.py`. The original script went missing and was rewritten on 15 Nov from the saved raw downloads; it rebuilds `data/cameras.csv` byte for byte. The hand-made matches (same-location BMA cameras, Nominatim search terms, manual estimates) are written as three small tables in the script. The BMA page listed 440 cameras when we saved it and only 383 on 15 Nov, which is why the raw page is kept.

`join_external.py` attaches all of this to every image → `data/derived/cctv_enriched.parquet` (59,818 rows × 53 columns).

## 8. Traffic analysis (local)

`analysis/traffic_analysis.ipynb`, using shared functions in `src/features.py`. Main results:
- Weekday peaks at 07:00 and 17:00; weekend mornings are 48 % quieter.
- Volume varies ~12× between cameras; the 5 busiest are all within 600 m of a rail station.
- Clustering the shape of each camera's day finds 82 "daytime plateau" and 18 "evening peak" cameras; evening-peak cameras are nearer rail (67 % vs 35 % within 500 m, p = 0.047).
- Rain: no effect on volume (within ±1 %). PM2.5: no link with traffic in dry hours (|r| ≤ 0.04).
- 197 anomalies (≥ 3 SD from the camera's usual level at that hour), many after dark.
- **Main finding (section 9, added 6 Dec):** after dark, traffic stays where rail and big malls meet. On weekdays, cameras with a station within 500 m and a big mall within 1 km keep 75 % of their midday traffic at 19–20 h, against 47 % where there is neither. Rail (+12 points, p = 0.036) and big malls (+13, p = 0.013) each matter with road type held fixed; road type itself does not (p = 0.57). Holds at 500/800 m, with exact coordinates only, at the weekend,, and is not a lighting or detection effect (hand count, section 4b). The earlier "busiest cameras are near rail" pattern turned out to be a big-road effect (top 5: 100 % near rail, top 20: 60 %, all: 46 %).

## 9. Dashboard (local + Colab for images)

`dashboard/app.py`, reading only the small tables in `data/derived/`. Redesigned 7 Dec into 3 pages: **the story** (one summary page: the finding, the hourly curve, day/night photos, three checks and "so what"), **explore** (map + one camera's profile) and **details** (checks, how we counted, data & limits). A graph-first one-page alternative (`app_overview.py`) was tried the same day and dropped: too many charts on one scroll, and its headline row led with context counts instead of the finding. The myth chart then moved from the story to Details, so the story page carries only the finding.

**Final version: `dashboard/app_v2.py`** (7–8 Dec, deployed on Streamlit Community Cloud). Graph-first, 3 pages: **the finding** (hourly curve by group, 2×2 night-to-day ratio, midday vs night maps, every camera's day, distance to rail, clusters), **Bangkok's week** (day × hour heatmap, busiest hours, road types, rain, PM2.5) and **explore** (reused from `app.py`). "Share kept after dark" was renamed **night-to-day ratio** (19–20 h ÷ 10–16 h); card titles say what the graph shows and the description says how it is calculated, then the finding. `app.py` stays as the first version, and v2 imports its helpers.

To show real pictures without shipping 1.5 GB, `make_sample_list.py` picks **1,697 images**: one typical weekday image per camera and hour (the one closest to that hour's average) plus every anomaly. `colab_copy_samples.py` copies just those out of the zip on Drive (44 MB), which is unzipped into `dashboard/sample_images/`.

## Still open

- A second counter for the 10 overlap images (hand count, section 4b).
- Why the fine-tuned model over-counts.
- Insights write-up, slides / video / Gen AI disclosure, and deploying the dashboard online.
