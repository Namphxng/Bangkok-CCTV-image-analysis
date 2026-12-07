# Dashboard findings: what each graph shows

Context for writing the video script and slides. It covers the graph-first dashboard (`streamlit run dashboard/app_v2.py`) and goes page by page, in the order the graphs appear. Every number comes from the tables in `data/derived/` that the dashboard reads.

## The story in one sentence

**After dark, Bangkok's traffic stays where a rail station and a big mall meet.** Near both, a street at 19–20 h still carries 0.75 of its midday traffic. Near neither, it carries 0.47. A station alone (0.53) or a big mall alone (0.54) barely helps.

## Terms used throughout

| Term | Meaning |
|---|---|
| **Night-to-day ratio** | For one camera on weekdays: average vehicles per frame at 19–20 h ÷ average at midday (10–16 h). 1.0 means the evening is as busy as midday; 0.5 means half the traffic is left. Dividing each camera by its own midday removes differences in how much road each camera sees, so cameras can be compared. |
| **Near rail** | A rail station (BTS, MRT, Airport Rail Link, SRT) within 500 m, straight line, from OpenStreetMap. |
| **Big mall** | A mall whose OpenStreetMap outline covers at least 1 hectare, within 1 km. |
| **Groups** | Rail + big mall (23 cameras), Rail only (18), Big mall only (24), Neither (35). |
| **Busy level** | Vehicles in a frame ÷ that camera's busiest 5% of frames, used on the "Bangkok's week" page. |

**Data:** 100 BMA traffic cameras, 25–31 Aug 2026, 06:00–21:00, one frame about every 10 min. There are 61,319 frames; 59,818 were kept after cleaning (1,501 dropped, mostly frozen feeds). Vehicles were counted with YOLO11m, and stations and malls come from OpenStreetMap.

---

## Page 1: The finding

### 1. Traffic through the day, by group (lines)
**What it shows:** one line per group, 06:00–20:00, each as % of the same cameras' midday traffic. The after-dark hours (19–20 h) are shaded.

**Findings:**
- Rail + big mall streets have the **smallest morning rush**: 96% of midday at 07:00, against 110–118% for the other groups.
- They have the **biggest evening peak**: 130% at 17:00, against 110–124%.
- They **fade least after dark**: at 20:00 they still carry 67% of midday traffic, against 40–49% for the others.
- So these streets behave like **evening destinations rather than commuter routes**.

**Script line:** "Every road empties after dark, but the ones next to a station and a big mall empty the least, and they barely have a morning rush."

**Note:** the lines are close to 100% at 10–16 h by construction, because that window is the reference each line is divided by.

### 2. Night-to-day ratio, rail × big mall (2×2 grid)

|  | No big mall | Big mall |
|---|---|---|
| **Near rail** | 0.53 (18 cameras) | **0.75** (23 cameras) |
| **Far from rail** | 0.47 (35 cameras) | 0.54 (24 cameras) |

**Findings:**
- One factor alone lifts the ratio only a little: +0.06 for a station, +0.07 for a big mall.
- Both together lift it by +0.28. **The effect comes from the combination.**
- Averages mean little in a small group, so the next number matters: 65% of rail + big mall cameras sit above the median ratio of all cameras (0.52), against 39–40% of the Rail only and Neither cameras.

**Script line:** "A station alone doesn't do it, a mall alone doesn't do it; together they keep three quarters of the daytime traffic."

### 3. Midday vs night, every camera (two maps)
**What it shows:**
- Two maps of all 100 cameras: midday on a light map, 19–20 h on a dark one.
- Dot area is vehicles per frame, on the same scale on both maps.
- Orange is rail + big mall, grey is every other camera.

**Findings:**
- Grey dots shrink a lot after dark; orange dots stay large.
- Rail + big mall cameras go from 13.3 to 9.3 vehicles per frame on average. Neither cameras go from 10.5 to 5.1.
- The average ratio is 0.75 for orange cameras and 0.50 for all others.
- Geographically, the orange cameras sit along the rail lines rather than in one district: Mo Chit and Ha Yaek Lat Phrao in the north, Victory Monument, Phra Ram 9, Chong Nonsi and Sam Yan in the centre, and Charoen Nakhon and Talat Phlu across the river.

**Script line:** "Here is the same city at noon and at night: the grey dots fade, the orange ones stay big."

**Best visual for the video:** move from the left map to the right one.

### 4. Every camera's day (heatmap)
**What it shows:**
- One row per camera, grouped and sorted by ratio within each group.
- Columns are hours, with the 19–20 h columns boxed. Darker means busier relative to that camera's midday.

**Findings:**
- The pattern holds camera by camera, not just as an average.
- The 19–20 h columns stay darkest in the rail + big mall rows: **6 of the 10 cameras with the highest ratio are rail + big mall**.
- They are palest in the Neither rows: **7 of the 10 lowest are Neither**.

**Script line:** "This isn't a few cameras pulling up an average: look at the evening columns, camera by camera."

**Caveat (for Q&A):**
- Every group has exceptions. 8 cameras have a ratio above 1 (busier at night than at midday). 5 of them are rail + big mall, but one Neither camera, 170 on Phahon Yothin Road, has the highest ratio of all at 1.35.
- The groups overlap. Rail + big mall cameras range from 0.32 to 1.30, Neither cameras from 0.02 to 1.35.

### 5. Night-to-day ratio vs distance to rail (scatter)
**What it shows:** one dot per camera, with distance to the nearest station on the x-axis and the ratio on the y-axis. Orange means a big mall within 1 km; there is a trend line for each colour.

**Findings:**
- **Every km further from a station lowers the ratio by 0.10.** The regression gives 95% CI −0.18 to −0.03, p = 0.006, holding big mall and road type fixed.
- Having a big mall adds +0.12 on top of that (p = 0.02).
- So the station effect is gradual and doesn't depend on the 500 m cut-off.

**Script line:** "It's not about a magic 500 m line: the closer the station, the more traffic stays."

**Caveat:** the distances are straight lines, and the relationship is loose (R² ≈ 0.16). Location explains part of the variation, not most of it.

### 6. Evening-peak cameras, by group (bar)
**What it shows:**
- The share of each group's cameras whose day shape the clustering called "evening peak". The clustering was run on the hourly profiles only.
- It never saw station or mall data.

**Findings:**
- **10 of the 18 evening-peak cameras are rail + big mall**: 10 of 23 cameras in that group.
- The other groups have 2 of 18 (Rail only), 4 of 24 (Big mall only) and 2 of 35 (Neither).
- A method that knew nothing about location still found the same places.

**Script line:** "We also let the data group cameras on its own, without telling it about stations or malls, and it picked out the same streets."

---

## Page 2: Bangkok's week

### 7. Traffic by day and hour (heatmap)
**What it shows:** rows are the 7 days (Tue 25 to Mon 31 Aug) and columns are 06:00–20:00. Colour is the average busy level across all cameras.

**Findings:**
- **Friday 28 Aug at 17:00 is the busiest hour of the week**, at 76% of busy level. Every weekday peaks at 16:00–17:00 (62–76%).
- **Weekends lose the morning rush.** At 07–08 h the busy level is 0.36 on weekends against 0.61 on weekdays.
- Overall, weekends carry about 21% fewer vehicles per frame (9.0 against 11.4).
- Every day empties fast after 18:00 (18–39% at 19–20 h).

**Caveat:** Thursday 06:00–08:00 is blank because most cameras were offline then.

**Script line:** "The week's worst hour is Friday at five; on weekends the morning rush simply doesn't happen."

### 8. Busiest hour, per camera (bar)
**What it shows:** for each hour, how many cameras have their busiest hour of the day then.

**Findings:**
- **33 cameras peak at 17:00**, against 23 in the morning rush (8 at 07:00, 15 at 08:00).
- Bangkok's evening rush is bigger and more concentrated than its morning rush.

**Script line:** "Ask each road when it is busiest: one in three says 5 pm."

### 9. The two road types (lines)
**What it shows:** the average day shape of the two clusters. The "daytime plateau" cluster has 82 cameras and the "evening peak" cluster has 18.

**Findings:**
- **Daytime plateau** roads hold a flat level of about 54–60% of busy level from 07:00 to 17:00, then drop to about 29% by 19:00.
- **Evening peak** roads build up through the day to 71% at 17:00, and are still at 47% at 19:00.
- This links to graph 6: the evening-peak type is mostly found next to rail + big malls.

### 10. Rain vs traffic (bar)
**What it shows:** traffic in hours with no, light, moderate or heavy rain, compared with that camera's usual traffic at that hour.

**Findings:**
- **Rain makes no real difference.** It changes traffic by at most 0.8% (heavy rain +0.6%, light −0.7%).
- That's well inside the ±5% "no effect" band.

**Script line:** "Surprisingly, rain doesn't change how many vehicles are on the road."

**Caveat:** it was one week in the rainy season; 772 camera-hours had heavy rain.

### 11. PM2.5 vs traffic (bar)
**What it shows:** the correlation between traffic in an hour and PM2.5 measured 0, 1, 2 and 3 hours later, using dry hours only.

**Findings:**
- **All correlations are |r| ≤ 0.03**: traffic does not predict later PM2.5 at this scale.
- With all hours included, the correlations are slightly negative (−0.08 to −0.14), possibly because rain washes PM2.5 out of the air in the same hours. The chart uses dry hours to remove that effect.

**Caveat:** PM2.5 comes from a regional air-quality model (CAMS), not street-level sensors, so it can't see what happens at a single junction.

---

## Page 3: Explore (interactive, for a live demo)

This page has no fixed finding, because it changes with the camera you pick. It works best as a short demo in the video.

- **Camera dropdown and the Rail / Big mall buttons.** Both buttons on means rail + big mall, one on means that group only, and none means Neither.
- **The 4 tiles:**
  - this camera's night-to-day ratio against its group's average;
  - its midday vehicles per frame;
  - its nearest station and that station's distance;
  - the number of big malls within 1 km.
- **Where this camera is (map):** the camera with a 500 m station ring and a 1 km mall ring. Places inside their ring are named; they explain why the camera is in its group.
  - Good demo camera: **277, Phaya Thai Road**. Victory Monument station is 244 m away and King Power is within 1 km; its ratio is 0.69.
- **Street view (photo with YOLO boxes):** a typical weekday frame at any hour, chosen with the slider. Switching from 14:00 to 20:00 makes the finding tangible.
- **This camera vs its group (lines):** whether the camera follows its group or is an exception.
- **Unusual moments:** frames 3 or more standard deviations from that camera's usual count at that hour (197 in total), for spotting events.

---

## Robustness (removed from the dashboard, kept for Q&A)

These checks are in the analysis notebook (section 9) and on the Details page of `app.py`.

| Question | Answer |
|---|---|
| Is it just big roads? | No. In a regression with near rail, big mall and road type together, a station adds +0.12 (p = 0.04) and a big mall +0.13 (p = 0.01). A primary or trunk road adds +0.03 (p = 0.57, not significant). |
| Does it depend on the 500 m choice? | Near rail keeps more in all 5 checks and is significant in 4. At 800 m: 0.64 vs 0.45 (p = 0.002). With exact coordinates only (72 cameras): 0.65 vs 0.49 (p = 0.01). On weekends: 0.56 vs 0.44 (p = 0.009). At 300 m: 0.62 vs 0.54 (p = 0.16, not significant, only 20 cameras near). |
| Is YOLO just missing cars in the dark? | It does miss more at night. In a hand count of 159 images, YOLO found 116% of the hand count at midday and 81% at 19–20 h. But the drop is **the same near rail and far** (night ÷ midday 0.70 vs 0.69), so it cancels out of the comparison. The true ratios are all about 1.4× higher than shown, and the gap stays. |
| Do the weekends agree? | Yes. At 19–20 h on weekends, rail + big mall keeps 61–65% of midday, against 41–50% for the other groups. |

## Limits to say out loud
- **It's a pattern, not proof of cause.** It's one week and 100 cameras, and stations and malls may simply sit where evening activity is anyway.
- **Only 06:00–21:00 was covered;** there is nothing about late night.
- **Vehicle types are not analysed.** Motorcycles are only a few pixels wide, and YOLO often misses or mislabels them.
- **The cut-offs (500 m, 1 km, 1 ha) were our choices.** Distances are straight lines, and 28 camera locations are geocoded or estimated.
- **The hand count was done by one person** (159 usable images).

## Suggested slide order
1. Title and the one-sentence story.
2. Data and method: cameras → cleaning → YOLO counts → OpenStreetMap places → night-to-day ratio.
3. Bangkok's week (graphs 7 and 8): when the city is busy; the evening rush is the big one.
4. The finding (graphs 1 and 2): rail + big mall streets fade least.
5. The day/night maps (graph 3): the visual moment.
6. Not just an average (graph 4) and not just the 500 m line (graph 5).
7. The data agrees on its own (graphs 6 and 9).
8. What doesn't matter (graphs 10 and 11): rain and PM2.5.
9. Can we trust it? (robustness table).
10. Live demo: Explore, camera 277, slider 14:00 → 20:00.
11. So what: evening destinations, not commuter routes. Signal timing, pick-up space and enforcement at station + mall junctions after 19:00. Then the limits.
