# Of Course I Still See a Road

I took the vision model out of [openpilot](https://github.com/commaai/openpilot) (an open-source driver-assistance system by [comma.ai](https://comma.ai) that normally drives cars on US highways), ran it on my laptop RTX 4050, and fed it 15 driving clips across India plus 3 control clips from the US, Germany, and the UK (18 videos total).

This is offline perception testing only. No car is connected, nothing here steers or brakes anything, and good numbers on a clip do not mean a car could drive that road on its own.

For readers new to openpilot: the neural network takes raw camera frames and predicts geometry directly without hard-coded rules. In this benchmark I track four outputs:
- **Lane lines (`bothLanes`)**: percentage of frames where both left and right lane probabilities exceed `0.5`.
- **Road edges (`edgeStd`)**: orange drivable-boundary predictions even when there is no paint, with uncertainty in meters (lower is tighter).
- **Lead car**: 3D distance box to the vehicle ahead.
- **Engagement score (`engaged`)**: the model's `0..1` estimate of how reasonable it is to keep autopilot on.

To match openpilot's real-time control clock (`MODEL_RUN_FREQ = 20 Hz`, `50 ms` per step), every clip is paced by video timestamp to `20 Hz` (`12.0 s` evaluated per window after `0.5 s` state warmup). Most clips are 25-second slices from public YouTube dashcams, plus 3 local clips from Guwahati. All 70 rows of raw output are in [`results/eval_track_a.csv`](results/eval_track_a.csv).

## Fixing camera pitch and 20 Hz pacing first

My very first baseline run made no sense. A clear Los Angeles freeway control scored 2.4% on `bothLanes` and put a lead-car box on top of an overpass bridge.

That dashcam was mounted tilted upward so 70% of the frame was blue sky. Openpilot expects the horizon near row 47.6 out of 256, and my naive pitch sweep guessed wrong. To fix that without depending on painted lane lines (which half of India doesn't have), I wrote [`src/calibrate.py`](src/calibrate.py): track corner points across frames with optical flow (`100 ms` steps across 3 temporal chunks), keep only rays radiating **outward** from the candidate vanishing point (`(p0 - foe) . flow > 0`, rejecting oncoming vehicles), intersect them with RANSAC to find the **Focus of Expansion** (`FOE`), and point the virtual camera straight at it.

Once calibrated for pitch and yaw, that exact same LA freeway clip jumped from 2.4% to 92.1% (`w0`) and 100.0% (`w1`) `bothLanes` (`edgeStd = 0.95 m`). Switching from raw `30 FPS` frames to `20 Hz` timestamp pacing also fixed time-based velocities: on `kashmir_gulmarg_rain` (oncoming SUV and truck on a wet mountain road), `ttc < 3s` triggered honestly on 25 frames (`small`) and 40 frames (`big`), where raw-FPS pacing had previously missed every real oncoming vehicle. A sanity check (`check_foe_sanity`) rejects wild vanishing points (`inliers < 120`, `pitch` outside `[-20, +5]`, or `|yaw| > 25`) and falls back to level `-4 deg`.

## What works on Indian roads

The obvious excuse for Indian roads breaking a US model is driving on the left (`RHD`). So I tested a clean UK motorway clip (`RHD`, painted M1). It scored 100.0% `bothLanes` on both test windows, zero dropped seconds, `0.50 to 0.79 m` road-edge uncertainty, and `engaged = 0.54 to 0.81`. Left-hand traffic is not the issue.

Painted Indian multi-lane roads worked well too, even in ugly weather. A Gurugram highway window hit 100.0% `bothLanes` (`edgeStd = 0.69 m`, `lead = 0.87`). In heavy Mumbai monsoon rain (`w1@12s`), the 792 MB big model hit 75.4% `bothLanes` while tracking a car tucked between a tarp truck, an auto-rickshaw, and an SUV (the 70 MB small model only hit 37.1% on that same window). On rainy night asphalt in Guwahati, the big model hit 98.3%.

Once you leave painted highways, lane confidence collapses to 0%, which makes sense because there are no lanes. What surprised me was the road-edge output:
- On unmarked hill asphalt in Meghalaya, `bothLanes` was 0.4 to 2.9%, yet `edgeStd` was `0.41 to 0.66 m` across clear frames, tighter than every other Indian clip.
- On the Killar-Chamba dirt cliff track (zero asphalt, zero paint, sheer drop on one side), the orange road-edge lines still hugged the rock wall on one side and the drop-off on the other while `engaged` stayed down at `0.05 to 0.12` (big) vs `0.14 to 0.19` (small).

Across every Indian tier, the 792 MB big model also reported lower median `engaged` scores than the 70 MB small model (`0.27 -> 0.21` highway, `0.38 -> 0.23` urban, `0.19 -> 0.09` extreme). When the road gets messy, the bigger model is much less eager to claim autopilot should stay on.

## Bad clips caught in the JPEGs

Four bad data points would have gone straight into the summary table if I hadn't opened the output images:
- `road_guwahati w1@321s` dropped from 68.8% (`w0`) to 0.0% `bothLanes`. Not a lane detector bug: a black Mahindra Thar sat 6 meters ahead blocking the paint, and the model boxed it.
- `kapi_night w1@32s` dropped from 98.3% (`w0`) to 0.0% because the handheld phone rotated 90 degrees sideways near the end of the clip.
- `arunachal_sela@03:00` (dropped and replaced) turned out to be the vlogger parked at Jung Waterfalls with zero road in the frame.
- `arunachal_sela_road@06:00` was thick night fog filmed from inside the car over the dashboard. The model boxed the driver's own tiny dashcam screen on the windshield as `LEAD 6m 1km/h`.

Running `us_la_freeway` back-to-back over 70 frames at `20 Hz` gave `max_diff = 0.000000` on both `small` and `big` models. The GPU math is deterministic; all the spread comes from the roads and camera mounts.

## Results table

Three confirmed broken-camera windows (`kapi_night w1`, `arunachal_sela_road w0/w1`) are excluded below, leaving 64 clean windows. Full 70-row table: [`results/REPORT_AUTO.md`](results/REPORT_AUTO.md).

| Tier | Model | Windows | `bothLanes` med / mean | `edgeStd` med | `engaged` med | Latency med |
|---|---|---:|---:|---:|---:|---:|
| `control` (US LA, DE A46, UK M1 RHD) | small | 6 | 91.9% / 80.1% | 1.07 m | 0.47 | 6.6 ms |
| `control` (US LA, DE A46, UK M1 RHD) | big | 6 | 96.0% / 90.9% | 1.13 m | 0.28 | 36.4 ms* |
| `india_hwy` (Guwahati day/night, NH-44 night) | small | 5 | 0.8% / 28.0% | 1.08 m | 0.27 | 6.6 ms |
| `india_hwy` (Guwahati day/night, NH-44 night) | big | 5 | 3.8% / 34.2% | 0.98 m | 0.21 | 35.1 ms* |
| `india_urban` (Gurugram, Mumbai rain, BLR, GHY street) | small | 7 | 46.7% / 42.3% | 1.56 m | 0.38 | 6.6 ms |
| `india_urban` (Gurugram, Mumbai rain, BLR, GHY street) | big | 7 | 47.5% / 48.4% | 1.57 m | 0.23 | 38.4 ms* |
| `india_extreme` (Meghalaya, Munnar, Kashmir, Kalimpong, Zoji La, Spiti, Killar) | small | 14 | 0.0% / 7.8% | 2.58 m | 0.19 | 6.5 ms |
| `india_extreme` (Meghalaya, Munnar, Kashmir, Kalimpong, Zoji La, Spiti, Killar) | big | 14 | 0.4% / 7.3% | 2.04 m | 0.09 | 39.5 ms* |

*(\*AC-boosted standalone latency for `big` is `13.8 ms` (~72 FPS); during this continuous 10-minute rerun the laptop GPU power-throttled into `35 to 41 ms` (~25 FPS), dipping back to `13.7 to 14.2 ms` on individual windows.)*

## Screenshots

### Controls (US, Germany, UK)
| LA Freeway (100% in w1 after FOE) | UK M1 Motorway (RHD, 100%) | German A46 Autobahn (curve) |
|---|---|---|
| ![](results/comparisons/calibrated_us_la_freeway.jpg) | ![](results/comparisons/ctrl_uk_m1_rhd.jpg) | ![](results/comparisons/ctrl_de_a46_autobahn.jpg) |

### Indian highways and monsoon cities
| Gurugram Hwy (100% in w1) | Mumbai Monsoon (big 75% vs small 37%) | Guwahati Rainy Night (98.3%) |
|---|---|---|
| ![](results/comparisons/india_gurugram_hwy.jpg) | ![](results/comparisons/india_mumbai_monsoon.jpg) | ![](results/comparisons/calibrated_kapi_night.jpg) |

| Guwahati Day Hwy (lead=1.00, GO SLOW paint) | NH-44 Unlit Night (edgeStd=0.98 m) | Bengaluru Urban (pillar + auto) |
|---|---|---|
| ![](results/comparisons/calibrated_road_guwahati.jpg) | ![](results/comparisons/india_nh44_night.jpg) | ![](results/comparisons/calibrated_blr_city.jpg) |

### Unmarked hills and mountain passes
| Meghalaya Hill (edgeStd=0.47 m, no paint) | Kerala Munnar Ghat (45.8% in w0) | Kalimpong Wet Hill (edge line) |
|---|---|---|
| ![](results/comparisons/terrain_ne_meghalaya.jpg) | ![](results/comparisons/terrain_kerala_munnar.jpg) | ![](results/comparisons/india_kalimpong_hill.jpg) |

| Kashmir Gulmarg Rain (guardrail + oncoming) | Zoji La Pass (sheer cliff + convoy) | Killar-Chamba Cliff (rock wall + drop) |
|---|---|---|
| ![](results/comparisons/terrain_kashmir_gulmarg.jpg) | ![](results/comparisons/terrain_himalaya_zojila.jpg) | ![](results/comparisons/extreme_killar_cliff.jpg) |

### Failure cases and bad mounts
| Spiti Water Crossing (boxes rocks/water) | Arunachal Cabin Fog (boxes own dashcam) | Guwahati 321s (Thar 6 m ahead hides paint) |
|---|---|---|
| ![](results/comparisons/extreme_spiti_crossing.jpg) | ![](results/comparisons/failure_arunachal_cabin_fog.jpg) | ![](results/comparisons/inspect_guwahati_321s.jpg) |

## Running the 792 MB model on an RTX 4050

comma.ai's `big_driving_tinygrad.pkl` in openpilot releases is precompiled AMD RDNA3.5 machine code with no graph left to retarget cleanly, so instead of porting raw machine code, I pulled the exact same checkpoint (`8d736683-fed4-4e48-96fd-eae5d9d5bc56/12864`) as a 792 MB FP16 ONNX file from Hugging Face (`src/download_model.py`, SHA256 verified).

Running ONNX Runtime's `sess.run()` naively copied the model's 8.4 MB recurrent memory queue (`128 x 1 x 16384`) GPU -> CPU -> GPU every single frame (17.7 ms). Keeping two buffers double-buffered inside VRAM with ORT `IOBinding` (`GpuRunner` in `src/run_model.py`) brought it down to 13.8 ms (~72 FPS) using 1.37 / 6.14 GB VRAM.

I also tried patching the one CPU-fallback `ReduceMax` node so ORT CUDA Graph would run (11.6 ms), then threw it out because ORT 1.20.2 produced numeric drift on the outputs and hung on capture on this driver.

Main limit left: horizontal field of view (`hfov_deg`) is assumed to be `60 deg` with zero radial undistortion across wide-angle dashcams. For live bumpy/tilted dashcams, [`src/calibrate.py`](src/calibrate.py) (`OnlineCalibrator`, `--online-cal` in `src/run_model.py`) now updates `pitch` and `yaw` continuously frame-by-frame instead of relying on the single per-window static `FOE` used in batch tables.

## Reproduce

```powershell
.venv\Scripts\python.exe src\download_model.py
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe src\eval_batch.py --models small big --windows 2 --max-frames 250 --repro-check --save-shots --out-csv results\eval_track_a.csv --out-md results\REPORT_AUTO.md
.venv\Scripts\python.exe src\summarize.py --csv results\eval_track_a.csv --manifest data\manifest.csv --out-md results\REPORT_AUTO.md
```

---

<sub>3 clips are local Guwahati footage; 15 are 25 s excerpts used for research commentary and benchmarking. Source videos belong to their creators (open an issue to request removal). Models belong to comma.ai.</sub>

<sub>
Controls: <a href="https://www.youtube.com/watch?v=N4ibi3yPtXQ&t=120">Dream Drive California ASMR (LA)</a> · <a href="https://www.youtube.com/watch?v=wNNHNUNAGTw&t=60">Nebula Scorpious (A46 Germany)</a> · <a href="https://www.youtube.com/watch?v=B5H-iQdId2o&t=300">A Driver's Diary (UK M1)</a><br>
India highways & cities: <a href="https://www.youtube.com/watch?v=9GxXnKfJJ9g&t=600">Eyes on Bharat (NH-44)</a> · <a href="https://www.youtube.com/watch?v=N7bdH7AMWBc&t=480">Driving Views (Mumbai)</a> · <a href="https://www.youtube.com/watch?v=kh4XlXJ4o1I&t=180">dashcam drive (Bengaluru)</a> · <a href="https://www.youtube.com/watch?v=wxJCG0SkgPw&t=240">Guess The Route (Gurugram)</a><br>
India hills & extreme: <a href="https://www.youtube.com/watch?v=imIVWFH6hG8&t=300">POV India Drives (Meghalaya)</a> · <a href="https://www.youtube.com/watch?v=iZvRD2HkehE&t=240">Freestyle Arts (Munnar)</a> · <a href="https://www.youtube.com/watch?v=Fnf5IuBFduY&t=480">Tripconda (Gulmarg)</a> · <a href="https://www.youtube.com/watch?v=aQ2xQ1Ytwy4&t=720">Dipanjan Kanji (Kalimpong)</a> · <a href="https://www.youtube.com/watch?v=sy0xv9eLkUM&t=360">Moto Tech Wanderer (Sela Pass)</a> · <a href="https://www.youtube.com/watch?v=40p4mGSGAYQ&t=480">Indian on Road (Zoji La)</a> · <a href="https://www.youtube.com/watch?v=TN_GZtk4beY&t=150">Tanmay Puri (Spiti)</a> · <a href="https://www.youtube.com/watch?v=5vV6DDFAb6w&t=120">HVK (Killar-Chamba)</a>
</sub>
