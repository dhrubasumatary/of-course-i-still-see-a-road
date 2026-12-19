# of-course-i-still-see-a-road

I took the vision brain from [openpilot](https://github.com/commaai/openpilot) (an open-source driver-assistance system built by [comma.ai](https://comma.ai) that normally drives cars on US highways) and fed it 15 roads across India (plus 3 control highways in the US, Germany, and the UK) on a laptop RTX 4050 (6 GB VRAM).

No car hardware is hooked up here. It is offline perception research only. The question was simple: what happens when a self-driving neural network trained mostly on clean painted highways meets Indian roads?

Driving on the left (`RHD`) is not the problem: the UK M1 motorway hit 100.0% lane lock on both test windows. What actually breaks things is bad camera tilt, missing paint, fog, glare, and cars blocking the markings right in front of you.

Read the full write-up in [REPORT.md](REPORT.md) or the [web report with videos](https://dhrubasumatary.github.io/of-course-i-still-see-a-road/) ([site/index.html](site/index.html)).

## Speed on RTX 4050 Laptop GPU

| Model | Size | Runtime | Median latency | Speed | VRAM |
|---|---:|---|---:|---:|---:|
| Small (`driving_supercombo.onnx`) | 70 MB | ONNX Runtime CUDA + zero-copy `IOBinding` | 6.5 ms | ~154 FPS | n/a |
| Big (`big_driving_supercombo.onnx`, FP16) | 792 MB | ONNX Runtime CUDA + zero-copy `IOBinding` | 13.8 ms | ~72 FPS | 1.37 / 6.14 GB |

## Run it yourself

```powershell
# 1. Fetch and SHA256-verify small (70 MB), big (792 MB), and Apache-2.0 rtdetr (83 MB)
.venv\Scripts\python.exe src\download_model.py --models small big rtdetr

# 2. Run the CPU-only unit tests (no GPU or weights required; use requirements-cpu.txt on Linux/CPU)
.venv\Scripts\python.exe -m unittest discover -s tests -v

# 3. Fetch public YouTube benchmark clips from data/manifest.csv (requires yt-dlp + ffmpeg)
.venv\Scripts\python.exe src\fetch_clips.py --dry-run

# 4. Estimate camera pitch and yaw from optical flow on any driving clip
.venv\Scripts\python.exe src\calibrate.py data\raw\videos\himalaya_zojila_25s.mp4 --save results\comparisons\foe_zojila.jpg

# 5. Run the big model on a video with rolling online EMA calibration (--online-cal)
.venv\Scripts\python.exe src\run_model.py --model big --rhd --online-cal --source data\raw\videos\road_guwahati.mp4 --start-sec 165 --frames 300

# 6. Run India VRU failure audit + optional DPDP face/plate privacy blur (Apache-2.0 RT-DETR)
.venv\Scripts\python.exe src\audit_vru.py --source data\raw\videos\blr_city_dashcam_25s.mp4 --rhd --online-cal --blur-privacy --save-image results\comparisons\audit_blr_vru.jpg

# 7. Run the 20 Hz multi-window benchmark and regenerate summary tables
.venv\Scripts\python.exe src\eval_batch.py --models small big --windows 2 --max-frames 250 --repro-check --save-shots --out-csv results\eval_track_a.csv --out-md results\REPORT_AUTO.md
.venv\Scripts\python.exe src\summarize.py --csv results\eval_track_a.csv --manifest data\manifest.csv --out-md results\REPORT_AUTO.md
```

Raw YouTube clips are not redistributed in this repo. Video IDs and timestamps live in [data/manifest.csv](data/manifest.csv), and [src/fetch_clips.py](src/fetch_clips.py) downloads/slices them with `yt-dlp` and `ffmpeg`.

## Files

```text
README.md                 # This page
REPORT.md                 # Full findings, screenshots, traps, and credits
LICENSE                   # MIT for code and docs
requirements.txt          # Pinned Windows CUDA 12.3 runtime dependencies
requirements-cpu.txt      # Cross-platform CPU / CI dependencies
src/
  run_model.py            # Small/big ONNX runner (20 Hz, CUDA IOBinding, --online-cal, RHD)
  video_io.py             # Shared EXIF/portrait prep and 20 Hz timestamp resampling
  calibrate.py            # Chunked outward-ray RANSAC FOE + OnlineCalibrator rolling EMA
  audit_vru.py            # Apache-2.0 RT-DETR VRU blind-spot auditor + face/plate blur
  eval_batch.py           # 20 Hz multi-window evaluator (manifest bounds, drop streaks, repro)
  summarize.py            # Tier-level aggregator driven by data/manifest.csv
  download_model.py       # Hugging Face downloader + SHA256 verifier (small, big, rtdetr)
  fetch_clips.py          # Manifest-driven YouTube clip downloader/cutter (yt-dlp + ffmpeg)
tests/
  test_core.py            # 26 CPU-only unit tests (runs in GitHub Actions CI)
data/
  manifest.csv            # Clip metadata, windows, exclusions, tags, and source IDs
results/
  eval_track_a.csv        # All 70 evaluation rows
  REPORT_AUTO.md          # Auto-generated table from the CSV
  comparisons/            # Curated screenshots
site/
  index.html              # Web technical report (HTML + tables + scripts)
  vid/                    # Compressed H.264 MP4 benchmark clips
  img/                    # Web screenshots
docs/
  01_how_it_works.md      # Plain-English walkthrough of the code and math
  india_cars.md           # Which Indian-market cars appear in openpilot's CARS.md
```

## Where to read next

- [site/index.html](site/index.html): web technical report with looping MP4 benchmark clips, screenshots, and filterable 70-row table.
- [REPORT.md](REPORT.md): results across 18 driving clips (15 Indian, 3 controls), screenshots, and every bad clip I caught.
- [results/REPORT_AUTO.md](results/REPORT_AUTO.md): raw 70-row table straight from the CSV.
- [docs/01_how_it_works.md](docs/01_how_it_works.md): camera geometry, YUV packing, recurrent memory, and CUDA `IOBinding`, explained with zero jargon.
- [docs/india_cars.md](docs/india_cars.md): why a Renault Kwid cannot run openpilot hardware control and which cars sold in India come close.
