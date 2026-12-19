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
# 1. Fetch and SHA256-verify the 792 MB big model from comma.ai on Hugging Face
.venv\Scripts\python.exe src\download_model.py

# 2. Run the CPU-only unit tests (no GPU or weights required)
.venv\Scripts\python.exe -m unittest discover -s tests -v

# 3. Estimate camera pitch and yaw from optical flow on any driving clip
.venv\Scripts\python.exe src\calibrate.py data\raw\videos\himalaya_zojila_25s.mp4 --hfov-deg 60 --save results\comparisons\foe_zojila.jpg

# 4. Run the big model on a video (auto pitch+yaw, RHD = drive on left)
.venv\Scripts\python.exe src\run_model.py --model big --rhd --auto-foe --source data\raw\videos\road_guwahati.mp4 --start-sec 165 --frames 450

# 5. Run the multi-window benchmark and regenerate summary tables
.venv\Scripts\python.exe src\eval_batch.py --models small big --windows 2 --max-frames 250 --repro-check --save-shots --out-csv results\eval_track_a.csv --out-md results\REPORT_AUTO.md
.venv\Scripts\python.exe src\summarize.py
```

Raw YouTube clips are not redistributed in this repo. Video IDs and timestamps live in [data/manifest.csv](data/manifest.csv), so you can grab the same 25-second segments with `yt-dlp --js-runtimes node` and `ffmpeg`.

## Files

```text
README.md                 # This page
REPORT.md                 # Full findings, screenshots, traps, and credits
LICENSE                   # MIT for code and docs
requirements.txt          # Pinned Python/CUDA/ORT dependencies
src/
  run_model.py            # Small/big ONNX runner (CUDA IOBinding, FOE pitch+yaw, RHD, portrait crop)
  calibrate.py            # RANSAC optical-flow vanishing-point estimator and sanity guard
  eval_batch.py           # Multi-window evaluator (percentiles, drop streaks, GPU repro check)
  summarize.py            # Tier-level aggregator (skips confirmed rotated/in-cabin windows)
  download_model.py       # Hugging Face downloader with SHA256 check
tests/
  test_core.py            # 17 CPU-only unit tests
data/
  manifest.csv            # Clip metadata, scene tags, and source video IDs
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
