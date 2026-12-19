# 01: How the pipeline works (plain English + real code)

Everything below maps straight to [../src/run_model.py](../src/run_model.py) and [../src/calibrate.py](../src/calibrate.py). No toy examples. This is the exact code running on the RTX 4050.

## 1. Camera geometry (why pitch and crop matter)

A driving neural network trained on windshield cameras does not understand arbitrary framing. It expects one fixed virtual camera:
- Canvas: `512 x 256` (`MODEL_W, MODEL_H`)
- Focal length: `910` px (`MED_FL`)
- Horizon point: `cx = 256, cy = 47.6` (`MED_CX, MED_CY`). The horizon sits 19% down from the top, so 81% of the frame is road.

In `warp_matrix()`:
1. `fl_src` estimates the source camera focal length from its width and assumed horizontal field of view (`--hfov-deg 60`).
2. `k_model_inv` turns each pixel in the `512 x 256` fake camera into a 3D ray `(x_right, y_down, z_forward)`.
3. A look-at rotation aims that ray directly at the vanishing point `(yaw_deg, pitch_deg)`.
   - Because image `y` points **down**: negative pitch moves the horizon **lower** (aims down at road), positive pitch moves it **higher** (aims up at sky).
4. `k_src` projects the ray back onto your video pixel.

That whole transform is one `3 x 3` matrix (a homography). `cv2.warpPerspective` uses it to build the `MODEL VIEW` inset in the bottom-left corner of every frame, and `model_px_to_src()` uses it in reverse to draw 3D lane lines onto the original video.

**Why portrait photos broke at first:** a tall 3:4 photo is mostly sky and trees. Feeding it straight in squeezed the road into a strip at the bottom. Cropping a 16:9 horizontal band around `--crop-y 0.68` puts the road back where the model expects it.

## 2. Two views and YUV420 packing (`pack_frame`)

Each step feeds **two** warped `512 x 256` views:
- Slot 0 (narrow, `fl=910`): zoomed in for far lanes and lead cars.
- Slot 1 (wide, `fl=455`, "sbig"): 2x wider for curbs, cut-ins, and curves.

The image is packed as YUV420 in shape `[6, 128, 256]`:
- Channels 0..3: brightness (`Y`) split into a 2x2 checkerboard (`even/odd row x even/odd col`).
- Channel 4: `U` (half resolution).
- Channel 5: `V` (half resolution).

That keeps full brightness detail while shrinking spatial height and width by 2x, matching what dashcam hardware outputs.

## 3. Recurrent memory (how it tells parked from moving)

One still frame cannot tell if a car is stopped at 0 km/h or rolling at 40 km/h. So the model feeds its own past state back in:
- `state_img_q`: last 5 packed frames for both slots (`[2, 5, 6, 128, 256]`).
- `state_desire_q`: recent turn/lane-change requests (`[132, 1, 8]`).
- `state_feat_q`: rolling internal memory: 512 floats/step in the small model, 16,384 floats/step in the big model (`[128, 1, 16384]` = **8.4 MB**).

Every frame returns `outputs` (2,580 floats small, 18,452 big) plus updated `next_state_*`. `parse_outputs()` slices out `lane_lines`, `lane_lines_prob`, `road_edges`, `plan`, `lead`, `lead_prob`, `meta` (engaged prob, hard-brake probs, gas/brake), and `action` (big model only).

## 4. ONNX Runtime, CUDA, and `IOBinding`

- **CUDA** runs parallel math on the RTX 4050 cores.
- **ONNX** is a portable saved graph format (`.onnx`).
- **ONNX Runtime** runs `.onnx` on Windows using CUDA and cuDNN.
- **Zero-copy `IOBinding` (`GpuRunner`):** plain `sess.run()` copies the 8.4 MB memory queue GPU -> CPU -> GPU every frame (`17.7 ms`). Double-buffering two copies in VRAM and flipping parity `0 <-> 1` each frame brings it down to **13.8 ms (~72 FPS)** using **1.37 / 6.14 GB VRAM**.

**What about tinygrad?** comma.ai uses tinygrad on its own Linux/Qualcomm/AMD hardware. The copy inside `openpilot-repo/tinygrad_repo` detects the RTX 4050 (`sm_89`) once pointed at `C:\Windows\System32\nvcuda.dll` plus pip's `nvrtc`/`nvJitLink`, but expects Linux-only `fcntl`, `clock_gettime`, and `clang`. For running models on Windows, ONNX Runtime + CUDA works cleanly out of the box.

## 5. Three quick experiments to run

```powershell
# A: See how pitch shifts the model view (-10 vs +4)
.venv\Scripts\python.exe src\run_model.py --model big --rhd --no-auto-pitch --pitch-deg -10 --source data\raw\videos\VID20260228171840.mp4 --frames 35 --headless --save-image results\comparisons\exp_pitch_m10.jpg
.venv\Scripts\python.exe src\run_model.py --model big --rhd --no-auto-pitch --pitch-deg 4 --source data\raw\videos\VID20260228171840.mp4 --frames 35 --headless --save-image results\comparisons\exp_pitch_p4.jpg

# B: Check FOE vanishing point on Zoji La Pass
.venv\Scripts\python.exe src\calibrate.py data\raw\videos\himalaya_zojila_25s.mp4 --hfov-deg 60 --save results\comparisons\exp_foe_zojila.jpg

# C: Zero memory (1 frame) vs warmed-up memory (35 frames) on parked Swift Dzire
.venv\Scripts\python.exe src\run_model.py --model big --rhd --source data\raw\videos\VID20260228171840.mp4 --frames 1 --headless --save-image results\comparisons\exp_mem_f0.jpg
```

Open the saved JPGs and look with your eyes. Never trust HUD numbers alone.
