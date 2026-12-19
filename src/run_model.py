#!/usr/bin/env python3
"""Run comma.ai openpilot's driving model (small or big supercombo ONNX) on a
laptop webcam, a video file, or a still image -- on this machine's GPU.

Full openpilot needs comma's own hardware (Linux/QCOM, their cameras, a car).
This is a straight port of the perception half: same ONNX model comma trains
and publishes, same YUV420 packing the device warp produces, dynamic output
slices read straight from the ONNX metadata (so both the small 70 MB model and
the big 792 MB model work automatically), recurrent state queues fed back
exactly like modeld.py does.

Usage:
  .venv\\Scripts\\python src\\run_model.py --model big --rhd                                # webcam
  .venv\\Scripts\\python src\\run_model.py --model big --rhd --source data\\raw\\videos\\road_guwahati.mp4
  .venv\\Scripts\\python src\\run_model.py --model big --rhd --source data\\raw\\images\\guwahati_uni_gate.jpg --headless --save-image out.jpg
"""
import argparse
import base64
import glob
import os
import pickle
import sys
import time

import cv2
import numpy as np

# --- CUDA DLLs: pip's nvidia-*-cu12 wheels are not on PATH -------------------
# NOTE: keep the add_dll_directory handles alive forever, or Windows drops them.
_DLL_HANDLES = []
try:
    import onnxruntime as _ort_probe

    _bins = [os.path.abspath(p) for p in glob.glob(os.path.join(os.path.dirname(_ort_probe.__file__), "..", "nvidia", "*", "bin"))]
    for _p in _bins:
        _DLL_HANDLES.append(os.add_dll_directory(_p))
    # ORT looks up cuDNN's sub-DLLs (cudnn_graph64_9.dll etc.) via PATH, not the
    # add_dll_directory list -- prepend the nvidia wheel bin dirs there too.
    os.environ["PATH"] = os.pathsep.join(_bins) + os.pathsep + os.environ.get("PATH", "")
except Exception:
    pass

try:
    import onnx
except ImportError:
    onnx = None
import onnxruntime as ort

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from video_io import (  # noqa: E402
    DEFAULT_HFOV_DEG,
    IMG_EXTS,
    MODEL_HZ,
    iter_video_frames,
    load_image_bgr,
    prepare_frame,
    safe_cap_fps,
    upscale_for_display,
)

# --- model constants, copied from openpilot/selfdrive/modeld/constants.py ----
IDX_N = 33
T_IDXS = [10.0 * (i / 32) ** 2 for i in range(IDX_N)]
X_IDXS = np.array([192.0 * (i / 32) ** 2 for i in range(IDX_N)], dtype=np.float64)

# virtual camera, common/transformations/model.py (same for small MED and big SBIG inputs)
MODEL_W, MODEL_H = 512, 256
MED_FL, MED_CX, MED_CY = 910.0, 256.0, 47.6

DESIRE_LEN = 8
ROOT_DIR = os.path.dirname(_HERE)
SMALL_MODEL_CANDIDATES = (
    os.path.join(ROOT_DIR, "models", "driving_supercombo.onnx"),
    os.path.join(ROOT_DIR, "openpilot-repo", "openpilot", "selfdrive", "modeld", "models", "driving_supercombo.onnx"),
)
SMALL_MODEL_PATH = next((p for p in SMALL_MODEL_CANDIDATES if os.path.isfile(p)), SMALL_MODEL_CANDIDATES[0])
BIG_MODEL_PATH = os.path.join(ROOT_DIR, "models", "big_driving_supercombo.onnx")
MODEL_PATH_DEFAULT = SMALL_MODEL_PATH

# Fallback slice table (small driving_supercombo.onnx); real slices are loaded
# from the ONNX file's `output_slices` metadata so big/small both work.
DEFAULT_SLICES = {
    "lane_lines": slice(0, 528),
    "lane_lines_prob": slice(528, 536),
    "road_edges": slice(536, 800),
    "meta": slice(800, 855),
    "desire_pred": slice(855, 887),
    "pose": slice(887, 899),
    "wide_from_device_euler": slice(899, 905),
    "road_transform": slice(905, 917),
    "plan": slice(917, 1907),
    "lead": slice(1907, 2051),
    "lead_prob": slice(2051, 2054),
    "desire_state": slice(2054, 2062),
}


def load_model_metadata(model_path):
    """Read `output_slices` and `model_checkpoint` from ONNX metadata."""
    slices = dict(DEFAULT_SLICES)
    checkpoint = ""
    if onnx is None:
        return slices, checkpoint
    try:
        m = onnx.load(model_path, load_external_data=False)
        props = {p.key: p.value for p in m.metadata_props}
        if "output_slices" in props:
            slices = pickle.loads(base64.b64decode(props["output_slices"]))
        checkpoint = props.get("model_checkpoint", "")
    except Exception as e:
        print(f"WARNING: could not read ONNX metadata ({e}); using default small-model slices", file=sys.stderr)
    return slices, checkpoint


def make_zero_state(sess):
    """Build zero-initialized recurrent state queues matching the loaded ONNX graph."""
    shapes = {inp.name: tuple(int(d) for d in inp.shape) for inp in sess.get_inputs()}
    return {
        "state_img_q": np.zeros(shapes["state_img_q"], dtype=np.uint8),
        "state_desire_q": np.zeros(shapes["state_desire_q"], dtype=np.float32),
        "state_feat_q": np.zeros(shapes["state_feat_q"], dtype=np.float32),
    }


class GpuRunner:
    """Zero-copy double-buffered CUDA IOBinding runner (keeps the big recurrent
    state queues permanently in GPU VRAM instead of copying ~8.4 MB/frame
    over PCIe to/from CPU every frame). Falls back cleanly to sess.run on CPU."""

    def __init__(self, sess, on_cuda):
        self.sess = sess
        self.on_cuda = on_cuda
        self.shapes = {i.name: tuple(int(d) for d in i.shape) for i in sess.get_inputs()}
        self.oshapes = {o.name: tuple(int(d) for d in o.shape) for o in sess.get_outputs()}
        self.parity = 0
        if on_cuda:
            self.new_img = ort.OrtValue.ortvalue_from_numpy(np.zeros(self.shapes["new_img"], dtype=np.uint8), "cuda", 0)
            self.desire = ort.OrtValue.ortvalue_from_numpy(np.zeros(self.shapes["desire"], dtype=np.float32), "cuda", 0)
            self.traffic = ort.OrtValue.ortvalue_from_numpy(np.zeros(self.shapes["traffic_convention"], dtype=np.float32), "cuda", 0)
            self.action_t = ort.OrtValue.ortvalue_from_numpy(np.zeros(self.shapes["action_t"], dtype=np.float32), "cuda", 0)
            self.st_img = [ort.OrtValue.ortvalue_from_numpy(np.zeros(self.shapes["state_img_q"], dtype=np.uint8), "cuda", 0) for _ in range(2)]
            self.st_des = [ort.OrtValue.ortvalue_from_numpy(np.zeros(self.shapes["state_desire_q"], dtype=np.float32), "cuda", 0) for _ in range(2)]
            self.st_feat = [ort.OrtValue.ortvalue_from_numpy(np.zeros(self.shapes["state_feat_q"], dtype=np.float32), "cuda", 0) for _ in range(2)]
            self.out_raw = ort.OrtValue.ortvalue_from_numpy(np.zeros(self.oshapes["outputs"], dtype=np.float32), "cuda", 0)
            self.bindings = []
            for p in (0, 1):
                io = sess.io_binding()
                io.bind_ortvalue_input("new_img", self.new_img)
                io.bind_ortvalue_input("desire", self.desire)
                io.bind_ortvalue_input("traffic_convention", self.traffic)
                io.bind_ortvalue_input("action_t", self.action_t)
                io.bind_ortvalue_input("state_img_q", self.st_img[p])
                io.bind_ortvalue_input("state_desire_q", self.st_des[p])
                io.bind_ortvalue_input("state_feat_q", self.st_feat[p])
                io.bind_ortvalue_output("outputs", self.out_raw)
                io.bind_ortvalue_output("next_state_img_q", self.st_img[1 - p])
                io.bind_ortvalue_output("next_state_desire_q", self.st_des[1 - p])
                io.bind_ortvalue_output("next_state_feat_q", self.st_feat[1 - p])
                self.bindings.append(io)
            self._z_img = np.zeros(self.shapes["state_img_q"], dtype=np.uint8)
            self._z_des = np.zeros(self.shapes["state_desire_q"], dtype=np.float32)
            self._z_feat = np.zeros(self.shapes["state_feat_q"], dtype=np.float32)
            self._prev_meta = {}
        else:
            self.state = make_zero_state(sess)

    def reset(self):
        self.parity = 0
        if self.on_cuda:
            self.st_img[0].update_inplace(self._z_img)
            self.st_des[0].update_inplace(self._z_des)
            self.st_feat[0].update_inplace(self._z_feat)
            self._prev_meta.clear()
        else:
            self.state = make_zero_state(self.sess)

    def step(self, new_img_np, desire_np, traffic_np, action_t_np):
        if self.on_cuda:
            self.new_img.update_inplace(new_img_np)
            for name, buf, arr in (("desire", self.desire, desire_np),
                                   ("traffic", self.traffic, traffic_np),
                                   ("action_t", self.action_t, action_t_np)):
                b = arr.tobytes()
                if self._prev_meta.get(name) != b:
                    buf.update_inplace(arr)
                    self._prev_meta[name] = b
            self.sess.run_with_iobinding(self.bindings[self.parity])
            self.parity ^= 1
            return self.out_raw.numpy()
        feed = {
            "new_img": new_img_np,
            "desire": desire_np,
            "traffic_convention": traffic_np,
            "action_t": action_t_np,
            **self.state,
        }
        raw, self.state["state_img_q"], self.state["state_desire_q"], self.state["state_feat_q"] = self.sess.run(
            ["outputs", "next_state_img_q", "next_state_desire_q", "next_state_feat_q"], feed)
        return raw


def resolve_model_path(spec):
    low = spec.lower()
    if low == "small":
        return SMALL_MODEL_PATH
    if low == "big":
        return BIG_MODEL_PATH
    return spec


# --- output parsing, ported from selfdrive/modeld/parse_model_outputs.py -----
def safe_exp(x):
    return np.exp(np.clip(x, -np.inf, 11))


def sigmoid(x):
    return 1.0 / (1.0 + safe_exp(-x))


def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    x = safe_exp(x)
    return x / np.sum(x, axis=axis, keepdims=True)


def parse_mdn(raw, out_shape):
    """raw: (n,) flat mu||logstd pairs -> (mu, std) reshaped to out_shape."""
    half = raw.shape[0] // 2
    mu = raw[:half].reshape(out_shape)
    std = safe_exp(raw[half:]).reshape(out_shape)
    return mu, std


def parse_outputs(raw, slices=None):
    if slices is None:
        slices = DEFAULT_SLICES
    raw = raw[0] if raw.ndim == 2 else raw
    outs = {}
    outs["lane_lines"], outs["lane_lines_stds"] = parse_mdn(raw[slices["lane_lines"]], (4, IDX_N, 2))
    outs["lane_lines_prob"] = sigmoid(raw[slices["lane_lines_prob"]])  # [1::2] are the 4 probs
    outs["road_edges"], outs["road_edges_stds"] = parse_mdn(raw[slices["road_edges"]], (2, IDX_N, 2))
    outs["meta"] = sigmoid(raw[slices["meta"]])
    outs["desire_pred"] = softmax(raw[slices["desire_pred"]].reshape(4, DESIRE_LEN))
    outs["pose"], outs["pose_stds"] = parse_mdn(raw[slices["pose"]], (6,))
    outs["plan"], outs["plan_stds"] = parse_mdn(raw[slices["plan"]], (IDX_N, 15))
    # lead is non-MHP in both small & big exports: 144 = 2 * (3 leads * 6 traj * 4: x,y,v,a)
    outs["lead"], outs["lead_stds"] = parse_mdn(raw[slices["lead"]], (3, 6, 4))
    outs["lead_prob"] = sigmoid(raw[slices["lead_prob"]])
    outs["desire_state"] = softmax(raw[slices["desire_state"]])
    if "action" in slices:
        outs["action"] = raw[slices["action"]]
    return outs


# --- geometry: the tinygrad warp, reproduced with OpenCV ----------------------
# The model takes TWO warped views of the road: slot 0 through the narrow
# virtual camera (fl=910) and slot 1 through a 2x wider one (fl=455, "sbig").
# On single-camera devices modeld feeds both slots from the same sensor with
# different warp matrices -- we do the same from one webcam/video frame.
SBIG_FL, SBIG_CX, SBIG_CY = 455.0, 256.0, 0.5 * (256 + MED_CY)


def warp_matrix(src_w, src_h, hfov_deg, pitch_deg, fl, cx, cy, yaw_deg=0.0):
    """3x3 mapping model-image pixels -> source-image pixels for one slot.

    Constructs an exact level "look-at" camera basis aiming straight at the
    road's vanishing point (yaw_deg right+, pitch_deg up+ / down-):
      - model ray [0,0,1] lands EXACTLY on the vanishing point pixel
      - model x-axis stays parallel to the horizon (zero roll)
    """
    fl_src = (src_w / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
    k_src = np.array([[fl_src, 0, src_w / 2.0], [0, fl_src, src_h / 2.0], [0, 0, 1]], dtype=np.float64)
    k_model_inv = np.array([[1.0 / fl, 0, -cx / fl], [0, 1.0 / fl, -cy / fl], [0, 0, 1]], dtype=np.float64)
    # Build target forward ray r_z in source view frame (x right, y down, z fwd)
    tx = np.tan(np.radians(yaw_deg))
    ty = -np.tan(np.radians(pitch_deg))
    r_z = np.array([tx, ty, 1.0], dtype=np.float64)
    r_z /= np.linalg.norm(r_z)
    up_down = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    r_x = np.cross(up_down, r_z)
    r_x /= np.linalg.norm(r_x)
    r_y = np.cross(r_z, r_x)
    rot = np.column_stack([r_x, r_y, r_z])
    return k_src @ rot @ k_model_inv


def warp_matrices(src_w, src_h, hfov_deg, pitch_deg, no_warp, yaw_deg=0.0):
    """(main, wide) model->source homographies for the two model slots."""
    if not no_warp:
        return (warp_matrix(src_w, src_h, hfov_deg, pitch_deg, MED_FL, MED_CX, MED_CY, yaw_deg=yaw_deg),
                warp_matrix(src_w, src_h, hfov_deg, pitch_deg, SBIG_FL, SBIG_CX, SBIG_CY, yaw_deg=yaw_deg))
    m_main = np.array([[src_w / MODEL_W, 0, 0], [0, src_h / MODEL_H, 0], [0, 0, 1]], dtype=np.float64)
    s = MED_FL / SBIG_FL
    a = np.array([[s, 0, MED_CX - s * SBIG_CX], [0, s, MED_CY - s * SBIG_CY], [0, 0, 1]], dtype=np.float64)
    return m_main, m_main @ a


def pack_frame(bgr, m_model2src):
    """BGR frame -> [6,128,256] uint8, bit-identical layout to the device warp
    (tinygrad compile_warp.py frames_to_tensor): Y quarter-split into 4
    channels (even/odd rows x even/odd cols), then U, then V at half res.
    Nearest-neighbour sampling, coordinates clipped -- same as the warp."""
    h, w = bgr.shape[:2]
    if w % 2 or h % 2:
        bgr = cv2.resize(bgr, (w - w % 2, h - h % 2), interpolation=cv2.INTER_AREA)
        h, w = bgr.shape[:2]
    i420 = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420).reshape(-1)
    y_plane = i420[:h * w].reshape(h, w)
    u_plane = i420[h * w:h * w + (h * w) // 4].reshape(h // 2, w // 2)
    v_plane = i420[h * w + (h * w) // 4:].reshape(h // 2, w // 2)

    y_warp = cv2.warpPerspective(y_plane, m_model2src.astype(np.float64), (MODEL_W, MODEL_H),
                                 flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    # UV_SCALE trick from compile_warp.py: scale the homography for half-res planes
    m_uv = m_model2src * np.array([[1.0, 1.0, 0.5], [1.0, 1.0, 0.5], [2.0, 2.0, 1.0]])
    u_warp = cv2.warpPerspective(u_plane, m_uv, (MODEL_W // 2, MODEL_H // 2),
                                 flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    v_warp = cv2.warpPerspective(v_plane, m_uv, (MODEL_W // 2, MODEL_H // 2),
                                 flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)

    packed = np.stack([
        y_warp[0::2, 0::2], y_warp[1::2, 0::2],
        y_warp[0::2, 1::2], y_warp[1::2, 1::2],
        u_warp, v_warp,
    ]).astype(np.uint8)
    assert packed.shape == (6, MODEL_H // 2, MODEL_W // 2), packed.shape
    return packed


# --- overlay -------------------------------------------------------------------
def model_px_to_src(pts_model, m_model2src):
    """pts_model: (N,2) pixels in the 512x256 model canvas -> source pixels."""
    hom = np.concatenate([pts_model, np.ones((len(pts_model), 1))], axis=1)
    out = hom @ m_model2src.T
    return out[:, :2] / out[:, 2:3]


def calib_to_model_px(xyz):
    """Model output frame (x fwd, y RIGHT, z DOWN -- road surface sits at
    z ~= +1.25, the camera height) -> model canvas pixels. x must be > 0."""
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    u = MED_CX + MED_FL * y / x
    v = MED_CY + MED_FL * z / x
    return np.stack([u, v], axis=1)


def draw_polyline(img, pts_src, color, thickness=3):
    h, w = img.shape[:2]
    pts = []

    def flush():
        if len(pts) > 1:
            cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, color, thickness, cv2.LINE_AA)

    for p in pts_src:
        in_frame = -w * 0.05 <= p[0] <= w * 1.05 and -h * 0.05 <= p[1] <= h * 1.05
        jump = bool(pts) and np.hypot(*(p - pts[-1])) > 0.22 * w
        if in_frame and not jump:
            pts.append(p)
        else:
            flush()
            pts = [p] if in_frame else []
    flush()


def draw_overlay(frame, outs, m_model2src, warped_view, hud_lines):
    img = frame.copy()
    h, w = img.shape[:2]
    # Scale strokes and text nicely from 640x360 up to 4K phone photos
    s = max(0.55, min(w, h) / 720.0)
    t_bold = max(2, int(round(3.5 * s)))
    t_thin = max(1, int(round(2.2 * s)))
    font = cv2.FONT_HERSHEY_SIMPLEX

    def project(xyz):
        return model_px_to_src(calib_to_model_px(xyz), m_model2src)

    # lane lines: [4, 33, 2] (y, z) at X_IDXS; indices 1,2 are the ego lane
    lane_probs = outs["lane_lines_prob"][1::2]
    for i in range(4):
        yz = outs["lane_lines"][i]
        xyz = np.stack([X_IDXS, yz[:, 0], yz[:, 1]], axis=1)
        ok = (xyz[:, 0] > 2.0) & (xyz[:, 0] < 60.0) & (np.abs(xyz[:, 1]) < 12.0)
        if ok.sum() < 2:
            continue
        is_ego = i in (1, 2)
        prob = float(lane_probs[i])
        if is_ego and prob > 0.4:
            color = (0, 255, 0) if prob > 0.7 else (0, 220, 220)
            thick = t_bold
        elif prob > 0.5:
            color = (120, 255, 120)
            thick = t_thin
        else:
            continue
        draw_polyline(img, project(xyz[ok]), color, thick)

    # road edges (suppress wildly uncertain far-field points)
    for i in range(2):
        yz = outs["road_edges"][i]
        y_std = outs["road_edges_stds"][i, :, 0]
        xyz = np.stack([X_IDXS, yz[:, 0], yz[:, 1]], axis=1)
        ok = (xyz[:, 0] > 2.0) & (xyz[:, 0] < 60.0) & (np.abs(xyz[:, 1]) < 15.0) & (y_std < 3.0)
        if ok.sum() >= 2:
            draw_polyline(img, project(xyz[ok]), (0, 165, 255), max(2, int(round(2.5 * s))))

    # planned path (plan positions, xyz over time)
    plan_xyz = outs["plan"][:, 0:3]
    ok = (plan_xyz[:, 0] > 0.5) & (plan_xyz[:, 0] < 150.0)
    if ok.sum() >= 2:
        draw_polyline(img, project(plan_xyz[ok]), (255, 255, 0), max(2, int(round(2.8 * s))))

    # lead vehicles: lead[i] rows are t=0,2,4..10s, cols (x, y, v, a)
    for i in range(3):
        prob = float(outs["lead_prob"][i])
        if prob < 0.35:
            continue
        x, y, v, a = outs["lead"][i, 0]
        if not (2.0 < x < 120.0):
            continue
        # vehicle centre ~0.55m below camera axis (z down+); box 1.8m x 1.5m
        c_model = calib_to_model_px(np.array([[x, y, 0.55]]))[0]
        bw = MED_FL * 1.8 / x
        bh = MED_FL * 1.5 / x
        corners_model = np.array([
            [c_model[0] - bw / 2, c_model[1] - bh / 2],
            [c_model[0] + bw / 2, c_model[1] - bh / 2],
            [c_model[0] + bw / 2, c_model[1] + bh / 2],
            [c_model[0] - bw / 2, c_model[1] + bh / 2],
        ])
        corners_src = model_px_to_src(corners_model, m_model2src).astype(np.int32)
        cv2.polylines(img, [corners_src], True, (255, 0, 255), max(2, int(round(2.5 * s))), cv2.LINE_AA)
        v_kmh = v * 3.6
        if abs(v_kmh) < 0.5:
            v_kmh = 0.0
        label = f"LEAD {x:.0f}m {v_kmh:.0f}km/h p={prob:.2f}"
        fscale = 0.52 * s
        fthick = max(1, int(round(1.5 * s)))
        (tw, th), _ = cv2.getTextSize(label, font, fscale, fthick)
        top_y = int(np.min(corners_src[:, 1]))
        cx_src = int(np.mean(corners_src[:, 0]))
        lx = int(np.clip(cx_src - tw // 2, 4, max(4, w - tw - 8)))
        ly = int(np.clip(top_y - 8, th + 6, h - 6))
        cv2.rectangle(img, (lx - 4, ly - th - 4), (lx + tw + 4, ly + 4), (0, 0, 0), -1)
        cv2.putText(img, label, (lx, ly), font, fscale, (255, 100, 255), fthick, cv2.LINE_AA)

    # inset: what the model actually sees (warped view), bottom-left
    if warped_view is not None:
        iw = min(int(round(256 * s)), max(128, w // 3))
        ih = iw // 2
        inset = cv2.resize(warped_view, (iw, ih))
        pad = max(6, int(round(8 * s)))
        x0, y0 = pad, h - ih - pad
        if y0 >= 0 and x0 + iw <= w:
            img[y0:y0 + ih, x0:x0 + iw] = inset
            cv2.rectangle(img, (x0, y0), (x0 + iw, y0 + ih), (255, 255, 255), max(1, int(round(s))))
            lscale = 0.42 * s
            cv2.putText(img, "MODEL VIEW", (x0 + 6, y0 + int(16 * s)), font, lscale, (255, 255, 255), max(1, int(round(s))), cv2.LINE_AA)

    # HUD
    fscale = 0.50 * s
    fthick = max(1, int(round(1.2 * s)))
    step_y = int(round(24 * s))
    pad = max(6, int(round(8 * s)))
    y = int(round(24 * s))
    for line in hud_lines:
        (tw, th), _ = cv2.getTextSize(line, font, fscale, fthick)
        cv2.rectangle(img, (pad, y - th - 4), (pad + tw + 10, y + 6), (0, 0, 0), -1)
        cv2.putText(img, line, (pad + 5, y), font, fscale, (0, 255, 0), fthick, cv2.LINE_AA)
        y += step_y
    return img


# --- main -----------------------------------------------------------------------
def open_source(src):
    backends = (cv2.CAP_DSHOW, cv2.CAP_MSMF) if os.name == "nt" else (cv2.CAP_ANY,)
    if src == "webcam":
        for backend in backends:
            cap = cv2.VideoCapture(0, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                ret, frame = cap.read()
                if ret and frame is not None:
                    return cap, "webcam"
            cap.release()
        raise RuntimeError("no webcam found on index 0")
    if src.isdigit():
        cap = cv2.VideoCapture(int(src), backends[0])
        if not cap.isOpened():
            raise RuntimeError(f"could not open camera {src}")
        return cap, f"camera {src}"
    if os.path.isfile(src):
        return ("image:" + src) if src.lower().endswith(IMG_EXTS) else cv2.VideoCapture(src), src
    return cv2.VideoCapture(src), src


def calibrate_pitch(runner, frame, hfov_deg, no_warp, slices, traffic, action_t, fallback_pitch=-4.0, warmup=6):
    """Sweep physically sane dashcam pitches on one frame; the model's lane
    confidence peaks when the road horizon lands on model row ~47.6.

    Sign note (image y points DOWN):
      negative pitch -> maps horizon LOWER in the image (aims down at road)
      positive pitch -> maps horizon HIGHER in the image (aims up at sky)

    If no pitch achieves real lane confidence (sum < 0.45, e.g. unpaved dirt
    track or congested street), return fallback_pitch instead of chasing noise
    into the sky."""
    candidates = list(range(-10, 5, 2))
    best_pitch, best_score, scores = fallback_pitch, -1.0, []
    coarse = [-10, -6, -2, 2]
    checked = {}
    desire = np.zeros((DESIRE_LEN,), dtype=np.float32)

    def eval_pitch(cand):
        if cand in checked:
            return checked[cand]
        runner.reset()
        m, m_wide = warp_matrices(frame.shape[1], frame.shape[0], hfov_deg, float(cand), no_warp)
        new_img = np.ascontiguousarray(np.stack([pack_frame(frame, m), pack_frame(frame, m_wide)]))
        outs = None
        for _ in range(warmup):
            raw = runner.step(new_img, desire, traffic, action_t)
            outs = parse_outputs(raw.astype(np.float64), slices)
        lp = outs["lane_lines_prob"][1::2]
        score = float(lp[1] + lp[2])
        checked[cand] = score
        return score

    for cand in coarse:
        sc = eval_pitch(cand)
        scores.append((cand, round(sc, 3)))
        if sc > best_score:
            best_pitch, best_score = float(cand), sc
    for delta in (-2, 2):
        cand = int(best_pitch) + delta
        if cand in candidates and cand not in checked:
            sc = eval_pitch(cand)
            scores.append((cand, round(sc, 3)))
            if sc > best_score:
                best_pitch, best_score = float(cand), sc
    scores.sort()
    print("auto-pitch sweep (pitch: laneL+laneR prob):", scores)
    if best_score < 0.45:
        print(f"auto-pitch: weak lane signal (best={best_score:.2f} < 0.45); using level fallback {fallback_pitch:+.0f} deg")
        return float(fallback_pitch)
    return best_pitch


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default="webcam", help="'webcam', a camera index, a video file, or an image file")
    ap.add_argument("--model", default=MODEL_PATH_DEFAULT, help="'small', 'big', or path to an ONNX file")
    ap.add_argument("--hfov-deg", type=float, default=DEFAULT_HFOV_DEG, help="assumed horizontal FOV of the source camera")
    ap.add_argument("--target-hz", type=float, default=MODEL_HZ, help="model input cadence in Hz (default: 20.0; 0 = raw frames)")
    ap.add_argument("--pitch-deg", type=float, default=-4.0, help="camera pitch, degrees (negative aims horizon DOWN at road)")
    ap.add_argument("--yaw-deg", type=float, default=0.0, help="camera yaw, degrees (positive aims RIGHT)")
    ap.add_argument("--auto-foe", action="store_true",
                    help="estimate one-shot pitch+yaw from optical-flow vanishing point")
    ap.add_argument("--online-cal", action="store_true",
                    help="enable rolling online EMA pitch+yaw tracking frame-by-frame (TSP SDK mode)")
    ap.add_argument("--auto-pitch", action=argparse.BooleanOptionalAction, default=True,
                    help="calibrate camera pitch on the first frame by lane confidence (default: on)")
    ap.add_argument("--rhd", action="store_true", help="right-hand-drive traffic (India/UK/Japan: drive on left)")
    ap.add_argument("--rotate", type=int, default=0, choices=(0, 90, 180, 270),
                    help="rotate input frames clockwise before inference")
    ap.add_argument("--portrait-mode", default="crop", choices=("crop", "pad", "raw"),
                    help="how to handle vertical (h>w) frames: 16:9 road crop (default), letterbox pad, or raw")
    ap.add_argument("--crop-y", type=float, default=0.68,
                    help="vertical center (0=top, 1=bottom) of the 16:9 crop for portrait frames")
    ap.add_argument("--no-warp", action="store_true", help="plain resize instead of virtual-camera warp")
    ap.add_argument("--cpu", action="store_true", help="force CPU instead of CUDA")
    ap.add_argument("--headless", action="store_true", help="no window (for tests / saving output)")
    ap.add_argument("--frames", type=int, default=0, help="stop after N frames (0 = run till quit/EOF)")
    ap.add_argument("--start-sec", type=float, default=0.0, help="start video at this timestamp (seconds)")
    ap.add_argument("--save-every", type=int, default=0, help="also save annotated JPGs every N frames")
    ap.add_argument("--save-dir", default="", help="directory for --save-every snapshots")
    ap.add_argument("--loop", action="store_true", help="loop video/image sources")
    ap.add_argument("--save-image", default="", help="write last annotated frame to this PNG/JPG path")
    ap.add_argument("--save-video", default="", help="write annotated video to this MP4 path")
    ap.add_argument("--display-width", type=int, default=0, help="upscale display canvas before drawing HUD/overlays")
    ap.add_argument("--lat-t", type=float, default=0.25, help="lateral action time (modeld action_t[0])")
    ap.add_argument("--long-t", type=float, default=0.75, help="longitudinal action time (modeld action_t[1])")
    args = ap.parse_args()

    model_path = resolve_model_path(args.model)
    if not os.path.isfile(model_path) or os.path.getsize(model_path) < 1_000_000:
        print(f"model missing or still a Git-LFS pointer: {model_path}", file=sys.stderr)
        return 2

    slices, checkpoint = load_model_metadata(model_path)
    model_size_mb = os.path.getsize(model_path) / 1e6
    model_tag = "BIG" if model_size_mb > 300 else "SMALL"

    providers = ["CPUExecutionProvider"] if args.cpu else ["CUDAExecutionProvider", "CPUExecutionProvider"]
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_opts.log_severity_level = 3  # only errors; provider choice is printed below
    t_load = time.perf_counter()
    sess = ort.InferenceSession(model_path, sess_options=sess_opts, providers=providers)
    provider = sess.get_providers()[0]
    print(f"openpilot {model_tag} model ({model_size_mb:.0f} MB) loaded on {provider} in {time.perf_counter() - t_load:.1f}s")
    if checkpoint:
        print(f"checkpoint: {checkpoint}")

    src_obj, src_name = open_source(args.source)
    is_image = isinstance(src_obj, str) and src_obj.startswith("image:")
    static_frame = None
    if is_image:
        static_frame = load_image_bgr(src_obj[len("image:"):])
        if static_frame is None:
            print(f"could not read image {args.source}", file=sys.stderr)
            return 2
    cap = None if (is_image or isinstance(src_obj, str)) else src_obj
    is_live = args.source == "webcam" or args.source.isdigit()
    if cap is not None and not is_live and args.start_sec > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, args.start_sec * 1000.0)

    # double-buffered zero-copy GPU state queues on CUDA (falls back to CPU)
    runner = GpuRunner(sess, on_cuda=(provider == "CUDAExecutionProvider"))
    desire = np.zeros((DESIRE_LEN,), dtype=np.float32)
    traffic = np.array([[0.0, 1.0]] if args.rhd else [[1.0, 0.0]], dtype=np.float32)
    conv_tag = "RHD" if args.rhd else "LHD"
    action_t = np.array([[args.lat_t, args.long_t]], dtype=np.float32)

    # camera pitch/yaw calibration (optical-flow FOE or rolling online EMA)
    pitch_deg = args.pitch_deg
    yaw_deg = args.yaw_deg
    pending_raw = None
    foe_ok = False
    online_cal = None
    cal_tag = ""
    if args.online_cal and not is_image:
        print(f"online-cal: rolling EMA pitch+yaw enabled (init p={pitch_deg:+.1f} y={yaw_deg:+.1f} @hfov={args.hfov_deg:.0f})")
    elif args.auto_foe and not is_image and os.path.isfile(args.source):
        from calibrate import check_foe_sanity, estimate_foe, foe_to_pitch_yaw
        fx, fy, fw, fh, inl = estimate_foe(
            args.source, start_sec=args.start_sec,
            rotate_deg=args.rotate, portrait_mode=args.portrait_mode, crop_y=args.crop_y,
        )
        p_est, y_est = foe_to_pitch_yaw(fx, fy, fw, fh, args.hfov_deg)
        status, reason = check_foe_sanity(p_est, y_est, inl)
        if status == "OK":
            pitch_deg, yaw_deg = p_est, y_est
            foe_ok = True
            print(f"auto-foe: FOE=({fx:.0f},{fy:.0f}) [{fy/fh*100:.0f}% down] inliers={inl} "
                  f"=> pitch={pitch_deg:+.1f} deg, yaw={yaw_deg:+.1f} deg (@hfov={args.hfov_deg:.0f})")
        else:
            print(f"auto-foe: rejected ({reason}); keeping pitch={pitch_deg:+.1f} yaw={yaw_deg:+.1f}")

    if not args.online_cal and not foe_ok and args.auto_pitch:
        calib_raw = static_frame
        if calib_raw is None and cap is not None:
            ret, calib_raw = cap.read()
            if ret and calib_raw is not None:
                pending_raw = calib_raw
            else:
                calib_raw = None
        if calib_raw is not None:
            calib_frame, cbox = prepare_frame(calib_raw, args.rotate, args.portrait_mode, args.crop_y)
            if cbox is not None:
                print(f"portrait framing ({args.portrait_mode}): {calib_raw.shape[1]}x{calib_raw.shape[0]} -> crop y={cbox[1]}..{cbox[1]+cbox[3]} ({cbox[2]}x{cbox[3]})")
            pitch_deg = calibrate_pitch(runner, calib_frame, args.hfov_deg, args.no_warp, slices, traffic, action_t, fallback_pitch=args.pitch_deg)
            print(f"auto-pitch: using pitch {pitch_deg:+.0f} deg (default was {args.pitch_deg:+.0f})")
    runner.reset()

    def iter_frames():
        nonlocal pending_raw
        if is_image:
            while True:
                prep, _ = prepare_frame(static_frame, args.rotate, args.portrait_mode, args.crop_y)
                yield prep
                if not args.loop:
                    break
            return
        if is_live:
            min_dt = (1.0 / args.target_hz) if (args.target_hz and args.target_hz > 0) else 0.0
            last_t = 0.0
            while True:
                if pending_raw is not None:
                    raw_f, pending_raw = pending_raw, None
                else:
                    ret, raw_f = cap.read()
                    if not ret or raw_f is None:
                        break
                now_l = time.perf_counter()
                if min_dt > 0 and last_t > 0 and (now_l - last_t) < min_dt:
                    time.sleep(min_dt - (now_l - last_t))
                last_t = time.perf_counter()
                prep, _ = prepare_frame(raw_f, args.rotate, args.portrait_mode, args.crop_y)
                yield prep
            return
        while True:
            for prep, _, _ in iter_video_frames(
                cap, target_hz=args.target_hz, rotate_deg=args.rotate,
                portrait_mode=args.portrait_mode, crop_y=args.crop_y, first_raw=pending_raw,
            ):
                pending_raw = None
                yield prep
            if not args.loop:
                break
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, args.start_sec) * 1000.0)

    writer = None
    last_annotated = None
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
    n = 0
    times_ms = []
    t_last_print = 0.0
    pace_tag = f"{args.target_hz:.0f}Hz" if (args.target_hz and args.target_hz > 0) else "raw-fps"
    print(f"source: {src_name}  [{conv_tag}, {pace_tag}, hfov={args.hfov_deg:.0f}, pitch={pitch_deg:+.1f}deg, yaw={yaw_deg:+.1f}deg, portrait={args.portrait_mode}]  (ESC/q to quit)")
    for frame in iter_frames():
        if args.online_cal and not is_image:
            if online_cal is None:
                from calibrate import OnlineCalibrator
                online_cal = OnlineCalibrator(
                    frame.shape[1], frame.shape[0], hfov_deg=args.hfov_deg,
                    init_pitch=args.pitch_deg, init_yaw=args.yaw_deg,
                )
            pitch_deg, yaw_deg, cal_tag = online_cal.update(frame)
        m, m_wide = warp_matrices(frame.shape[1], frame.shape[0], args.hfov_deg, pitch_deg, args.no_warp, yaw_deg=yaw_deg)
        # single camera -> both slots, like modeld's 1-cam mode (different warps)
        new_img = np.stack([pack_frame(frame, m), pack_frame(frame, m_wide)])

        t0 = time.perf_counter()
        raw = runner.step(np.ascontiguousarray(new_img), desire, traffic, action_t)
        ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(ms)
        outs = parse_outputs(raw.astype(np.float64), slices)

        warped_view = cv2.warpPerspective(frame, m, (MODEL_W, MODEL_H),
                                          flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        lane_probs = outs["lane_lines_prob"][1::2]
        plan_v = outs["plan"][2, 3]   # ego velocity x at t~0.04s
        plan_a = outs["plan"][2, 6]
        lead_i = int(np.argmax(outs["lead_prob"]))
        plan_v_kmh = plan_v * 3.6
        if abs(plan_v_kmh) < 0.5:
            plan_v_kmh = 0.0
        plan_a_disp = 0.0 if abs(plan_a) < 0.05 else plan_a
        lead_v_kmh = outs["lead"][lead_i, 0, 2] * 3.6
        if abs(lead_v_kmh) < 0.5:
            lead_v_kmh = 0.0
        cal_hud = f" [{cal_tag}]" if cal_tag else ""
        hud = [
            f"openpilot {model_tag} | {provider} | {ms:.0f}ms | {conv_tag} {pace_tag}{cal_hud} | p{pitch_deg:+.1f} y{yaw_deg:+.1f} fov{args.hfov_deg:.0f} | f{n}",
            f"speed(plan) {plan_v_kmh:.0f} km/h  accel {plan_a_disp:+.1f} m/s2",
            f"lane L p={lane_probs[1]:.2f} y={outs['lane_lines'][1,0,0]:+.1f}m | "
            f"R p={lane_probs[2]:.2f} y={outs['lane_lines'][2,0,0]:+.1f}m",
            f"lead p={outs['lead_prob'][lead_i]:.2f} x={outs['lead'][lead_i,0,0]:.0f}m "
            f"v={lead_v_kmh:.0f}km/h",
            f"engaged p={outs['meta'][0]:.2f}  desire={int(np.argmax(outs['desire_state']))}",
        ]
        disp_frame, m_disp, _ = upscale_for_display(frame, m, args.display_width)
        annotated = draw_overlay(disp_frame, outs, m_disp, warped_view, hud)
        last_annotated = annotated

        if args.save_every and args.save_dir and (n % args.save_every == 0):
            cv2.imwrite(os.path.join(args.save_dir, f"frame_{n:04d}.jpg"), annotated)

        if writer is None and args.save_video:
            vh, vw = annotated.shape[:2]
            writer_fps = float(args.target_hz) if (not is_image and args.target_hz and args.target_hz > 0) else (
                safe_cap_fps(cap) if cap is not None else MODEL_HZ
            )
            writer = cv2.VideoWriter(args.save_video, cv2.VideoWriter_fourcc(*"mp4v"), writer_fps, (vw, vh))
            if not writer.isOpened():
                print(f"WARNING: could not open video writer for {args.save_video}", file=sys.stderr)
                writer = None
        if writer is not None:
            writer.write(annotated)

        if not args.headless:
            cv2.imshow("openpilot (webcam port) - ESC/q quit", annotated)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break

        now = time.time()
        if now - t_last_print > 1.0:
            t_last_print = now
            print(f"[{n}] {ms:.0f}ms laneL p={lane_probs[1]:.2f} laneR p={lane_probs[2]:.2f} "
                  f"lead p={outs['lead_prob'][lead_i]:.2f} x={outs['lead'][lead_i,0,0]:.0f}m "
                  f"plan_v={plan_v*3.6:.0f}km/h")

        n += 1
        if args.frames and n >= args.frames:
            break
        if is_image and not args.loop and not args.frames and not args.headless:
            break

    if writer is not None:
        writer.release()
    if args.save_image and last_annotated is not None:
        if cv2.imwrite(args.save_image, last_annotated):
            print(f"saved {args.save_image}")
    if cap is not None:
        cap.release()
    if not args.headless:
        cv2.destroyAllWindows()
    steady = times_ms[2:] if len(times_ms) > 4 else times_ms
    if steady:
        print(f"done: {n} frames on {provider} | median={np.median(steady):.1f}ms p95={np.percentile(steady, 95):.1f}ms")
    else:
        print(f"done: {n} frames on {provider}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
