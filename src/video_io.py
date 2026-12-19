#!/usr/bin/env python3
"""Shared frame orientation, portrait cropping, and 20 Hz timestamp pacing.

Kept independent of onnx/onnxruntime so light scripts (calibrate.py,
unit tests) can normalize video frames and sample timestamps cleanly.
"""
import cv2
import numpy as np

try:
    from PIL import Image, ImageOps
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
    except Exception:
        pass
    HAS_PIL = True
except Exception:
    HAS_PIL = False

MODEL_HZ = 20.0
DEFAULT_HFOV_DEG = 60.0
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".heic", ".webp")


def load_image_bgr(path):
    """Read still image (including HEIC) and apply EXIF orientation."""
    if HAS_PIL:
        try:
            with Image.open(path) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
        except Exception:
            pass
    return cv2.imread(path)


def prepare_frame(frame, rotate_deg=0, portrait_mode="crop", crop_y=0.68):
    """Normalize rotation and portrait aspect ratio for the horizontal driving model.

    Returns (prepared_frame, crop_box) where crop_box is (x0, y0, w, h) if cropped.
    """
    if rotate_deg == 90:
        frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    elif rotate_deg == 180:
        frame = cv2.rotate(frame, cv2.ROTATE_180)
    elif rotate_deg == 270:
        frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

    h, w = frame.shape[:2]
    if h > w and portrait_mode == "crop":
        # Openpilot expects a landscape straight-ahead dashcam view (16:9).
        # Portrait phone photos usually have excess sky/trees at the top, so
        # center the 16:9 crop band around crop_y (default 68% down the frame).
        cw = w
        ch = max(2, int(round(w * 9.0 / 16.0)))
        ch = min(ch, h)
        yc = int(round(h * crop_y))
        y0 = int(np.clip(yc - ch // 2, 0, h - ch))
        return frame[y0:y0 + ch, 0:cw].copy(), (0, y0, cw, ch)
    if h > w and portrait_mode == "pad":
        tw = max(w, int(round(h * 16.0 / 9.0)))
        canvas = np.zeros((h, tw, 3), dtype=frame.dtype)
        x0 = (tw - w) // 2
        canvas[:, x0:x0 + w] = frame
        return canvas, None
    return frame, None


def resample_timestamps_to_hz(timestamps_s, target_hz=MODEL_HZ):
    """Pick source frame indices closest to each regular `1 / target_hz` tick.

    Maps variable source rates (24/25/30/60 FPS or VFR) onto a uniform
    target cadence without exceeding the video's duration.
    """
    n = len(timestamps_s)
    if n == 0 or target_hz is None or target_hz <= 0:
        return list(range(n))
    t0 = float(timestamps_s[0])
    dt = 1.0 / float(target_hz)
    out = [0]
    k = 1
    i = 1
    last_t = float(timestamps_s[-1]) - t0
    while (k * dt) <= last_t + 1e-6:
        target = k * dt
        while i < n and (float(timestamps_s[i]) - t0) < target:
            i += 1
        if i >= n:
            break
        t_cur = float(timestamps_s[i]) - t0
        t_prv = float(timestamps_s[i - 1]) - t0
        pick = (i - 1) if abs(t_prv - target) <= abs(t_cur - target) else i
        out.append(pick)
        k += 1
    return out


def safe_cap_fps(cap, fallback=MODEL_HZ):
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    return fps if (5.0 <= fps <= 120.0) else float(fallback)


def upscale_for_display(frame, m_model2src, min_width=0):
    """Optionally upscale display canvas before drawing vector HUD/boxes.

    Keeps model warping strictly at native resolution while rendering sharp
    anti-aliased text, boxes, and lane polylines for high-DPI desktop viewing.
    Returns (disp_frame, m_disp, scale).
    """
    h, w = frame.shape[:2]
    if not min_width or w >= min_width:
        return frame, m_model2src, 1.0
    scale = float(min_width) / float(w)
    new_w = (int(round(w * scale)) // 2) * 2
    new_h = (int(round(h * scale)) // 2) * 2
    scale_x = new_w / float(w)
    scale_y = new_h / float(h)
    disp = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
    m_disp = np.diag([scale_x, scale_y, 1.0]) @ m_model2src
    return disp, m_disp, scale_x


def iter_video_frames(cap, target_hz=MODEL_HZ, max_frames=0, fallback_fps=None,
                      rotate_deg=0, portrait_mode="crop", crop_y=0.68, first_raw=None):
    """Stream prepared BGR frames paced to `target_hz` using real frame timestamps.

    Yields `(prepared_frame, raw_index, rel_t_s)`. Falls back smoothly to
    `raw_index / src_fps` if the decoder's `CAP_PROP_POS_MSEC` stalls or jumps.
    """
    src_fps = safe_cap_fps(cap, fallback_fps or MODEL_HZ)

    def read_next(raw_idx):
        nonlocal first_raw
        if first_raw is not None:
            raw, first_raw = first_raw, None
            ret = True
        else:
            ret, raw = cap.read()
        if not ret or raw is None:
            return None
        pos_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
        return raw, pos_ms, raw_idx / src_fps

    first = read_next(0)
    if first is None:
        return
    prev_raw, base_ms, prev_fallback_t = first
    use_pos_msec = None  # auto-detect on frame 1 so post-seek streams don't break
    prev_rel_t = 0.0

    def emit(raw):
        prep, _ = prepare_frame(raw, rotate_deg, portrait_mode, crop_y)
        return prep

    yielded = 0
    yield emit(prev_raw), 0, 0.0
    yielded += 1
    if max_frames and yielded >= max_frames:
        return

    if not target_hz or target_hz <= 0:
        idx = 1
        while not max_frames or yielded < max_frames:
            nxt = read_next(idx)
            if nxt is None:
                break
            raw, _, fb_t = nxt
            yield emit(raw), idx, fb_t
            yielded += 1
            idx += 1
        return

    dt = 1.0 / float(target_hz)
    k = 1
    raw_idx = 1
    prev_idx = 0
    while not max_frames or yielded < max_frames:
        nxt = read_next(raw_idx)
        if nxt is None:
            break
        curr_raw, curr_ms, curr_fb_t = nxt
        if use_pos_msec is None:
            ms_delta = (curr_ms - base_ms) / 1000.0
            use_pos_msec = 0.002 < ms_delta < 2.0
        if use_pos_msec:
            cand_t = (curr_ms - base_ms) / 1000.0
            curr_rel_t = cand_t if cand_t > prev_rel_t + 1e-4 else curr_fb_t
        else:
            curr_rel_t = curr_fb_t

        while (k * dt) <= curr_rel_t + 1e-9 and (not max_frames or yielded < max_frames):
            target_t = k * dt
            if abs(prev_rel_t - target_t) <= abs(curr_rel_t - target_t):
                yield emit(prev_raw), prev_idx, prev_rel_t
            else:
                yield emit(curr_raw), raw_idx, curr_rel_t
            yielded += 1
            k += 1

        prev_raw, prev_idx, prev_rel_t = curr_raw, raw_idx, curr_rel_t
        raw_idx += 1
