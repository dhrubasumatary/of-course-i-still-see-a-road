#!/usr/bin/env python3
"""Estimate dashcam horizon (pitch & yaw) via forward-motion optical flow.

When a camera moves forward, static background points radiate outward from
one point in the image: the Focus of Expansion (FOE) = vanishing point.
RANSAC over optical-flow rays filtered by outward dot product recovers the
camera's pitch and yaw even on unmarked Indian / Himalayan roads.

Usage:
  .venv\\Scripts\\python.exe src\\calibrate.py data\\raw\\videos\\us_la_freeway_25s.mp4
  .venv\\Scripts\\python.exe src\\calibrate.py data\\raw\\videos\\us_la_freeway_25s.mp4 --save results\\comparisons\\cal_us_la.jpg
"""
import argparse
from collections import deque
import os
import sys

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from video_io import DEFAULT_HFOV_DEG, MODEL_HZ, iter_video_frames  # noqa: E402


def extract_flow_vectors(prev_gray, curr_gray, w, h, min_mag=1.8):
    """Extract moderate forward-motion sparse Lucas-Kanade vectors in the road/sky band.

    Returns (p0, flow, med_mag) or (None, None, 0.0) when sparse tracking fails.
    """
    pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=160, qualityLevel=0.02, minDistance=14)
    if pts is None or len(pts) < 12:
        return None, None, 0.0
    nxt_pts, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, curr_gray, pts, None, winSize=(19, 19), maxLevel=3,
    )
    good = status.reshape(-1) == 1
    if not np.any(good):
        return None, None, 0.0
    p0 = pts[good].reshape(-1, 2)
    flow = nxt_pts[good].reshape(-1, 2) - p0
    mag = np.hypot(flow[:, 0], flow[:, 1])
    med_mag = float(np.median(mag)) if len(mag) else 0.0
    keep = (mag > min_mag) & (mag < 0.08 * w)
    keep &= (p0[:, 1] > 0.15 * h) & (p0[:, 1] < 0.88 * h)
    if int(keep.sum()) < 6:
        return None, None, med_mag
    return p0[keep], flow[keep], med_mag


def fit_foe_ransac(p0, flow, w, h, seed=42, n_iter=600):
    """Estimate (foe_x, foe_y, n_inliers) from flow vectors with outward-ray check.

    In pure forward motion every stationary background pixel moves outward from
    the FOE, so `(p0 - foe) . flow > 0`. Enforcing that sign keeps oncoming and
    crossing vehicles from voting as collinear inliers.
    """
    p0 = np.asarray(p0, dtype=np.float64)
    flow = np.asarray(flow, dtype=np.float64)
    if len(p0) < 2:
        return w / 2.0, h / 2.0, 0

    if len(p0) > 5000:
        idx = np.random.default_rng(0).choice(len(p0), 5000, replace=False)
        p0, flow = p0[idx], flow[idx]

    mag = np.hypot(flow[:, 0], flow[:, 1])
    valid = mag > 1e-6
    p0, flow, mag = p0[valid], flow[valid], mag[valid]
    if len(p0) < 2:
        return w / 2.0, h / 2.0, 0

    # Unit normal to flow vector: line ax + by + c = 0
    n = np.stack([-flow[:, 1], flow[:, 0]], axis=1) / mag[:, None]
    c = -np.sum(n * p0, axis=1, keepdims=True)
    L = np.concatenate([n, c], axis=1)

    rng = np.random.default_rng(seed)
    thresh = 0.015 * w  # ~19 px at 1280w, ~10 px at 640w
    best_pt = np.array([w / 2.0, h / 2.0], dtype=np.float64)
    best_inliers = np.zeros(len(L), dtype=bool)
    best_count = 0

    i1 = rng.integers(0, len(L), n_iter)
    i2 = rng.integers(0, len(L), n_iter)
    for a, b in zip(i1, i2):
        if a == b:
            continue
        p = np.cross(L[a], L[b])
        if abs(p[2]) < 1e-6:
            continue
        x, y = p[0] / p[2], p[1] / p[2]
        if not (0.15 * w <= x <= 0.85 * w and 0.10 * h <= y <= 0.90 * h):
            continue
        # Both sampled seed rays must actually point outward from candidate FOE
        if ((p0[a, 0] - x) * flow[a, 0] + (p0[a, 1] - y) * flow[a, 1]) <= 0.0:
            continue
        if ((p0[b, 0] - x) * flow[b, 0] + (p0[b, 1] - y) * flow[b, 1]) <= 0.0:
            continue
        dist = np.abs(L[:, 0] * x + L[:, 1] * y + L[:, 2])
        outward = ((p0[:, 0] - x) * flow[:, 0] + (p0[:, 1] - y) * flow[:, 1]) > 0.0
        inl = (dist < thresh) & outward
        cnt = int(inl.sum())
        if cnt > best_count:
            best_count = cnt
            best_inliers = inl
            best_pt = np.array([x, y], dtype=np.float64)

    if best_count >= 10:
        Li = L[best_inliers]
        sol, _, _, _ = np.linalg.lstsq(Li[:, :2], -Li[:, 2], rcond=None)
        if 0.05 * w <= sol[0] <= 0.95 * w and 0.05 * h <= sol[1] <= 0.95 * h:
            outward_ref = ((p0[:, 0] - sol[0]) * flow[:, 0] + (p0[:, 1] - sol[1]) * flow[:, 1]) > 0.0
            dist_ref = np.abs(L[:, 0] * sol[0] + L[:, 1] * sol[1] + L[:, 2])
            inl_ref = (dist_ref < thresh) & outward_ref
            if int(inl_ref.sum()) >= best_count:
                best_pt = sol
                best_count = int(inl_ref.sum())

    return float(best_pt[0]), float(best_pt[1]), int(best_count)


def estimate_foe(video_path, start_sec=0.0, max_pairs=75, step=2, save_debug="",
                 rotate_deg=0, portrait_mode="crop", crop_y=0.68, n_chunks=3):
    """Estimate (foe_x, foe_y, w, h, n_inliers) in prepared frame coordinates.

    Splits the window into short temporal chunks and takes the median FOE across
    chunks so a brief turn or hairpin does not pull the physical camera angle.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video_path}")
    if start_sec > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000.0)

    # Pull 20 Hz frames and take every `step`-th (~100 ms baseline for step=2)
    stream = iter_video_frames(
        cap, target_hz=MODEL_HZ, max_frames=(max_pairs * step + 1),
        rotate_deg=rotate_deg, portrait_mode=portrait_mode, crop_y=crop_y,
    )
    first = next(stream, None)
    if first is None:
        cap.release()
        raise RuntimeError(f"empty video: {video_path}")
    prev, _, _ = first
    h, w = prev.shape[:2]
    prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
    debug_frame = prev.copy()

    n_chunks = max(1, int(n_chunks))
    per_chunk = max(1, (max_pairs + n_chunks - 1) // n_chunks)
    chunk_ests = []
    total_inl = 0
    for _ in range(n_chunks):
        pts_list, flow_list = [], []
        for _ in range(per_chunk):
            curr = None
            for _ in range(step):
                nxt = next(stream, None)
                if nxt is None:
                    curr = None
                    break
                curr = nxt[0]
            if curr is None:
                break
            curr_gray = cv2.cvtColor(curr, cv2.COLOR_BGR2GRAY)
            pk, fk, _ = extract_flow_vectors(prev_gray, curr_gray, w, h)
            if pk is not None:
                pts_list.append(pk)
                flow_list.append(fk)
            prev_gray = curr_gray
        if pts_list:
            cx, cy, cinl = fit_foe_ransac(np.vstack(pts_list), np.vstack(flow_list), w, h)
            chunk_ests.append((cx, cy, cinl))
            total_inl += cinl
    cap.release()

    if not chunk_ests:
        return w / 2.0, h / 2.0, w, h, 0

    strong = [c for c in chunk_ests if c[2] >= 30] or chunk_ests
    foe_x = float(np.median([c[0] for c in strong]))
    foe_y = float(np.median([c[1] for c in strong]))
    n_inl = int(total_inl)
    if save_debug:
        os.makedirs(os.path.dirname(save_debug) or ".", exist_ok=True)
        cv2.line(debug_frame, (0, int(foe_y)), (w, int(foe_y)), (0, 255, 255), 2)
        cv2.line(debug_frame, (int(foe_x), 0), (int(foe_x), h), (0, 255, 255), 1)
        cv2.circle(debug_frame, (int(foe_x), int(foe_y)), 12, (0, 0, 255), 3)
        cv2.circle(debug_frame, (w // 2, h // 2), 6, (255, 0, 0), 2)
        cv2.putText(debug_frame, f"FOE ({foe_x:.0f},{foe_y:.0f}) [{foe_y/h*100:.0f}% down] inliers={n_inl}",
                    (16, 36), cv2.FONT_HERSHEY_SIMPLEX, max(0.55, w / 1600.0), (0, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(save_debug, debug_frame)
    return foe_x, foe_y, w, h, n_inl


def foe_to_pitch_yaw(foe_x, foe_y, w, h, hfov_deg):
    """Convert Focus of Expansion pixel to (pitch_deg, yaw_deg) matching run_model.warp_matrix()."""
    fl = (w / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
    pitch_deg = -np.degrees(np.arctan((foe_y - h / 2.0) / fl))
    yaw_deg = np.degrees(np.arctan((foe_x - w / 2.0) / fl))
    return float(pitch_deg), float(yaw_deg)


def check_foe_sanity(pitch_deg, yaw_deg, inliers, min_inliers=120,
                     pitch_range=(-20.0, 5.0), yaw_limit=25.0):
    """Flag implausible FOE estimates instead of silently trusting noisy angles."""
    if inliers < min_inliers:
        return "REJECTED", f"low_inliers({inliers}<{min_inliers})"
    if not (pitch_range[0] <= pitch_deg <= pitch_range[1]):
        return "REJECTED", f"pitch_out_of_range({pitch_deg:+.1f} not in [{pitch_range[0]:+.0f},{pitch_range[1]:+.0f}])"
    if abs(yaw_deg) > yaw_limit:
        return "REJECTED", f"yaw_out_of_range({yaw_deg:+.1f} > +-{yaw_limit:.0f})"
    return "OK", "ok"


class OnlineCalibrator:
    """Rolling EMA pitch/yaw calibrator gated by motion & outward-ray sanity checks.

    Mirrors openpilot's online calibrationd concept for arbitrary uncalibrated
    dashcams (no CAN speed / IMU required): accumulates a short sliding buffer
    of 100 ms flow pairs while moving, runs outward-ray RANSAC, rejects stationary
    or wild estimates, and smoothly tracks mount shifts over bumps and hills.
    """

    def __init__(self, w, h, hfov_deg=DEFAULT_HFOV_DEG, init_pitch=-4.0, init_yaw=0.0,
                 ema_alpha=0.18, flow_stride=2, window_pairs=6, eval_every=2,
                 min_pair_med_px=2.0, min_inliers=45, max_step_deg=1.5,
                 pitch_range=(-20.0, 5.0), yaw_limit=25.0):
        self.w = int(w)
        self.h = int(h)
        self.hfov_deg = float(hfov_deg)
        self.pitch_deg = float(init_pitch)
        self.yaw_deg = float(init_yaw)
        self.ema_alpha = float(ema_alpha)
        self.flow_stride = max(1, int(flow_stride))
        self.eval_every = max(1, int(eval_every))
        self.min_pair_med_px = float(min_pair_med_px)
        self.min_inliers = int(min_inliers)
        self.max_step_deg = float(max_step_deg)
        self.pitch_range = pitch_range
        self.yaw_limit = float(yaw_limit)

        self._buf = deque(maxlen=max(1, int(window_pairs)))
        self._prev_gray = None
        self._frame_count = 0
        self._pair_count = 0
        self.valid_updates = 0
        self.last_inliers = 0
        self.status = "INIT"

    def update(self, frame):
        """Process one prepared 20 Hz frame and return (pitch_deg, yaw_deg, status)."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        self._frame_count += 1
        if self._prev_gray is None:
            self._prev_gray = gray
            self.status = "CALIBRATING"
            return self.pitch_deg, self.yaw_deg, self.status

        if (self._frame_count - 1) % self.flow_stride != 0:
            return self.pitch_deg, self.yaw_deg, self.status

        pk, fk, med_mag = extract_flow_vectors(self._prev_gray, gray, self.w, self.h)
        self._prev_gray = gray
        if med_mag < self.min_pair_med_px or pk is None:
            self.status = "FROZEN_STOP"
            return self.pitch_deg, self.yaw_deg, self.status

        self._buf.append((pk, fk))
        self._pair_count += 1
        if self._pair_count % self.eval_every != 0 or len(self._buf) < 2:
            self.status = "ONLINE_OK" if self.valid_updates >= 4 else "CALIBRATING"
            return self.pitch_deg, self.yaw_deg, self.status

        all_p = np.vstack([p for p, _ in self._buf])
        all_f = np.vstack([f for _, f in self._buf])
        fx, fy, inl = fit_foe_ransac(all_p, all_f, self.w, self.h)
        p_cand, y_cand = foe_to_pitch_yaw(fx, fy, self.w, self.h, self.hfov_deg)
        ok, reason = check_foe_sanity(
            p_cand, y_cand, inl, min_inliers=self.min_inliers,
            pitch_range=self.pitch_range, yaw_limit=self.yaw_limit,
        )
        self.last_inliers = inl
        if ok != "OK":
            self.status = f"HOLD({reason.split('(')[0]})"
            return self.pitch_deg, self.yaw_deg, self.status

        dp = float(np.clip(self.ema_alpha * (p_cand - self.pitch_deg), -self.max_step_deg, self.max_step_deg))
        dy = float(np.clip(self.ema_alpha * (y_cand - self.yaw_deg), -self.max_step_deg, self.max_step_deg))
        self.pitch_deg += dp
        self.yaw_deg += dy
        self.valid_updates += 1
        self.status = "ONLINE_OK" if self.valid_updates >= 4 else "CALIBRATING"
        return self.pitch_deg, self.yaw_deg, self.status


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video")
    ap.add_argument("--start-sec", type=float, default=0.0)
    ap.add_argument("--hfov-deg", type=float, default=DEFAULT_HFOV_DEG)
    ap.add_argument("--rotate", type=int, default=0, choices=(0, 90, 180, 270))
    ap.add_argument("--portrait-mode", default="crop", choices=("crop", "pad", "raw"))
    ap.add_argument("--crop-y", type=float, default=0.68)
    ap.add_argument("--save", default="")
    args = ap.parse_args()
    fx, fy, w, h, inl = estimate_foe(
        args.video, args.start_sec, save_debug=args.save,
        rotate_deg=args.rotate, portrait_mode=args.portrait_mode, crop_y=args.crop_y,
    )
    pitch, yaw = foe_to_pitch_yaw(fx, fy, w, h, args.hfov_deg)
    status, reason = check_foe_sanity(pitch, yaw, inl)
    print(f"{os.path.basename(args.video)}: {w}x{h}  FOE=({fx:.1f}, {fy:.1f}) [{fy/h*100:.1f}% down]  "
          f"inliers={inl}  @hfov={args.hfov_deg:.0f} => pitch={pitch:+.1f} deg, yaw={yaw:+.1f} deg  [{status}: {reason}]")


if __name__ == "__main__":
    sys.exit(main())
