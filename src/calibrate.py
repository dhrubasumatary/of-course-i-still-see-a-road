#!/usr/bin/env python3
"""Estimate dashcam horizon (pitch & yaw) via forward-motion optical flow.

Why this matters:
  Our old auto-pitch sweep optimized lane-line probability. That breaks on:
    1) Unmarked Indian / Himalayan / dirt roads (no painted lines to score!)
    2) Tilted YouTube dashcams (like us_la_freeway, where 70% of frame is sky)

  When a camera drives forward, static background points radiate outward from
  a single point in the image: the Focus of Expansion (FOE) = vanishing point.
  Finding where those motion vectors intersect recovers the camera's TRUE
  pitch and yaw -- even on a snow pass with zero paint!

Usage:
  .venv\\Scripts\\python.exe src\\calibrate.py data\\raw\\videos\\us_la_freeway_25s.mp4
  .venv\\Scripts\\python.exe src\\calibrate.py data\\raw\\videos\\us_la_freeway_25s.mp4 --save results\\comparisons\\cal_us_la.jpg
"""
import argparse
import os
import sys

import cv2
import numpy as np


def estimate_foe(video_path, start_sec=0.0, max_pairs=120, step=2, save_debug=""):
    """Estimate (foe_x, foe_y) in pixel coordinates using RANSAC on sparse
    Lucas-Kanade optical flow rays. Returns (foe_x, foe_y, w, h, n_inliers)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video_path}")
    if start_sec > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000.0)

    ret, prev = cap.read()
    if not ret or prev is None:
        cap.release()
        raise RuntimeError(f"empty video: {video_path}")
    h, w = prev.shape[:2]
    prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
    debug_frame = prev.copy()

    # Collect lines (ax + by + c = 0) passing through each moving point along its flow vector.
    # For pure forward motion, ALL static background flow rays intersect at the FOE.
    lines = []
    mags = []
    pairs = 0
    while pairs < max_pairs:
        for _ in range(step):
            ret, curr = cap.read()
            if not ret or curr is None:
                break
        if not ret or curr is None:
            break
        curr_gray = cv2.cvtColor(curr, cv2.COLOR_BGR2GRAY)
        pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=160, qualityLevel=0.02, minDistance=14)
        if pts is not None and len(pts) >= 12:
            nxt, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, pts, None,
                                                      winSize=(19, 19), maxLevel=3)
            good = status.reshape(-1) == 1
            p0 = pts[good].reshape(-1, 2)
            p1 = nxt[good].reshape(-1, 2)
            flow = p1 - p0
            mag = np.hypot(flow[:, 0], flow[:, 1])
            # Keep crisp, moderate motion (drop static sky/noise & huge car-cut-in spikes)
            keep = (mag > 1.8) & (mag < 0.08 * w)
            # Exclude bottom 12% (hood/dashboard reflections) and top 15% (timestamps/sky flicker)
            keep &= (p0[:, 1] > 0.15 * h) & (p0[:, 1] < 0.88 * h)
            if keep.sum() >= 6:
                p0k, fk = p0[keep], flow[keep]
                mags.extend((mag[keep] / w).tolist())
                # Unit normal to flow vector: n = (-dy, dx) / |flow|
                mk = np.hypot(fk[:, 0], fk[:, 1])[:, None]
                n = np.stack([-fk[:, 1], fk[:, 0]], axis=1) / mk
                c = -np.sum(n * p0k, axis=1, keepdims=True)
                lines.append(np.concatenate([n, c], axis=1))
        prev_gray = curr_gray
        pairs += 1
    cap.release()

    if not lines:
        return w / 2.0, h / 2.0, w, h, 0

    L = np.vstack(lines)  # (M, 3)
    if len(L) > 5000:
        idx = np.random.default_rng(0).choice(len(L), 5000, replace=False)
        L = L[idx]

    # RANSAC: sample pairs of rays, find their intersection, score by how many rays pass within 12 px
    rng = np.random.default_rng(42)
    thresh = 0.015 * w  # ~19 px at 1280w, ~10 px at 640w
    best_pt, best_inliers = np.array([w / 2.0, h / 2.0]), np.zeros(len(L), dtype=bool)
    n_iter = 600
    i1 = rng.integers(0, len(L), n_iter)
    i2 = rng.integers(0, len(L), n_iter)
    for a, b in zip(i1, i2):
        if a == b:
            continue
        p = np.cross(L[a], L[b])
        if abs(p[2]) < 1e-6:
            continue
        x, y = p[0] / p[2], p[1] / p[2]
        # Physically reasonable FOE stays inside the central image band
        if not (0.15 * w <= x <= 0.85 * w and 0.10 * h <= y <= 0.90 * h):
            continue
        dist = np.abs(L[:, 0] * x + L[:, 1] * y + L[:, 2])
        inl = dist < thresh
        if inl.sum() > best_inliers.sum():
            best_inliers = inl
            best_pt = np.array([x, y])

    # Least-squares refinement on RANSAC inliers
    if best_inliers.sum() >= 10:
        Li = L[best_inliers]
        A = Li[:, :2]
        b = -Li[:, 2]
        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        if 0.05 * w <= sol[0] <= 0.95 * w and 0.05 * h <= sol[1] <= 0.95 * h:
            best_pt = sol

    foe_x, foe_y = float(best_pt[0]), float(best_pt[1])
    if save_debug:
        os.makedirs(os.path.dirname(save_debug) or ".", exist_ok=True)
        cv2.line(debug_frame, (0, int(foe_y)), (w, int(foe_y)), (0, 255, 255), 2)
        cv2.line(debug_frame, (int(foe_x), 0), (int(foe_x), h), (0, 255, 255), 1)
        cv2.circle(debug_frame, (int(foe_x), int(foe_y)), 12, (0, 0, 255), 3)
        cv2.circle(debug_frame, (w // 2, h // 2), 6, (255, 0, 0), 2)
        cv2.putText(debug_frame, f"FOE ({foe_x:.0f},{foe_y:.0f}) [{foe_y/h*100:.0f}% down] inliers={int(best_inliers.sum())}/{len(L)}",
                    (16, 36), cv2.FONT_HERSHEY_SIMPLEX, max(0.55, w / 1600.0), (0, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(save_debug, debug_frame)
    return foe_x, foe_y, w, h, int(best_inliers.sum())


def foe_to_pitch_yaw(foe_x, foe_y, w, h, hfov_deg):
    """Convert Focus of Expansion pixel to (pitch_deg, yaw_deg) matching run_model.warp_matrix().

    Sign convention in run_model.warp_matrix():
      model ray [0,0,1] -> rot_x(pitch) -> [0, -sin(pitch), cos(pitch)]
      y_src = h/2 - fl_src * tan(pitch)
      => pitch = -atan((foe_y - h/2) / fl_src)
    So if the road horizon sits LOWER than center (sky-heavy mount like us_la_freeway),
    foe_y > h/2 -> NEGATIVE pitch (aims virtual camera DOWN at the road!).
    """
    fl = (w / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
    pitch_deg = -np.degrees(np.arctan((foe_y - h / 2.0) / fl))
    yaw_deg = np.degrees(np.arctan((foe_x - w / 2.0) / fl))
    return float(pitch_deg), float(yaw_deg)


def check_foe_sanity(pitch_deg, yaw_deg, inliers, min_inliers=120,
                     pitch_range=(-20.0, 5.0), yaw_limit=25.0):
    """Flag implausible FOE estimates instead of silently trusting bad camera angles
    (e.g. slow walking videos where trees/oncoming traffic fool optical flow).

    Returns (status, reason) where status is 'OK' or 'REJECTED'.
    """
    if inliers < min_inliers:
        return "REJECTED", f"low_inliers({inliers}<{min_inliers})"
    if not (pitch_range[0] <= pitch_deg <= pitch_range[1]):
        return "REJECTED", f"pitch_out_of_range({pitch_deg:+.1f} not in [{pitch_range[0]:+.0f},{pitch_range[1]:+.0f}])"
    if abs(yaw_deg) > yaw_limit:
        return "REJECTED", f"yaw_out_of_range({yaw_deg:+.1f} > +-{yaw_limit:.0f})"
    return "OK", "ok"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video")
    ap.add_argument("--start-sec", type=float, default=0.0)
    ap.add_argument("--hfov-deg", type=float, default=90.0)
    ap.add_argument("--save", default="")
    args = ap.parse_args()
    fx, fy, w, h, inl = estimate_foe(args.video, args.start_sec, save_debug=args.save)
    pitch, yaw = foe_to_pitch_yaw(fx, fy, w, h, args.hfov_deg)
    status, reason = check_foe_sanity(pitch, yaw, inl)
    print(f"{os.path.basename(args.video)}: {w}x{h}  FOE=({fx:.1f}, {fy:.1f}) [{fy/h*100:.1f}% down]  "
          f"inliers={inl}  @hfov={args.hfov_deg:.0f} => pitch={pitch:+.1f} deg, yaw={yaw:+.1f} deg  [{status}: {reason}]")


if __name__ == "__main__":
    sys.exit(main())
