#!/usr/bin/env python3
"""Honest batch evaluator for openpilot ONNX models under real-world chaos.

Upgrades over v1:
  - Transparent FOE sanity guard (reports cal_status=OK|FALLBACK instead of trusting bad angles)
  - Distribution metrics (p10 / median / p90) instead of misleading single averages
  - Worst continuous failure streaks (seconds where both lanes drop below 0.5)
  - Multi-window sampling (--windows N) to expose within-video variance
  - Repeatability check (--repro-check) to quantify GPU FP16 run-to-run drift
  - Auto-generates a clean Markdown summary table (results/REPORT_DRAFT.md)

Usage:
  .venv\\Scripts\\python.exe src\\eval_batch.py --models big --windows 2 --repro-check
  .venv\\Scripts\\python.exe src\\eval_batch.py --models small big --convs rhd --max-frames 300 --save-shots
"""
import argparse
import csv
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calibrate as cal  # noqa: E402
import run_model as rm  # noqa: E402
from video_io import DEFAULT_HFOV_DEG, MODEL_HZ, iter_video_frames, safe_cap_fps  # noqa: E402
import onnxruntime as ort  # noqa: E402

ROOT_DIR = rm.ROOT_DIR


def load_manifest_videos(manifest_path):
    with open(manifest_path, newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["kind"] == "video"]


def compute_window_starts(manifest_row, duration_s, n_windows, max_frames, target_hz=MODEL_HZ):
    """Compute evenly spaced window start timestamps from manifest bounds."""
    base_start = float(manifest_row.get("start_sec") or 0.0)
    if n_windows <= 1 or duration_s < 22.0:
        return [base_start]
    raw_end = manifest_row.get("usable_end_sec") or ""
    usable_end = min(duration_s, float(raw_end)) if str(raw_end).strip() else duration_s
    hz = float(target_hz) if (target_hz and target_hz > 0) else 20.0
    win_sec = max_frames / hz if max_frames else 12.5
    last_start = usable_end - win_sec
    if last_start <= base_start + 3.0:
        return [base_start]
    return [round(float(x), 1) for x in np.linspace(base_start, last_start, n_windows)]


def load_session(model_spec, cpu=False):
    path = rm.resolve_model_path(model_spec)
    if not os.path.isfile(path) or os.path.getsize(path) < 1_000_000:
        raise FileNotFoundError(f"model missing: {path}")
    slices, ckpt = rm.load_model_metadata(path)
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.log_severity_level = 3
    providers = ["CPUExecutionProvider"] if cpu else ["CUDAExecutionProvider", "CPUExecutionProvider"]
    sess = ort.InferenceSession(path, sess_options=so, providers=providers)
    on_cuda = sess.get_providers()[0] == "CUDAExecutionProvider"
    runner = rm.GpuRunner(sess, on_cuda=on_cuda)
    return runner, slices, ckpt, sess.get_providers()[0]


def max_false_streak(ok_mask):
    best, cur = 0, 0
    for ok in ok_mask:
        if not ok:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def eval_video(runner, slices, video_path, rhd, start_sec=0.0, max_frames=250,
               hfov_deg=DEFAULT_HFOV_DEG, fallback_pitch=-4.0, use_foe=True, save_dir="",
               return_trace=False, target_hz=MODEL_HZ):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {video_path}")
    fps_src = safe_cap_fps(cap, MODEL_HZ)
    eval_hz = float(target_hz) if (target_hz and target_hz > 0) else fps_src
    if start_sec > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000.0)

    desire = np.zeros((rm.DESIRE_LEN,), dtype=np.float32)
    traffic = np.array([[0.0, 1.0]] if rhd else [[1.0, 0.0]], dtype=np.float32)
    action_t = np.array([[0.25, 0.75]], dtype=np.float32)

    ret, first_raw = cap.read()
    if not ret or first_raw is None:
        cap.release()
        raise RuntimeError(f"empty video: {video_path}")
    first_frame, _ = rm.prepare_frame(first_raw)

    yaw_deg = 0.0
    cal_status = "LANE_FALLBACK"
    cal_note = "use_foe=False"
    if use_foe:
        fx, fy, fw, fh, inl = cal.estimate_foe(video_path, start_sec=start_sec)
        p_est, y_est = cal.foe_to_pitch_yaw(fx, fy, fw, fh, hfov_deg)
        ok_status, reason = cal.check_foe_sanity(p_est, y_est, inl)
        if ok_status == "OK":
            pitch_deg, yaw_deg = p_est, y_est
            cal_status = "FOE_OK"
            cal_note = f"inl={inl}"
        else:
            pitch_deg = rm.calibrate_pitch(runner, first_frame, hfov_deg, False, slices,
                                           traffic, action_t, fallback_pitch=fallback_pitch)
            cal_status = "FOE_REJECTED"
            cal_note = reason
    else:
        pitch_deg = rm.calibrate_pitch(runner, first_frame, hfov_deg, False, slices,
                                       traffic, action_t, fallback_pitch=fallback_pitch)
    runner.reset()

    lane_l, lane_r, lead_p, engaged, edge_std, hb3, frame_ms = [], [], [], [], [], [], []
    ttc_close_count = 0
    best_shot = (-1.0, None)
    worst_shot = (999.0, None)

    n = 0
    for frame, _, _ in iter_video_frames(
        cap, target_hz=target_hz, max_frames=max_frames,
        fallback_fps=fps_src, first_raw=first_raw,
    ):
        m, m_wide = rm.warp_matrices(frame.shape[1], frame.shape[0], hfov_deg, pitch_deg, False, yaw_deg=yaw_deg)
        new_img = np.ascontiguousarray(np.stack([rm.pack_frame(frame, m), rm.pack_frame(frame, m_wide)]))

        t0 = time.perf_counter()
        raw = runner.step(new_img, desire, traffic, action_t)
        ms = (time.perf_counter() - t0) * 1000.0
        outs = rm.parse_outputs(raw.astype(np.float64), slices)

        if n >= 10:  # skip initial zero-memory warmup frames
            lp = outs["lane_lines_prob"][1::2]
            l_p, r_p = float(lp[1]), float(lp[2])
            lane_score = l_p + r_p
            lead_i = int(np.argmax(outs["lead_prob"]))
            ld_p = float(outs["lead_prob"][lead_i])
            eng = float(outs["meta"][0])
            hb = float(outs["meta"][6])  # HARD_BRAKE_3 at +2s
            re_std = float(np.median(outs["road_edges_stds"][:, 4:18, 0]))
            v_ego = max(0.0, float(outs["plan"][2, 3]))
            lx, _, lv, _ = outs["lead"][lead_i, 0]
            rel_v = v_ego - float(lv)
            if ld_p > 0.5 and rel_v > 0.5 and 2.0 < lx < 80.0 and (lx / rel_v) < 3.0:
                ttc_close_count += 1

            lane_l.append(l_p)
            lane_r.append(r_p)
            lead_p.append(ld_p)
            engaged.append(eng)
            edge_std.append(re_std)
            hb3.append(hb)
            frame_ms.append(ms)

            if save_dir and (lane_score > best_shot[0] or lane_score < worst_shot[0]):
                warped = cv2.warpPerspective(frame, m, (rm.MODEL_W, rm.MODEL_H),
                                             flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                                             borderMode=cv2.BORDER_REPLICATE)
                hud = [
                    f"{'RHD' if rhd else 'LHD'} {eval_hz:.0f}Hz | {cal_status} p{pitch_deg:+.1f} y{yaw_deg:+.1f} | f{n} | {ms:.0f}ms",
                    f"laneL={l_p:.2f} laneR={r_p:.2f} lead={ld_p:.2f} x={lx:.0f}m",
                    f"engaged={eng:.2f} hb3={hb:.2f} edgeStd={re_std:.2f}m",
                ]
                ann = rm.draw_overlay(frame, outs, m, warped, hud)
                if lane_score > best_shot[0]:
                    best_shot = (lane_score, ann)
                if lane_score < worst_shot[0]:
                    worst_shot = (lane_score, ann)
        n += 1

    cap.release()
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        if best_shot[1] is not None:
            cv2.imwrite(os.path.join(save_dir, "best_lane.jpg"), best_shot[1])
        if worst_shot[1] is not None:
            cv2.imwrite(os.path.join(save_dir, "worst_lane.jpg"), worst_shot[1])

    if not frame_ms:
        return None
    l_arr, r_arr = np.array(lane_l), np.array(lane_r)
    e_arr = np.array(edge_std)
    both_mask = (l_arr > 0.5) & (r_arr > 0.5)
    both_ok = float(np.mean(both_mask) * 100.0)
    streak_s = max_false_streak(both_mask) / eval_hz
    stats = {
        "start_sec": round(start_sec, 1),
        "frames_eval": len(frame_ms),
        "fps_src": round(fps_src, 1),
        "fps_eval": round(eval_hz, 1),
        "hfov_deg": round(hfov_deg, 0),
        "cal_status": cal_status,
        "cal_note": cal_note,
        "pitch_deg": round(pitch_deg, 1),
        "yaw_deg": round(yaw_deg, 1),
        "ms_median": round(float(np.median(frame_ms)), 1),
        "both_lanes_pct": round(both_ok, 1),
        "max_drop_streak_s": round(streak_s, 2),
        "lane_L_p10": round(float(np.percentile(l_arr, 10)), 2),
        "lane_L_med": round(float(np.median(l_arr)), 2),
        "lane_R_p10": round(float(np.percentile(r_arr, 10)), 2),
        "lane_R_med": round(float(np.median(r_arr)), 2),
        "lead_p_med": round(float(np.median(lead_p)), 2),
        "edge_std_med": round(float(np.median(e_arr)), 2),
        "edge_std_p90": round(float(np.percentile(e_arr, 90)), 2),
        "engaged_med": round(float(np.median(engaged)), 2),
        "hb3_max": round(float(np.max(hb3)), 3),
        "ttc_lt_3s_frames": ttc_close_count,
    }
    if return_trace:
        return stats, np.stack([l_arr, r_arr, np.array(lead_p)], axis=1)
    return stats


def video_duration_sec(path):
    cap = cv2.VideoCapture(path)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 20.0)
    cnt = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    cap.release()
    return cnt / fps if fps > 0 else 0.0


def write_markdown_report(results, path, repro_info=""):
    tier_order = {"control": 0, "india_hwy": 1, "india_urban": 2, "india_extreme": 3}
    ordered = sorted(
        results,
        key=lambda r: (tier_order.get(r.get("tier", ""), 9), r["id"], r["model"], r["window_idx"]),
    )
    lines = [
        "# Evaluation Report: openpilot on Indian Roads (Auto-Generated)",
        "",
        "> **Scope note:** Perception research only, not a vehicle-control or safety claim.",
        "> Real roads vary frame to frame. Read `bothLanes%`, `max_drop_streak_s`,",
        "> `edgeStd (med / p90)`, `lead_p_med`, and `cal_status` alongside visual frame inspection.",
        "",
    ]
    if repro_info:
        lines += [f"**GPU Repeatability Check:** {repro_info}", ""]
    lines += [
        "| Tier | Clip (model/conv) | Win | Scene Tags | Cal | `p / y` | `bothLanes` | Drop | `edgeStd` m/p90 | `lead` | `eng` | `ms` |",
        "|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in ordered:
        lines.append(
            f"| `{r.get('tier','')}` | `{r['id']}` ({r['model']}/{r['conv']}) | w{r['window_idx']}@{r['start_sec']:.0f}s "
            f"| `{r.get('scene_tags','')}` | `{r['cal_status']}` "
            f"| {r['pitch_deg']:+.1f}°/{r['yaw_deg']:+.1f}° "
            f"| **{r['both_lanes_pct']:.1f}%** | {r['max_drop_streak_s']:.1f}s "
            f"| {r['edge_std_med']:.2f}/{r['edge_std_p90']:.2f} "
            f"| {r['lead_p_med']:.2f} | {r['engaged_med']:.2f} | {r['ms_median']:.1f} |"
        )
    lines.append("")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default=os.path.join(ROOT_DIR, "data", "manifest.csv"))
    ap.add_argument("--models", nargs="+", default=["big"])
    ap.add_argument("--convs", nargs="*", default=None, help="override per-clip manifest RHD/LHD")
    ap.add_argument("--ids", nargs="*", default=None, help="optional subset of manifest IDs")
    ap.add_argument("--windows", type=int, default=1, help="sample N evenly spaced start windows per clip")
    ap.add_argument("--hfov-deg", type=float, default=DEFAULT_HFOV_DEG)
    ap.add_argument("--target-hz", type=float, default=MODEL_HZ, help="model input cadence in Hz (default: 20.0; 0 = raw frames)")
    ap.add_argument("--use-foe", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--max-frames", type=int, default=250)
    ap.add_argument("--repro-check", action="store_true", help="check run-to-run FP16 determinism per model")
    ap.add_argument("--out-csv", default=os.path.join(ROOT_DIR, "results", "eval_track_a.csv"))
    ap.add_argument("--out-md", default=os.path.join(ROOT_DIR, "results", "REPORT_AUTO.md"))
    ap.add_argument("--save-shots", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    rows = load_manifest_videos(args.manifest)
    if args.ids:
        wanted = set(args.ids)
        rows = [r for r in rows if r["id"] in wanted]
    if not rows:
        print("No matching videos in manifest.", file=sys.stderr)
        return 1

    results = []
    repro_notes = []
    for model_spec in args.models:
        runner, slices, ckpt, prov = load_session(model_spec, cpu=args.cpu)
        print(f"\n=== Model: {model_spec} ({prov}) ckpt={ckpt[:24]}... ===")

        if args.repro_check:
            r0 = rows[0]
            vp0 = os.path.join(ROOT_DIR, r0["file"])
            ss0 = float(r0.get("start_sec") or 0.0)
            is_rhd0 = r0["traffic"].strip().upper() == "RHD"
            _, tr1 = eval_video(runner, slices, vp0, is_rhd0, start_sec=ss0, max_frames=80,
                                hfov_deg=args.hfov_deg, use_foe=args.use_foe,
                                return_trace=True, target_hz=args.target_hz)
            _, tr2 = eval_video(runner, slices, vp0, is_rhd0, start_sec=ss0, max_frames=80,
                                hfov_deg=args.hfov_deg, use_foe=args.use_foe,
                                return_trace=True, target_hz=args.target_hz)
            max_diff = float(np.max(np.abs(tr1 - tr2)))
            note = f"`{r0['id']}` ({model_spec}) max_diff=`{max_diff:.6f}` ({len(tr1)} frames @ {args.target_hz:.0f}Hz)"
            repro_notes.append(note)
            print("REPRO CHECK:", note)

        for r in rows:
            vpath = os.path.join(ROOT_DIR, r["file"])
            dur = video_duration_sec(vpath)
            starts = compute_window_starts(r, dur, args.windows, args.max_frames, target_hz=args.target_hz)

            convs = args.convs if args.convs else [r["traffic"].strip().lower()]
            for conv in convs:
                is_rhd = conv == "rhd"
                for wi, s_sec in enumerate(starts):
                    shot_dir = (os.path.join(ROOT_DIR, "results", "eval_shots_v2", f"{r['id']}_{model_spec}_{conv}_w{wi}")
                                if args.save_shots else "")
                    stats = eval_video(runner, slices, vpath, is_rhd, start_sec=s_sec,
                                       max_frames=args.max_frames, hfov_deg=args.hfov_deg,
                                       use_foe=args.use_foe, save_dir=shot_dir, target_hz=args.target_hz)
                    if stats is None:
                        continue
                    rec = {"id": r["id"], "tier": r.get("tier", ""), "location": r["location"],
                           "road_type": r["road_type"], "scene_tags": r.get("scene_tags", ""),
                           "lighting": r["lighting"], "model": model_spec, "conv": conv,
                           "window_idx": wi, **stats}
                    results.append(rec)
                    print(f"  {r['id']:20s} w{wi}@{s_sec:4.0f}s {conv:3s} [{stats['cal_status']:12s}] "
                          f"p={stats['pitch_deg']:+5.1f} y={stats['yaw_deg']:+5.1f} | "
                          f"both={stats['both_lanes_pct']:5.1f}% drop={stats['max_drop_streak_s']:4.1f}s | "
                          f"edge={stats['edge_std_med']:.2f}/{stats['edge_std_p90']:.2f}m | "
                          f"lead={stats['lead_p_med']:.2f} eng={stats['engaged_med']:.2f} {stats['ms_median']:.1f}ms")

    repro_info = "; ".join(repro_notes)
    if results:
        os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
        with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            w.writeheader()
            w.writerows(results)
        write_markdown_report(results, args.out_md, repro_info=repro_info)
        meta_path = os.path.splitext(args.out_csv)[0] + "_meta.json"
        with open(meta_path, "w", encoding="utf-8") as mf:
            json.dump({
                "target_hz": args.target_hz,
                "hfov_deg": args.hfov_deg,
                "windows": args.windows,
                "max_frames": args.max_frames,
                "repro_info": repro_info,
            }, mf, indent=2)
        print(f"\nSaved {len(results)} rows -> {args.out_csv}")
        print(f"Saved report -> {args.out_md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
