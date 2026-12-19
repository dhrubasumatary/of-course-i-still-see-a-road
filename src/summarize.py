#!/usr/bin/env python3
"""Merge optional delta CSV and print tier-level small vs big summary stats."""
import argparse
import csv
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_batch as eb  # noqa: E402

INT_KEYS = ("window_idx", "frames_eval", "ttc_lt_3s_frames")
FLOAT_KEYS = (
    "start_sec", "fps_src", "fps_eval", "hfov_deg", "pitch_deg", "yaw_deg", "ms_median",
    "both_lanes_pct", "max_drop_streak_s", "lane_L_p10", "lane_L_med",
    "lane_R_p10", "lane_R_med", "lead_p_med", "edge_std_med", "edge_std_p90",
    "engaged_med", "hb3_max",
)


def load_excluded_windows(manifest_path):
    """Read (id, window_idx) -> reason exclusions from data/manifest.csv."""
    excluded = {}
    if not os.path.isfile(manifest_path):
        return excluded
    with open(manifest_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            raw = (r.get("exclude_windows") or "").strip()
            if not raw:
                continue
            reason = (r.get("exclude_reason") or "").strip() or "excluded in manifest"
            for tok in raw.replace(",", ";").split(";"):
                tok = tok.strip()
                if tok:
                    excluded[(r["id"], int(tok))] = reason
    return excluded


def cast_rows(rows):
    for r in rows:
        for k in INT_KEYS:
            if k in r and str(r[k]).strip() != "":
                r[k] = int(r[k])
        for k in FLOAT_KEYS:
            if k in r and str(r[k]).strip() != "":
                r[k] = float(r[k])
        r.setdefault("fps_eval", r.get("fps_src", 20.0))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default="results/eval_track_a.csv")
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--merge-delta", default="")
    ap.add_argument("--drop-ids", nargs="*", default=[])
    ap.add_argument("--out-md", default="results/REPORT_AUTO.md")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.csv, encoding="utf-8")))
    if args.drop_ids:
        drop = set(args.drop_ids)
        rows = [r for r in rows if r["id"] not in drop]
    if args.merge_delta and os.path.isfile(args.merge_delta):
        rows.extend(csv.DictReader(open(args.merge_delta, encoding="utf-8")))
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"Merged -> {args.csv} ({len(rows)} rows)")

    meta_path = os.path.splitext(args.csv)[0] + "_meta.json"
    repro_info = ""
    if os.path.isfile(meta_path):
        with open(meta_path, encoding="utf-8") as mf:
            repro_info = json.load(mf).get("repro_info", "")

    excluded = load_excluded_windows(args.manifest)
    cast_rows(rows)
    eb.write_markdown_report(rows, args.out_md, repro_info=repro_info)
    print(f"Wrote {args.out_md} ({len(rows)} rows)\n")
    if excluded:
        print(f"Excluding {len(excluded)} manifest-flagged windows: {sorted(excluded.keys())}")
    print("Tier Summary (clean windows):")
    print(f"{'tier':14s} {'model':5s} {'n':>2s} | {'both med':>8s} {'mean':>6s} | {'edge med':>8s} | {'eng med':>7s} | {'ms med':>6s}")
    print("-" * 72)
    for tier in ("control", "india_hwy", "india_urban", "india_extreme"):
        for mdl in ("small", "big"):
            sub = [
                r for r in rows
                if r["tier"] == tier and r["model"] == mdl
                and (r["id"], r["window_idx"]) not in excluded
            ]
            if not sub:
                continue
            print(
                f"{tier:14s} {mdl:5s} {len(sub):2d} | "
                f"{statistics.median(r['both_lanes_pct'] for r in sub):7.1f}% "
                f"{statistics.mean(r['both_lanes_pct'] for r in sub):5.1f}% | "
                f"{statistics.median(r['edge_std_med'] for r in sub):7.2f}m | "
                f"{statistics.median(r['engaged_med'] for r in sub):7.2f} | "
                f"{statistics.median(r['ms_median'] for r in sub):5.1f}"
            )


if __name__ == "__main__":
    main()
