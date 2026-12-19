#!/usr/bin/env python3
"""Download and slice the 15 public YouTube benchmark clips referenced in data/manifest.csv.

Requires `yt-dlp` and `ffmpeg` on PATH. Local Guwahati clips (`source_ref=local:...`)
are skipped cleanly.

Usage:
  python src/fetch_clips.py --dry-run
  python src/fetch_clips.py
  python src/fetch_clips.py --ids us_la_freeway mumbai_monsoon
"""
import argparse
import csv
import os
import re
import shutil
import subprocess
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_YT_RE = re.compile(r"^youtube:([A-Za-z0-9_-]+)@(\d{2}:\d{2})-(\d{2}:\d{2})$")


def _mmss_to_sec(mmss):
    m, s = mmss.split(":")
    return int(m) * 60 + int(s)


def parse_youtube_source_ref(ref):
    """Parse `youtube:<id>@MM:SS-MM:SS` -> (video_id, start_s, end_s) or None."""
    m = _YT_RE.match((ref or "").strip())
    if not m:
        return None
    start_s = _mmss_to_sec(m.group(2))
    end_s = _mmss_to_sec(m.group(3))
    if end_s <= start_s:
        raise ValueError(f"invalid clip window in {ref}")
    return m.group(1), start_s, end_s


def build_commands(video_id, start_s, end_s, out_path):
    url = f"https://www.youtube.com/watch?v={video_id}"
    dur = end_s - start_s
    dl_cmd = [
        "yt-dlp", "--js-runtimes", "node",
        "-f", "bv*[height<=720][ext=mp4]/bv*[height<=720]/b[ext=mp4]/b",
        "--download-sections", f"*{start_s}-{end_s}",
        "--force-keyframes-at-cuts",
        "-o", out_path,
        url,
    ]
    norm_cmd = [
        "ffmpeg", "-y", "-v", "error", "-i", out_path,
        "-t", str(dur), "-c:v", "libx264", "-preset", "fast", "-crf", "22",
        "-pix_fmt", "yuv420p", "-an", out_path + ".norm.mp4",
    ]
    return dl_cmd, norm_cmd


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default=os.path.join(ROOT_DIR, "data", "manifest.csv"))
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not args.dry_run:
        for tool in ("yt-dlp", "ffmpeg"):
            if shutil.which(tool) is None:
                print(f"MISSING tool on PATH: {tool}", file=sys.stderr)
                return 2

    wanted = set(args.ids) if args.ids else None
    with open(args.manifest, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    count = 0
    for r in rows:
        if r["kind"] != "video":
            continue
        if wanted and r["id"] not in wanted:
            continue
        parsed = parse_youtube_source_ref(r.get("source_ref", ""))
        if not parsed:
            print(f"[skip local] {r['id']}")
            continue
        vid, ss, es = parsed
        dest = os.path.join(ROOT_DIR, r["file"])
        if os.path.isfile(dest) and not args.overwrite:
            print(f"[exists] {r['id']} -> {r['file']}")
            continue
        dl_cmd, norm_cmd = build_commands(vid, ss, es, dest)
        if args.dry_run:
            print(f"[plan] {r['id']}: {' '.join(dl_cmd)}")
            count += 1
            continue
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        print(f"[fetch] {r['id']} ({vid} {ss}s..{es}s) -> {r['file']}")
        subprocess.run(dl_cmd, check=True)
        subprocess.run(norm_cmd, check=True)
        os.replace(dest + ".norm.mp4", dest)
        count += 1
    print(f"done ({count} clip actions)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
