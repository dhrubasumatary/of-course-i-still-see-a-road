#!/usr/bin/env python3
"""Download and SHA256-verify comma.ai's big_driving_supercombo.onnx model.

Matches the exact checkpoint shipped with openpilot's chestnut build:
  f22e06e5-3b3f-48d2-a6b9-2f32dc20e707/56320/8d736683-fed4-4e48-96fd-eae5d9d5bc56/12864

Usage:
  .venv\\Scripts\\python.exe src\\download_model.py
  .venv\\Scripts\\python.exe src\\download_model.py --verify-only
"""
import argparse
import hashlib
import os
import sys
import time
import urllib.request

MODEL_URL = (
    "https://huggingface.co/commaai/openpilot_driving_models/resolve/main/"
    "8d736683-fed4-4e48-96fd-eae5d9d5bc56/12864/big_driving_supercombo.onnx"
)
EXPECTED_BYTES = 792_430_559
EXPECTED_SHA256 = "87FE86CA0813C099EFDDF9173BA503BE2E40EA4C5362C36812A44141F4CB07D4"

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DEST = os.path.join(ROOT_DIR, "models", "big_driving_supercombo.onnx")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def verify(path):
    if not os.path.isfile(path):
        print(f"MISSING: {path}", file=sys.stderr)
        return False
    sz = os.path.getsize(path)
    digest = sha256_file(path)
    ok_sz = sz == EXPECTED_BYTES
    ok_sha = digest == EXPECTED_SHA256
    print(f"size:   {sz} bytes (expected {EXPECTED_BYTES}) -> {'OK' if ok_sz else 'MISMATCH'}")
    print(f"sha256: {digest} -> {'OK' if ok_sha else 'MISMATCH'}")
    return ok_sz and ok_sha


def download(dest):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + ".part"
    t0 = time.time()
    last = 0.0
    req = urllib.request.Request(MODEL_URL, headers={"User-Agent": "of-course-i-still-see-a-road/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
        total = int(r.headers.get("Content-Length", EXPECTED_BYTES))
        done = 0
        while True:
            chunk = r.read(4 * 1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if time.time() - last > 3.0:
                last = time.time()
                spd = done / max(time.time() - t0, 1e-3) / 1e6
                print(f"{done/1e6:.1f}/{total/1e6:.1f} MB ({100*done/total:.1f}%) @ {spd:.1f} MB/s", flush=True)
    os.replace(part, dest)
    print(f"Downloaded {dest} in {time.time() - t0:.1f}s")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dest", default=DEFAULT_DEST)
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    if args.verify_only:
        return 0 if verify(args.dest) else 1
    if os.path.isfile(args.dest) and verify(args.dest):
        print("Already present and verified.")
        return 0
    download(args.dest)
    return 0 if verify(args.dest) else 1


if __name__ == "__main__":
    sys.exit(main())
