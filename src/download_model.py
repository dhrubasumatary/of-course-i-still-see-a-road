#!/usr/bin/env python3
"""Download and SHA256-verify openpilot ONNX models (`small`, `big`) and Apache-2.0 `rtdetr`.

Models:
  small:  69.7 MB FP32 supercombo from commaai/openpilot-lfs bucket (MIT)
  big:    792.4 MB FP16 supercombo from commaai/openpilot_driving_models (MIT)
  rtdetr: 82.6 MB RT-DETR R18vd COCO+Objects365 ONNX (Apache-2.0)

Usage:
  .venv\\Scripts\\python.exe src\\download_model.py
  .venv\\Scripts\\python.exe src\\download_model.py --models big rtdetr
  .venv\\Scripts\\python.exe src\\download_model.py --verify-only
"""
import argparse
import hashlib
import os
import sys
import time
import urllib.request

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT_DIR, "models")

MODELS = {
    "small": {
        "url": (
            "https://huggingface.co/buckets/commaai/openpilot-lfs/resolve/sha256/"
            "586696c9557db8523c1bf47d21e6dcb6bfd7a6076eab39e550dbaa21cf80840c"
        ),
        "bytes": 69_699_274,
        "sha256": "586696C9557DB8523C1BF47D21E6DCB6BFD7A6076EAB39E550DBAA21CF80840C",
        "dest": os.path.join(MODELS_DIR, "driving_supercombo.onnx"),
    },
    "big": {
        "url": (
            "https://huggingface.co/commaai/openpilot_driving_models/resolve/main/"
            "8d736683-fed4-4e48-96fd-eae5d9d5bc56/12864/big_driving_supercombo.onnx"
        ),
        "bytes": 792_430_559,
        "sha256": "87FE86CA0813C099EFDDF9173BA503BE2E40EA4C5362C36812A44141F4CB07D4",
        "dest": os.path.join(MODELS_DIR, "big_driving_supercombo.onnx"),
    },
    "rtdetr": {
        "url": (
            "https://huggingface.co/onnx-community/rtdetr_r18vd_coco_o365/resolve/main/"
            "onnx/model.onnx"
        ),
        "bytes": 82_572_357,
        "sha256": "6C74A62251534F427294342508A162A7CD142418B4DD6222D0D0198851724BFA",
        "dest": os.path.join(MODELS_DIR, "rtdetr_r18vd.onnx"),
    },
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def verify(name, spec, path=None):
    target = path or spec["dest"]
    if not os.path.isfile(target):
        print(f"[{name}] MISSING: {target}", file=sys.stderr)
        return False
    sz = os.path.getsize(target)
    digest = sha256_file(target)
    ok_sz = sz == spec["bytes"]
    ok_sha = digest == spec["sha256"]
    print(f"[{name}] size:   {sz} bytes (expected {spec['bytes']}) -> {'OK' if ok_sz else 'MISMATCH'}")
    print(f"[{name}] sha256: {digest} -> {'OK' if ok_sha else 'MISMATCH'}")
    return ok_sz and ok_sha


def download(name, spec, path=None):
    dest = path or spec["dest"]
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + ".part"
    t0 = time.time()
    last = 0.0
    req = urllib.request.Request(spec["url"], headers={"User-Agent": "of-course-i-still-see-a-road/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
        total = int(r.headers.get("Content-Length", spec["bytes"]))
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
                print(f"[{name}] {done/1e6:.1f}/{total/1e6:.1f} MB ({100*done/total:.1f}%) @ {spd:.1f} MB/s", flush=True)
    os.replace(part, dest)
    print(f"[{name}] Downloaded {dest} in {time.time() - t0:.1f}s")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", default=["small", "big"], choices=tuple(MODELS.keys()))
    ap.add_argument("--dest", default="", help="override output file (only when fetching 1 model)")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    if args.dest and len(args.models) > 1:
        print("--dest can only be used with a single --models target", file=sys.stderr)
        return 2

    all_ok = True
    for name in args.models:
        spec = MODELS[name]
        dest = args.dest or spec["dest"]
        if args.verify_only:
            all_ok &= verify(name, spec, dest)
            continue
        if os.path.isfile(dest) and verify(name, spec, dest):
            print(f"[{name}] Already present and verified.")
            continue
        download(name, spec, dest)
        all_ok &= verify(name, spec, dest)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
