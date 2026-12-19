#!/usr/bin/env python3
"""India VRU & telematics failure auditor (openpilot MIT + RT-DETR Apache-2.0).

Cross-checks openpilot's 20 Hz perception (`bothLanes`, `edgeStd`, `lead`,
`engaged`) against an Apache-2.0 RT-DETR detector (`models/rtdetr_r18vd.onnx`,
COCO+Objects365) without AGPL-3.0 dependencies:
  - Flags foreground VRUs (two-wheelers, pedestrians, cattle/dogs) missed by openpilot's lead head
  - Quantifies dense mixed-traffic lane drops
  - Optionally applies face + license-plate privacy blur from detections (DPDP-ready)
  - Supports OnlineCalibrator (--online-cal) rolling pitch/yaw estimation

Usage:
  .venv\\Scripts\\python.exe src\\download_model.py --models big rtdetr
  .venv\\Scripts\\python.exe src\\audit_vru.py --source data\\raw\\videos\\blr_city_dashcam_25s.mp4 --online-cal --blur-privacy --save-image results\\comparisons\\audit_blr.jpg
"""
import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# CUDA DLL setup matching run_model.py
_DLL_HANDLES = []
try:
    import onnxruntime as _ort_probe

    _bins = [os.path.abspath(p) for p in glob.glob(os.path.join(os.path.dirname(_ort_probe.__file__), "..", "nvidia", "*", "bin"))]
    for _p in _bins:
        _DLL_HANDLES.append(os.add_dll_directory(_p))
    os.environ["PATH"] = os.pathsep.join(_bins) + os.pathsep + os.environ.get("PATH", "")
except Exception:
    pass

import onnxruntime as ort  # noqa: E402
import calibrate as cal  # noqa: E402
import run_model as rm  # noqa: E402
from video_io import DEFAULT_HFOV_DEG, MODEL_HZ, iter_video_frames, safe_cap_fps, upscale_for_display  # noqa: E402

RTDETR_DEFAULT = os.path.join(rm.ROOT_DIR, "models", "rtdetr_r18vd.onnx")

ROAD_CLASSES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorbike",
    5: "bus",
    7: "truck",
    9: "traffic_light",
    11: "stop_sign",
    16: "dog",
    17: "horse",
    18: "sheep",
    19: "cow",
}
VRU_LABELS = {"person", "bicycle", "motorbike", "dog", "horse", "sheep", "cow"}
VEHICLE_LABELS = {"car", "bus", "truck", "motorbike"}


def decode_rtdetr_outputs(logits, pred_boxes, img_w, img_h, conf_thresh=0.40, class_map=ROAD_CLASSES):
    """Decode RT-DETR `(300, 80)` logits and normalized `(cx, cy, w, h)` boxes."""
    lg = logits[0] if logits.ndim == 3 else logits
    bx = pred_boxes[0] if pred_boxes.ndim == 3 else pred_boxes
    probs = rm.sigmoid(lg.astype(np.float64))
    scores = probs.max(axis=1)
    cls_ids = probs.argmax(axis=1)

    dets = []
    img_area = max(1.0, float(img_w * img_h))
    for sc, cid, box in zip(scores, cls_ids, bx):
        cid_i = int(cid)
        if sc < conf_thresh or cid_i not in class_map:
            continue
        cx, cy, bw, bh = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        if cy > 0.88 and bh < 0.20:  # ignore ego dashboard hood ornaments/reflections
            continue
        x1 = int(np.clip((cx - bw / 2.0) * img_w, 0, img_w))
        y1 = int(np.clip((cy - bh / 2.0) * img_h, 0, img_h))
        x2 = int(np.clip((cx + bw / 2.0) * img_w, 0, img_w))
        y2 = int(np.clip((cy + bh / 2.0) * img_h, 0, img_h))
        if x2 <= x1 + 1 or y2 <= y1 + 1:
            continue
        label = class_map[cid_i]
        area_frac = ((x2 - x1) * (y2 - y1)) / img_area
        dets.append({
            "cls_id": cid_i,
            "label": label,
            "score": round(float(sc), 3),
            "box": (x1, y1, x2, y2),
            "is_vru": label in VRU_LABELS,
            "area_frac": round(float(area_frac), 4),
        })
    return dets


def box_iou_and_containment(box_a, box_b):
    """Compute (iou, containment_in_b) between two `(x1, y1, x2, y2)` boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0, 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    iou = inter / float(area_a + area_b - inter)
    contain = inter / float(area_a)
    return float(iou), float(contain)


def openpilot_lead_boxes_src(outs, m_model2src, img_w, img_h, prob_thresh=0.35):
    """Project confident openpilot 3D lead predictions into source-frame `[x1, y1, x2, y2]`."""
    boxes = []
    for i in range(3):
        prob = float(outs["lead_prob"][i])
        if prob < prob_thresh:
            continue
        x, y, _, _ = outs["lead"][i, 0]
        if not (2.0 < x < 120.0):
            continue
        c_model = rm.calib_to_model_px(np.array([[float(x), float(y), 0.55]]))[0]
        bw = rm.MED_FL * 1.8 / float(x)
        bh = rm.MED_FL * 1.5 / float(x)
        corners_model = np.array([
            [c_model[0] - bw / 2.0, c_model[1] - bh / 2.0],
            [c_model[0] + bw / 2.0, c_model[1] + bh / 2.0],
        ])
        pts = rm.model_px_to_src(corners_model, m_model2src)
        x1 = int(np.clip(min(pts[0, 0], pts[1, 0]), 0, img_w))
        y1 = int(np.clip(min(pts[0, 1], pts[1, 1]), 0, img_h))
        x2 = int(np.clip(max(pts[0, 0], pts[1, 0]), 0, img_w))
        y2 = int(np.clip(max(pts[0, 1], pts[1, 1]), 0, img_h))
        if x2 > x1 + 2 and y2 > y1 + 2:
            boxes.append((x1, y1, x2, y2))
    return boxes


def classify_frame_risk(outs, dets, img_w, img_h, m_model2src=None, pitch_status="OK"):
    """Identify openpilot blind spots and failure causes on one 20 Hz frame.

    Checks whether each near-corridor VRU actually overlaps an active openpilot
    projected lead box (IoU >= 0.15 or > 35% contained), rather than suppressing
    all alerts whenever openpilot tracks a different truck/car elsewhere.
    """
    lp = outs["lane_lines_prob"][1::2]
    both_lanes = float(lp[1]) > 0.5 and float(lp[2]) > 0.5
    lead_p = float(np.max(outs["lead_prob"]))
    edge_std = float(np.median(outs["road_edges_stds"][:, 4:18, 0]))
    if m_model2src is not None:
        lead_boxes = openpilot_lead_boxes_src(outs, m_model2src, img_w, img_h)
    else:
        lead_boxes = []

    reasons = []
    blind_vrus = []
    traffic_count = 0
    for d in dets:
        if d["label"] in VEHICLE_LABELS or d["is_vru"]:
            traffic_count += 1
        if d["is_vru"]:
            x1, y1, x2, y2 = d["box"]
            cx = 0.5 * (x1 + x2) / max(1, img_w)
            rel_h = (y2 - y1) / max(1, img_h)
            if 0.10 <= cx <= 0.90 and (rel_h >= 0.06 or d["area_frac"] >= 0.004):
                covered = False
                for lb in lead_boxes:
                    iou, contain = box_iou_and_containment(d["box"], lb)
                    if iou >= 0.15 or contain >= 0.35:
                        covered = True
                        break
                if not covered and (m_model2src is not None or lead_p < 0.35):
                    blind_vrus.append(d)

    if blind_vrus:
        reasons.append("vru_blind_spot")
    if traffic_count >= 3 and not both_lanes:
        reasons.append("dense_mixed_traffic_lane_drop")
    elif not both_lanes:
        reasons.append("no_confident_lanes")
    if edge_std > 3.0:
        reasons.append("high_edge_uncertainty")
    if "HOLD" in str(pitch_status) or "REJECT" in str(pitch_status):
        reasons.append("calibration_hold")

    return {
        "both_lanes": both_lanes,
        "lead_p": lead_p,
        "edge_std": edge_std,
        "blind_vrus": blind_vrus,
        "traffic_count": traffic_count,
        "reasons": reasons,
    }


def _blur_roi(img, x1, y1, x2, y2):
    roi = img[y1:y2, x1:x2]
    if roi.size == 0 or roi.shape[0] < 4 or roi.shape[1] < 4:
        return
    k = max(5, (min(roi.shape[:2]) // 3) | 1)
    img[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)


def apply_privacy_blur(frame, dets):
    """Apply face-head and vehicle-plate region blur in-place on a BGR copy."""
    out = frame.copy()
    h, w = out.shape[:2]
    for d in dets:
        x1, y1, x2, y2 = d["box"]
        bw, bh = x2 - x1, y2 - y1
        if d["label"] == "person" and bw >= 12 and bh >= 20:
            _blur_roi(out, max(0, x1), max(0, y1), min(w, x2), min(h, y1 + int(0.38 * bh)))
        elif d["label"] in VEHICLE_LABELS and bw >= 28 and bh >= 18:
            px1 = max(0, x1 + int(0.18 * bw))
            px2 = min(w, x1 + int(0.82 * bw))
            py1 = max(0, y1 + int(0.55 * bh))
            py2 = min(h, y1 + int(0.95 * bh))
            _blur_roi(out, px1, py1, px2, py2)
    return out


def draw_vru_boxes(img, dets, blind_vrus):
    """Draw thin yellow boxes for RT-DETR detections and red alert for blind VRUs."""
    blind_boxes = {d["box"] for d in blind_vrus}
    h, w = img.shape[:2]
    s = max(0.5, min(w, h) / 720.0)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for d in dets:
        x1, y1, x2, y2 = d["box"]
        is_blind = d["box"] in blind_boxes
        color = (0, 60, 255) if is_blind else ((0, 235, 255) if d["is_vru"] else (180, 180, 80))
        thick = 2 if (is_blind or d["is_vru"]) else 1
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
        tag = f"BLIND {d['label']} {d['score']:.2f}" if is_blind else f"{d['label']} {d['score']:.2f}"
        if is_blind or d["is_vru"]:
            cv2.putText(img, tag, (x1, max(16, y1 - 4)), font, 0.45 * s, color, max(1, int(round(s))), cv2.LINE_AA)


class RtdetrDetector:
    """Apache-2.0 RT-DETR R18vd ONNX runner."""

    def __init__(self, model_path=RTDETR_DEFAULT, cpu=False, conf_thresh=0.40):
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"RT-DETR ONNX missing ({model_path}). Run: python src/download_model.py --models rtdetr")
        so = ort.SessionOptions()
        so.log_severity_level = 3
        providers = ["CPUExecutionProvider"] if cpu else ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.sess = ort.InferenceSession(model_path, sess_options=so, providers=providers)
        self.provider = self.sess.get_providers()[0]
        self.input_name = self.sess.get_inputs()[0].name
        self.conf_thresh = float(conf_thresh)

    def detect(self, bgr):
        h, w = bgr.shape[:2]
        rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (640, 640)).astype(np.float32) / 255.0
        inp = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None])
        lg, bx = self.sess.run(None, {self.input_name: inp})
        return decode_rtdetr_outputs(lg, bx, w, h, conf_thresh=self.conf_thresh)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True)
    ap.add_argument("--model", default="big")
    ap.add_argument("--rtdetr-model", default=RTDETR_DEFAULT)
    ap.add_argument("--rhd", action="store_true")
    ap.add_argument("--hfov-deg", type=float, default=DEFAULT_HFOV_DEG)
    ap.add_argument("--pitch-deg", type=float, default=-4.0)
    ap.add_argument("--yaw-deg", type=float, default=0.0)
    ap.add_argument("--online-cal", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--start-sec", type=float, default=0.0)
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--det-stride", type=int, default=1, help="run RT-DETR every N 20Hz steps (default 1 = 20Hz)")
    ap.add_argument("--conf", type=float, default=0.40)
    ap.add_argument("--blur-privacy", action="store_true", help="blur detected person faces & vehicle plates")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--save-image", default="")
    ap.add_argument("--save-video", default="")
    ap.add_argument("--display-width", type=int, default=0, help="upscale display canvas before drawing overlays")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    mpath = rm.resolve_model_path(args.model)
    slices, _ = rm.load_model_metadata(mpath)
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.log_severity_level = 3
    providers = ["CPUExecutionProvider"] if args.cpu else ["CUDAExecutionProvider", "CPUExecutionProvider"]
    op_sess = ort.InferenceSession(mpath, sess_options=so, providers=providers)
    op_prov = op_sess.get_providers()[0]
    runner = rm.GpuRunner(op_sess, on_cuda=(op_prov == "CUDAExecutionProvider"))
    det = RtdetrDetector(args.rtdetr_model, cpu=args.cpu, conf_thresh=args.conf)

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {args.source}")
    if args.start_sec > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, args.start_sec * 1000.0)

    desire = np.zeros((rm.DESIRE_LEN,), dtype=np.float32)
    traffic = np.array([[0.0, 1.0]] if args.rhd else [[1.0, 0.0]], dtype=np.float32)
    action_t = np.array([[0.25, 0.75]], dtype=np.float32)

    online_cal = None
    pitch_deg, yaw_deg = args.pitch_deg, args.yaw_deg
    cal_status = "STATIC"
    last_dets = []
    writer = None
    last_annotated = None
    peak_blind = (-1, None)

    vru_counts = {}
    reason_counts = {}
    both_ok_frames = 0
    blind_frames = 0
    n = 0

    t_start = time.perf_counter()
    for frame, _, _ in iter_video_frames(cap, target_hz=MODEL_HZ, max_frames=args.frames, fallback_fps=safe_cap_fps(cap)):
        fh, fw = frame.shape[:2]
        if args.online_cal:
            if online_cal is None:
                online_cal = cal.OnlineCalibrator(fw, fh, hfov_deg=args.hfov_deg, init_pitch=pitch_deg, init_yaw=yaw_deg)
            pitch_deg, yaw_deg, cal_status = online_cal.update(frame)

        m, m_wide = rm.warp_matrices(fw, fh, args.hfov_deg, pitch_deg, False, yaw_deg=yaw_deg)
        new_img = np.ascontiguousarray(np.stack([rm.pack_frame(frame, m), rm.pack_frame(frame, m_wide)]))
        raw = runner.step(new_img, desire, traffic, action_t)
        outs = rm.parse_outputs(raw.astype(np.float64), slices)

        if n % max(1, args.det_stride) == 0:
            last_dets = det.detect(frame)

        risk = classify_frame_risk(outs, last_dets, fw, fh, m_model2src=m, pitch_status=cal_status)
        if n >= 10:
            both_ok_frames += int(risk["both_lanes"])
            if risk["blind_vrus"]:
                blind_frames += 1
            for d in last_dets:
                if d["is_vru"]:
                    vru_counts[d["label"]] = vru_counts.get(d["label"], 0) + 1
            for rsn in risk["reasons"]:
                reason_counts[rsn] = reason_counts.get(rsn, 0) + 1

        vis_base = apply_privacy_blur(frame, last_dets) if args.blur_privacy else frame
        warped = cv2.warpPerspective(vis_base, m, (rm.MODEL_W, rm.MODEL_H),
                                     flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        hud = [
            f"{cal_status} p{pitch_deg:+.1f} y{yaw_deg:+.1f} f{n}",
            f"lanes={risk['both_lanes']} lead={risk['lead_p']:.2f}",
            f"vru={len([d for d in last_dets if d['is_vru']])} blind={len(risk['blind_vrus'])}",
        ]
        disp_base, m_disp, dscale = upscale_for_display(vis_base, m, args.display_width)
        ann = rm.draw_overlay(disp_base, outs, m_disp, warped, hud)
        if dscale != 1.0:
            dets_disp = [{**d, "box": tuple(int(round(v * dscale)) for v in d["box"])} for d in last_dets]
            blind_disp = [{**d, "box": tuple(int(round(v * dscale)) for v in d["box"])} for d in risk["blind_vrus"]]
        else:
            dets_disp, blind_disp = last_dets, risk["blind_vrus"]
        draw_vru_boxes(ann, dets_disp, blind_disp)
        last_annotated = ann
        score_shot = len(risk["blind_vrus"]) * 10 + len([d for d in last_dets if d["is_vru"]])
        if risk["blind_vrus"] and (score_shot > peak_blind[0]):
            peak_blind = (score_shot, ann)

        if args.save_video:
            if writer is None:
                os.makedirs(os.path.dirname(args.save_video) or ".", exist_ok=True)
                writer = cv2.VideoWriter(args.save_video, cv2.VideoWriter_fourcc(*"mp4v"), MODEL_HZ, (ann.shape[1], ann.shape[0]))
            writer.write(ann)
        n += 1

    cap.release()
    if writer is not None:
        writer.release()

    eval_n = max(1, n - 10)
    summary = {
        "source": args.source,
        "frames": n,
        "target_hz": MODEL_HZ,
        "online_cal": bool(args.online_cal),
        "final_pitch_deg": round(pitch_deg, 2),
        "final_yaw_deg": round(yaw_deg, 2),
        "cal_status": cal_status,
        "both_lanes_pct": round(100.0 * both_ok_frames / eval_n, 1),
        "blind_vru_frames": blind_frames,
        "vru_detections": vru_counts,
        "failure_reasons": reason_counts,
        "privacy_blur": bool(args.blur_privacy),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
    }

    shot = peak_blind[1] if peak_blind[1] is not None else last_annotated
    if args.save_image and shot is not None:
        os.makedirs(os.path.dirname(args.save_image) or ".", exist_ok=True)
        cv2.imwrite(args.save_image, shot)
    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
