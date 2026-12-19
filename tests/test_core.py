#!/usr/bin/env python3
"""Fast CPU-only unit tests for core geometry, packing, parsing, and eval logic.

No GPU, no network, no 792 MB ONNX weights required.
Run:
  .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
import os
import sys
import unittest

import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import audit_vru as av  # noqa: E402
import calibrate as cal  # noqa: E402
import eval_batch as eb  # noqa: E402
import fetch_clips as fc  # noqa: E402
import run_model as rm  # noqa: E402
import summarize as sm  # noqa: E402
import video_io as vio  # noqa: E402


class TestCameraGeometry(unittest.TestCase):
    def test_foe_round_trip_lands_on_horizon_pixel(self):
        """A vanishing point (foe_x, foe_y) converted via foe_to_pitch_yaw must
        project the model's straight-ahead ray (MED_CX, MED_CY) right back onto
        that exact source pixel."""
        w, h, hfov = 1280, 720, 60.0
        for fx, fy in ((640.0, 360.0), (420.0, 480.0), (880.0, 410.0), (380.0, 580.0)):
            pitch, yaw = cal.foe_to_pitch_yaw(fx, fy, w, h, hfov)
            m = rm.warp_matrix(w, h, hfov, pitch, rm.MED_FL, rm.MED_CX, rm.MED_CY, yaw_deg=yaw)
            mapped = rm.model_px_to_src(np.array([[rm.MED_CX, rm.MED_CY]]), m)[0]
            np.testing.assert_allclose(mapped, [fx, fy], atol=1e-6)

    def test_foe_sign_convention(self):
        """Sky-heavy mount (FOE below image center) -> negative pitch (aim down).
        FOE right of center -> positive yaw (aim right)."""
        pitch_down, yaw_zero = cal.foe_to_pitch_yaw(640, 500, 1280, 720, 60.0)
        self.assertLess(pitch_down, 0.0)
        self.assertAlmostEqual(yaw_zero, 0.0, places=6)

        pitch_up, yaw_right = cal.foe_to_pitch_yaw(900, 260, 1280, 720, 60.0)
        self.assertGreater(pitch_up, 0.0)
        self.assertGreater(yaw_right, 0.0)

    def test_calib_to_model_px_origin(self):
        """Straight-ahead point (y=0, z=0) maps to (MED_CX, MED_CY)."""
        px = rm.calib_to_model_px(np.array([[50.0, 0.0, 0.0]]))
        np.testing.assert_allclose(px[0], [rm.MED_CX, rm.MED_CY], atol=1e-6)

    def test_warp_matrices_wide_has_smaller_focal_length(self):
        m_narrow, m_wide = rm.warp_matrices(1280, 720, 60.0, -4.0, no_warp=False)
        self.assertEqual(m_narrow.shape, (3, 3))
        self.assertEqual(m_wide.shape, (3, 3))
        # Stepping 50px right in wide view should cover ~2x more source pixels than narrow
        pts = np.array([[rm.MED_CX, rm.MED_CY], [rm.MED_CX + 50.0, rm.MED_CY]])
        dn = np.linalg.norm(rm.model_px_to_src(pts, m_narrow)[1] - rm.model_px_to_src(pts, m_narrow)[0])
        dw = np.linalg.norm(rm.model_px_to_src(pts, m_wide)[1] - rm.model_px_to_src(pts, m_wide)[0])
        self.assertGreater(dw / dn, 1.8)


class TestFoeSanityGuard(unittest.TestCase):
    def test_accepts_reasonable_mount(self):
        status, _ = cal.check_foe_sanity(pitch_deg=-10.0, yaw_deg=5.0, inliers=500)
        self.assertEqual(status, "OK")

    def test_rejects_low_inliers(self):
        status, reason = cal.check_foe_sanity(pitch_deg=-4.0, yaw_deg=0.0, inliers=50)
        self.assertEqual(status, "REJECTED")
        self.assertIn("low_inliers", reason)

    def test_rejects_extreme_pitch(self):
        status, reason = cal.check_foe_sanity(pitch_deg=11.0, yaw_deg=0.0, inliers=900)
        self.assertEqual(status, "REJECTED")
        self.assertIn("pitch_out_of_range", reason)

    def test_rejects_extreme_yaw(self):
        status, reason = cal.check_foe_sanity(pitch_deg=-4.0, yaw_deg=-30.0, inliers=900)
        self.assertEqual(status, "REJECTED")
        self.assertIn("yaw_out_of_range", reason)


class TestPackingAndFraming(unittest.TestCase):
    def test_pack_frame_shape_dtype_and_yuv_plane_separation(self):
        # Solid red BGR image -> non-zero Y/V, constant across checkerboard channels
        img = np.zeros((360, 640, 3), dtype=np.uint8)
        img[:, :, 2] = 200  # B=0, G=0, R=200
        m = rm.warp_matrix(640, 360, 60.0, 0.0, rm.MED_FL, rm.MED_CX, rm.MED_CY)
        packed = rm.pack_frame(img, m)
        self.assertEqual(packed.shape, (6, rm.MODEL_H // 2, rm.MODEL_W // 2))
        self.assertEqual(packed.dtype, np.uint8)
        # All 4 Y sub-channels should be identical for a solid image
        for ch in range(1, 4):
            np.testing.assert_array_equal(packed[0], packed[ch])
        # Red image has higher V than U in I420
        self.assertGreater(float(packed[5].mean()), float(packed[4].mean()))

    def test_pack_frame_handles_odd_dimensions(self):
        img = np.zeros((361, 641, 3), dtype=np.uint8)
        m = rm.warp_matrix(641, 361, 60.0, 0.0, rm.MED_FL, rm.MED_CX, rm.MED_CY)
        packed = rm.pack_frame(img, m)
        self.assertEqual(packed.shape, (6, 128, 256))

    def test_prepare_frame_crops_portrait_to_16_9(self):
        portrait = np.zeros((4096, 3072, 3), dtype=np.uint8)
        cropped, box = rm.prepare_frame(portrait, rotate_deg=0, portrait_mode="crop", crop_y=0.72)
        self.assertIsNotNone(box)
        x0, y0, cw, ch = box
        self.assertEqual(x0, 0)
        self.assertEqual(cw, 3072)
        self.assertEqual(cropped.shape[:2], (ch, cw))
        self.assertAlmostEqual(cw / ch, 16.0 / 9.0, delta=0.02)
        self.assertGreaterEqual(y0, 0)
        self.assertLessEqual(y0 + ch, 4096)

    def test_prepare_frame_leaves_landscape_untouched(self):
        landscape = np.zeros((720, 1280, 3), dtype=np.uint8)
        out, box = rm.prepare_frame(landscape, portrait_mode="crop")
        self.assertIsNone(box)
        self.assertEqual(out.shape, (720, 1280, 3))

    def test_prepare_frame_rotates_90_cw(self):
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        img[0, 0] = (255, 0, 0)
        rot, _ = rm.prepare_frame(img, rotate_deg=90, portrait_mode="raw")
        self.assertEqual(rot.shape, (200, 100, 3))
        np.testing.assert_array_equal(rot[0, 99], [255, 0, 0])


class TestOutputParsing(unittest.TestCase):
    def test_parse_outputs_small_shapes_and_bounds(self):
        raw = np.zeros((1, 2580), dtype=np.float32)
        outs = rm.parse_outputs(raw, rm.DEFAULT_SLICES)
        self.assertEqual(outs["lane_lines"].shape, (4, rm.IDX_N, 2))
        self.assertEqual(outs["lane_lines_stds"].shape, (4, rm.IDX_N, 2))
        self.assertEqual(outs["lane_lines_prob"].shape, (8,))
        self.assertEqual(outs["road_edges"].shape, (2, rm.IDX_N, 2))
        self.assertEqual(outs["plan"].shape, (rm.IDX_N, 15))
        self.assertEqual(outs["lead"].shape, (3, 6, 4))
        self.assertEqual(outs["lead_prob"].shape, (3,))
        # sigmoid(0) == 0.5, exp(0) == 1.0, softmax uniform
        np.testing.assert_allclose(outs["lane_lines_prob"], 0.5, atol=1e-6)
        np.testing.assert_allclose(outs["lane_lines_stds"], 1.0, atol=1e-6)
        np.testing.assert_allclose(outs["desire_state"].sum(), 1.0, atol=1e-6)
        self.assertNotIn("action", outs)

    def test_parse_outputs_big_includes_action(self):
        slices = dict(rm.DEFAULT_SLICES)
        slices["action"] = slice(2062, 2066)
        raw = np.zeros((1, 18452), dtype=np.float32)
        raw[0, 2062:2066] = [1.0, -0.5, 0.25, -1.0]
        outs = rm.parse_outputs(raw, slices)
        self.assertIn("action", outs)
        np.testing.assert_allclose(outs["action"], [1.0, -0.5, 0.25, -1.0], atol=1e-6)

    def test_safe_exp_clips_extreme_logits(self):
        self.assertTrue(np.isfinite(rm.safe_exp(1000.0)))
        self.assertAlmostEqual(float(rm.sigmoid(1000.0)), 1.0, places=4)
        self.assertAlmostEqual(float(rm.sigmoid(-1000.0)), 0.0, places=4)


class TestEvalMetrics(unittest.TestCase):
    def test_max_false_streak(self):
        self.assertEqual(eb.max_false_streak([True, True, True]), 0)
        self.assertEqual(eb.max_false_streak([False, False, False]), 3)
        self.assertEqual(eb.max_false_streak([True, False, False, True, False, False, False, True]), 3)
        self.assertEqual(eb.max_false_streak([]), 0)


class TestTemporalPacingAndCalibrate(unittest.TestCase):
    def test_resample_30fps_to_20hz_preserves_duration(self):
        # 2.0s at 30 FPS -> 60 frames; resampling at 20 Hz yields 40 frames (0.00..1.95s)
        ts_30 = [i / 30.0 for i in range(60)]
        idx = vio.resample_timestamps_to_hz(ts_30, target_hz=20.0)
        self.assertEqual(len(idx), 40)
        for k, i in enumerate(idx):
            self.assertLessEqual(abs(ts_30[i] - k * 0.05), (1.0 / 60.0) + 1e-6)

    def test_resample_20fps_is_identity_and_10fps_repeats(self):
        ts_20 = [i * 0.05 for i in range(25)]
        self.assertEqual(vio.resample_timestamps_to_hz(ts_20, target_hz=20.0), list(range(25)))

        ts_10 = [i * 0.1 for i in range(10)]  # 0.0..0.9s
        idx_up = vio.resample_timestamps_to_hz(ts_10, target_hz=20.0)
        self.assertEqual(len(idx_up), 19)  # 0.00..0.90s at 50ms steps

    def test_fit_foe_ransac_rejects_inward_oncoming_flow(self):
        w, h = 640, 360
        true_foe = np.array([420.0, 220.0])
        rng = np.random.default_rng(7)
        angles = np.linspace(0.15, 2 * np.pi - 0.15, 45)
        radii = rng.uniform(50.0, 150.0, size=len(angles))
        p_bg = true_foe + np.column_stack([np.cos(angles) * radii, np.sin(angles) * radii])
        p_bg[:, 0] = np.clip(p_bg[:, 0], 20, w - 20)
        p_bg[:, 1] = np.clip(p_bg[:, 1], 20, h - 20)
        f_bg = 0.06 * (p_bg - true_foe)

        # Fake cluster converging INWARD at (180, 110): collinear lines, opposite sign
        fake_pt = np.array([180.0, 110.0])
        ang2 = np.linspace(0.2, 2 * np.pi - 0.2, 35)
        p_in = fake_pt + 70.0 * np.column_stack([np.cos(ang2), np.sin(ang2)])
        f_in = -0.10 * (p_in - fake_pt)

        fx, fy, inl = cal.fit_foe_ransac(np.vstack([p_bg, p_in]), np.vstack([f_bg, f_in]), w, h)
        self.assertAlmostEqual(fx, true_foe[0], delta=2.0)
        self.assertAlmostEqual(fy, true_foe[1], delta=2.0)
        self.assertGreaterEqual(inl, 40)

    def test_unified_default_hfov(self):
        self.assertEqual(cal.DEFAULT_HFOV_DEG, 60.0)
        self.assertEqual(rm.DEFAULT_HFOV_DEG, 60.0)

    def test_upscale_for_display_preserves_homography_projection(self):
        small = np.zeros((360, 640, 3), dtype=np.uint8)
        m = rm.warp_matrix(640, 360, 60.0, -4.0, rm.MED_FL, rm.MED_CX, rm.MED_CY)
        disp, m_disp, scale = vio.upscale_for_display(small, m, min_width=1280)
        self.assertEqual(disp.shape[:2], (720, 1280))
        self.assertAlmostEqual(scale, 2.0, places=6)
        p_raw = rm.model_px_to_src(np.array([[rm.MED_CX, rm.MED_CY]]), m)[0]
        p_up = rm.model_px_to_src(np.array([[rm.MED_CX, rm.MED_CY]]), m_disp)[0]
        np.testing.assert_allclose(p_up, p_raw * 2.0, atol=1e-5)


class TestManifestAndFetch(unittest.TestCase):
    def test_manifest_exclusions_and_windows(self):
        manifest = os.path.join(ROOT_DIR, "data", "manifest.csv")
        excluded = sm.load_excluded_windows(manifest)
        self.assertIn(("kapi_night", 1), excluded)
        self.assertIn(("arunachal_sela_road", 0), excluded)
        self.assertIn(("arunachal_sela_road", 1), excluded)

        rows = {r["id"]: r for r in eb.load_manifest_videos(manifest)}
        starts_ghy = eb.compute_window_starts(rows["road_guwahati"], 333.2, 2, 250, target_hz=20.0)
        self.assertEqual(starts_ghy[0], 165.0)
        self.assertAlmostEqual(starts_ghy[1], 320.7, places=1)

        starts_kapi = eb.compute_window_starts(rows["kapi_night"], 60.0, 2, 250, target_hz=20.0)
        self.assertEqual(starts_kapi, [0.0, 35.5])
        starts_25 = eb.compute_window_starts(rows["us_la_freeway"], 25.0, 2, 250, target_hz=20.0)
        self.assertEqual(starts_25, [0.0, 12.5])

    def test_parse_youtube_source_ref(self):
        self.assertEqual(fc.parse_youtube_source_ref("youtube:N4ibi3yPtXQ@02:00-02:25"), ("N4ibi3yPtXQ", 120, 145))
        self.assertIsNone(fc.parse_youtube_source_ref("local:road_guwahati.mp4"))


class TestOnlineCalAndVruAudit(unittest.TestCase):
    def test_online_calibrator_freezes_on_stop_and_converges_on_expansion(self):
        import cv2
        w, h = 640, 360
        oc = cal.OnlineCalibrator(w, h, hfov_deg=60.0, init_pitch=-4.0, init_yaw=0.0)
        rng = np.random.default_rng(123)
        base = np.zeros((h, w), dtype=np.uint8)
        for _ in range(90):
            x, y = int(rng.integers(40, w - 40)), int(rng.integers(60, h - 50))
            cv2.circle(base, (x, y), 4, 230, -1)

        # Identical stationary frames must trigger FROZEN_STOP with zero angle drift
        for _ in range(5):
            p, y, st = oc.update(base)
        self.assertEqual(st, "FROZEN_STOP")
        self.assertEqual((p, y), (-4.0, 0.0))

        # Radial expansion centered below center (320, 260) -> negative pitch < -4.0
        foe = np.array([320.0, 260.0])
        m_exp = np.array([[1.05, 0.0, -0.05 * foe[0]], [0.0, 1.05, -0.05 * foe[1]]], dtype=np.float32)
        f_curr = base
        for _ in range(8):
            nxt = cv2.warpAffine(f_curr, m_exp, (w, h), flags=cv2.INTER_LINEAR)
            p_now, _, _ = oc.update(f_curr)
            _, _, _ = oc.update(nxt)  # stride=2 step
            f_curr = base if np.count_nonzero(nxt) < 50 else nxt
        self.assertLess(oc.pitch_deg, -4.0)

    def test_decode_rtdetr_outputs_filters_non_road_classes(self):
        logits = np.full((1, 300, 80), -10.0, dtype=np.float32)
        boxes = np.zeros((1, 300, 4), dtype=np.float32)
        logits[0, 0, 0] = 3.0   # person (~0.95)
        boxes[0, 0] = [0.5, 0.5, 0.1, 0.2]
        logits[0, 1, 8] = 5.0   # boat (non-road class -> filtered out)
        boxes[0, 1] = [0.5, 0.5, 0.3, 0.3]
        logits[0, 2, 3] = -2.0  # low-confidence motorbike -> filtered out
        boxes[0, 2] = [0.5, 0.5, 0.1, 0.2]
        dets = av.decode_rtdetr_outputs(logits, boxes, 640, 360, conf_thresh=0.45)
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0]["label"], "person")
        self.assertTrue(dets[0]["is_vru"])

    def test_classify_frame_risk_and_privacy_blur(self):
        outs = {
            "lane_lines_prob": np.array([0.0, 0.1, 0.0, 0.9, 0.0, 0.9, 0.0, 0.1]),
            "lead_prob": np.array([0.95, 0.05, 0.02]),
            "lead": np.array([[[25.0, 0.0, 10.0, 0.0]] * 6, [[80.0, 0.0, 0.0, 0.0]] * 6, [[90.0, 0.0, 0.0, 0.0]] * 6]),
            "road_edges_stds": np.ones((2, 33, 2)) * 1.0,
        }
        m = rm.warp_matrix(640, 360, 60.0, -4.0, rm.MED_FL, rm.MED_CX, rm.MED_CY)
        # Motorbike on left (box ~[70..160]) does NOT overlap centered truck lead box even when lead_prob=0.95
        dets = [{"cls_id": 3, "label": "motorbike", "score": 0.72, "box": (70, 180, 160, 270), "is_vru": True, "area_frac": 0.035},
                {"cls_id": 0, "label": "person", "score": 0.85, "box": (50, 100, 90, 200), "is_vru": True, "area_frac": 0.017}]
        risk = av.classify_frame_risk(outs, dets, 640, 360, m_model2src=m)
        self.assertIn("vru_blind_spot", risk["reasons"])
        self.assertEqual(len(risk["blind_vrus"]), 2)

        # When openpilot's lead box overlaps the VRU box itself, blind_vrus suppresses it cleanly
        lb = av.openpilot_lead_boxes_src(outs, m, 640, 360)[0]
        dets_covered = [{"cls_id": 3, "label": "motorbike", "score": 0.72, "box": lb, "is_vru": True, "area_frac": 0.02}]
        risk2 = av.classify_frame_risk(outs, dets_covered, 640, 360, m_model2src=m)
        self.assertNotIn("vru_blind_spot", risk2["reasons"])

        img = np.full((360, 640, 3), 128, dtype=np.uint8)
        img[105:130, 55:85] = 250  # head pattern
        blurred = av.apply_privacy_blur(img, dets)
        self.assertEqual(int(blurred[10, 10, 0]), 128)  # background untouched
        self.assertNotEqual(int(blurred[106, 56, 0]), 250)  # face ROI blurred


if __name__ == "__main__":
    unittest.main()
