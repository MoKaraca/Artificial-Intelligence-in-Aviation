"""
End-to-end CPU unit & integration tests for the TEKNOFEST Aviation AI modular stack.

Run:
    set PYTHONPATH=src
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ultralytics import YOLO
import ultralytics.nn.tasks as tasks

from aviation_ai.evaluation import (
    evaluate_mission1,
    evaluate_mission2,
    evaluate_mission3,
)
from aviation_ai.mission1 import (
    CausalTrackletFilter,
    EgoCompensatedMotionEstimator,
    LandingSuitabilityJudge,
    Mission1Detector,
    PadObstacleClassifier,
    apply_spec_image_augmentation,
    compute_ego_pixel_shift_from_pose,
    generate_slices_1080p,
    generate_tiles_2x2,
    generate_tiles_3x2,
    select_inference_mode,
    suppress_cross_class_riders,
    synthesize_cast_shadow_clean_pad,
    synthesize_obstructed_pad,
    weighted_boxes_fusion_and_dedup,
)
from aviation_ai.mission2 import (
    ConstantVelocityEKF3D,
    HybridMaskedVO,
    OnlineHealthCalibrator,
)
from aviation_ai.mission3 import DualPathwayDINOv2MinimaMatcher
from aviation_ai.models import BiFPN_Add, CoordAttn, register_ultralytics_modules
from aviation_ai.server import (
    CompetitionServerClient,
    CorruptFrameDetector,
    IdempotentFrameLedger,
    LatencyGovernor,
    MockCompetitionSession,
    format_frame_prediction,
)


class TestCustomModelsAndSafeLoad(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        register_ultralytics_modules()

    def test_build_forward_and_safeload_roundtrip(self) -> None:
        configs = [
            ROOT / "configs" / "models" / "yolo11m-p2.yaml",
            ROOT / "configs" / "models" / "yolo11l-p2.yaml",
            ROOT / "configs" / "models" / "yolo11x-p2.yaml",
            ROOT / "configs" / "models" / "yolo11m-p2-bifpn-ca.yaml",
            ROOT / "configs" / "models" / "yolo11l-p2-bifpn-ca.yaml",
        ]
        dummy = torch.zeros(1, 3, 128, 128)
        for cfg in configs:
            with self.subTest(cfg=cfg.name):
                model = YOLO(str(cfg))
                model.model.eval()
                with torch.no_grad():
                    out = model.model(dummy)
                self.assertIsNotNone(out)

                if cfg.name == "yolo11l-p2.yaml":
                    n_params = sum(p.numel() for p in model.model.parameters())
                    self.assertGreater(n_params, 24_000_000)
                    self.assertLess(n_params, 30_000_000)
                    self.assertEqual(model.model.model[-1].nl, 4)

                if "bifpn-ca" in cfg.name:
                    bifpn_layers = [m for m in model.model.model if isinstance(m, BiFPN_Add)]
                    ca_layers = [m for m in model.model.model if isinstance(m, CoordAttn)]
                    self.assertEqual(len(bifpn_layers), 6)
                    self.assertEqual(len(ca_layers), 2)
                    # Verify 3-way skip edges on P3 and P4 bottom-up fusion
                    three_way = [m for m in bifpn_layers if len(m.projs) == 3]
                    self.assertEqual(len(three_way), 2)

        # Save and reload .pt checkpoint under Ultralytics 8.4+ restricted _SafeLoad
        m_model = YOLO(str(configs[1]))
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "test_bifpn_ca.pt"
            m_model.save(str(ckpt_path))
            # Verify explicit safe_only=True weights_only unpickling succeeds
            ckpt_dict, _ = tasks.torch_safe_load(str(ckpt_path), safe_only=True)
            self.assertIn("model", ckpt_dict)
            reloaded = YOLO(str(ckpt_path))
            reloaded.model.eval()
            with torch.no_grad():
                out2 = reloaded.model(dummy)
            self.assertIsNotNone(out2)


class TestSpecSection9Scorer(unittest.TestCase):
    def test_mission1_spec_examples(self) -> None:
        # Example 1: exact TP (Human, IoU >= 0.5, landing=-1)
        gt1 = {"f1": [{"cls": 1, "box": [100, 100, 140, 160], "landing_status": "-1", "motion_status": "-1"}]}
        pred1 = {"f1": [{"cls": 1, "score": 0.9, "box": [104, 104, 140, 160], "landing_status": "-1", "motion_status": "-1"}]}
        r1 = evaluate_mission1(pred1, gt1, classes=(1,))
        self.assertAlmostEqual(r1["per_class"]["Human"]["ap"], 1.0, places=5)

        # Example 3: IoU = 0.42 (<0.5) reduces AP to 0
        pred3 = {"f1": [{"cls": 1, "score": 0.9, "box": [123, 100, 163, 160], "landing_status": "-1", "motion_status": "-1"}]}
        r3 = evaluate_mission1(pred3, gt1, classes=(1,))
        self.assertLess(r3["per_class"]["Human"]["ap"], 0.1)
        self.assertEqual(r3["per_class"]["Human"]["fp"], 1)

        # Example 4: 3 duplicate boxes overlapping 1 Vehicle GT -> 1 TP + 2 FPs, lowers AP
        gt4 = {
            "f1": [
                {"cls": 0, "box": [10, 10, 110, 110], "motion_status": "0", "landing_status": "-1"},
                {"cls": 0, "box": [300, 300, 400, 400], "motion_status": "0", "landing_status": "-1"},
            ]
        }
        pred4 = {
            "f1": [
                {"cls": 0, "score": 0.95, "box": [12, 12, 108, 108], "motion_status": "0", "landing_status": "-1"},
                {"cls": 0, "score": 0.85, "box": [18, 18, 112, 112], "motion_status": "0", "landing_status": "-1"},
                {"cls": 0, "score": 0.75, "box": [22, 22, 114, 114], "motion_status": "0", "landing_status": "-1"},
                {"cls": 0, "score": 0.70, "box": [302, 302, 398, 398], "motion_status": "0", "landing_status": "-1"},
            ]
        }
        r4 = evaluate_mission1(pred4, gt4, classes=(0,))
        self.assertEqual(r4["per_class"]["Vehicle"]["tp"], 2)
        self.assertEqual(r4["per_class"]["Vehicle"]["duplicate_fps"], 2)
        self.assertLess(r4["per_class"]["Vehicle"]["ap"], 1.0)

        # Example 5: FCP IoU >= 0.9 but wrong landing_status (1 vs 0) -> FP and AP=0
        gt5 = {"f1": [{"cls": 2, "box": [200, 200, 300, 300], "landing_status": "0", "motion_status": "-1"}]}
        pred5 = {"f1": [{"cls": 2, "score": 0.95, "box": [201, 201, 299, 299], "landing_status": "1", "motion_status": "-1"}]}
        r5 = evaluate_mission1(pred5, gt5, classes=(2,))
        self.assertEqual(r5["per_class"]["FCP"]["tp"], 0)
        self.assertEqual(r5["per_class"]["FCP"]["attribute_mismatch_fps"], 1)
        self.assertEqual(r5["per_class"]["FCP"]["ap"], 0.0)

        # Vehicle wrong motion_status -> FP and lowers AP
        gt_single_veh = {"f1": [{"cls": 0, "box": [10, 10, 110, 110], "motion_status": "0", "landing_status": "-1"}]}
        pred_motion_bad = {"f1": [{"cls": 0, "score": 0.95, "box": [10, 10, 110, 110], "motion_status": "1", "landing_status": "-1"}]}
        r_m = evaluate_mission1(pred_motion_bad, gt_single_veh, classes=(0,))
        self.assertEqual(r_m["per_class"]["Vehicle"]["attribute_mismatch_fps"], 1)
        self.assertEqual(r_m["per_class"]["Vehicle"]["ap"], 0.0)

        # Example 6: Missed Vehicle GT -> recall=0, AP=0
        r6 = evaluate_mission1({"f1": []}, gt_single_veh, classes=(0,))
        self.assertEqual(r6["per_class"]["Vehicle"]["fn"], 1)
        self.assertEqual(r6["per_class"]["Vehicle"]["ap"], 0.0)

    def test_mission2_formula2(self) -> None:
        gt = np.array([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0]])
        pred = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        res = evaluate_mission2(pred, gt)
        self.assertAlmostEqual(res["mean_euclidean_error"], 2.5, places=6)

    def test_mission3_absent_reference_penalty(self) -> None:
        gt = {"f1": [{"object_id": 1, "box": [10, 10, 60, 60]}]}
        pred = {
            "f1": [
                {"object_id": 1, "score": 0.9, "box": [10, 10, 60, 60]},
                {"object_id": 2, "score": 0.8, "box": [100, 100, 140, 140]},  # Absent ref FP!
            ]
        }
        res = evaluate_mission3(pred, gt, object_ids=[1, 2])
        self.assertAlmostEqual(res["per_object_id"]["1"]["ap"], 1.0, places=5)
        self.assertAlmostEqual(res["per_object_id"]["2"]["ap"], 0.0, places=5)
        self.assertAlmostEqual(res["mAP50"], 0.5, places=5)


class TestMission1AttributesAndPostprocess(unittest.TestCase):
    def test_routing_and_wbf_dedup_preserves_train_wagons(self) -> None:
        self.assertEqual(select_inference_mode(1920, 1080), "SINGLE_RECT_1920")
        self.assertEqual(select_inference_mode(3840, 2160), "TILED_2X2_PLUS_FULL")
        self.assertEqual(len(generate_tiles_2x2(3840, 2160)), 4)

        # Nested duplicate vehicle box should suppress inner box, while adjacent train wagons stay separate
        dets = [
            {"cls": 0, "score": 0.92, "box": [100, 100, 220, 180]},
            {"cls": 0, "score": 0.75, "box": [105, 105, 165, 175]},  # nested cab duplicate
            {"cls": 0, "score": 0.90, "box": [222, 100, 342, 180]},  # adjacent train wagon
        ]
        fused = weighted_boxes_fusion_and_dedup(dets)
        self.assertEqual(len(fused), 2)

    @staticmethod
    def _make_clean_pad_frame(w: int = 640, h: int = 480, cx: int = 320, cy: int = 240, r: int = 60) -> np.ndarray:
        img = np.full((h, w, 3), (45, 110, 45), dtype=np.uint8)  # grass green backdrop
        cv2.circle(img, (cx, cy), r, (220, 160, 50), -1)  # blue UAP circle
        cv2.putText(img, "UAP", (cx - 32, cy + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (250, 250, 250), 2)
        return img

    def test_landing_suitability_three_gates(self) -> None:
        judge = LandingSuitabilityJudge()

        # 1. Clean centered pad -> "1"
        clean_img = self._make_clean_pad_frame()
        res_clean = judge.evaluate(
            clean_img,
            [
                {"cls": 2, "box": [260, 180, 380, 300]},
                {"cls": 0, "box": [20, 20, 80, 60]},
            ],
        )
        self.assertEqual(res_clean[0]["landing_status"], "1")
        self.assertEqual(res_clean[1]["landing_status"], "-1")

        # 2. Gate 1 (Spec Fig. 9): Border clipped -> "0"
        border_img = self._make_clean_pad_frame(cx=50, cy=240, r=60)
        res_border = judge.evaluate(border_img, [{"cls": 2, "box": [0, 180, 110, 300]}])
        self.assertEqual(res_border[0]["landing_status"], "0")
        self.assertEqual(res_border[0]["landing_reason"], "border_clipped")

        # 3. Gate 2 (Spec Fig. 11): Human within 1.20x parallax proximity buffer -> "0"
        # Pad radius = 60 -> safety radius = 72; place human at x = 320 + 65 = 385 (outside box 380, inside 392)
        res_prox = judge.evaluate(
            clean_img,
            [
                {"cls": 2, "box": [260, 180, 380, 300]},
                {"cls": 1, "box": [384, 230, 400, 255]},
            ],
        )
        self.assertEqual(res_prox[0]["landing_status"], "0")
        self.assertEqual(res_prox[0]["landing_reason"], "object_proximity_or_overlap")

        # 4. Gate 3 (Spec Fig. 10): Unlabeled dark/red coat lying inside pad -> "0"
        coat_img = clean_img.copy()
        cv2.rectangle(coat_img, (300, 220), (335, 255), (20, 20, 180), -1)  # foreign coat patch
        res_coat = judge.evaluate(coat_img, [{"cls": 2, "box": [260, 180, 380, 300]}])
        self.assertEqual(res_coat[0]["landing_status"], "0")
        self.assertEqual(res_coat[0]["landing_reason"], "interior_foreign_object")

    def test_ego_motion_compensation_disambiguates_stationary_vs_moving(self) -> None:
        est = EgoCompensatedMotionEstimator(window_size=4)
        # Simulate camera panning by +10 px/frame in X -> background shifts +10 px in image coords
        homography = np.array([[1.0, 0.0, 10.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

        stat_box = np.array([100.0, 100.0, 140.0, 140.0])
        move_box = np.array([200.0, 200.0, 240.0, 240.0])

        last_out = []
        for t in range(4):
            # Stationary car shifts with background (+10 px/frame); moving car also drives +12 px in Y
            cur_stat = (stat_box + np.array([10.0 * t, 0.0, 10.0 * t, 0.0])).tolist()
            cur_move = (move_box + np.array([10.0 * t, 12.0 * t, 10.0 * t, 12.0 * t])).tolist()
            last_out = est.update(
                frame_bgr=None,
                detections=[
                    {"cls": 0, "box": cur_stat, "score": 0.9},
                    {"cls": 0, "box": cur_move, "score": 0.9},
                    {"cls": 1, "box": [300.0, 300.0, 320.0, 330.0], "score": 0.9},
                ],
                homography_prev_to_curr=homography if t > 0 else None,
            )

        self.assertEqual(last_out[0]["motion_status"], "0")  # stationary despite camera pan
        self.assertEqual(last_out[1]["motion_status"], "1")  # truly moving
        self.assertEqual(last_out[2]["motion_status"], "-1")  # Human N/A


class TestMission2CalibrationAndEKF(unittest.TestCase):
    def test_online_sim3_calibration_and_ekf_coasting(self) -> None:
        cal = OnlineHealthCalibrator(dt=1.0 / 7.5, refit_interval=10)

        # True 3D spiral/curved trajectory (non-collinear so Sim(3) R and s are uniquely observable)
        t_vals = np.linspace(0.0, 6.0, 60)
        gt_traj = np.stack([20.0 * np.sin(t_vals), 20.0 * (1.0 - np.cos(t_vals)), 3.0 * t_vals], axis=1)

        # Arbitrary uncalibrated monocular VO frame (scale = 0.25, 90-deg yaw rotation + offset)
        rot_true = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        raw_traj = (gt_traj @ rot_true) * 4.0 + np.array([5.0, -3.0, 1.0])

        preds = []
        for i in range(len(t_vals)):
            if i < 40:
                p = cal.step(raw_traj[i], health_status=1, server_gt_xyz=gt_traj[i], visual_ok=True)
                np.testing.assert_allclose(p, gt_traj[i], atol=1e-9)
            elif 40 <= i < 43:
                # 3 frames over sea / black frames: visual_ok=False -> EKF smoothly coasts
                p = cal.step(None, health_status=0, server_gt_xyz=None, visual_ok=False)
            else:
                p = cal.step(raw_traj[i], health_status=0, server_gt_xyz=None, visual_ok=True)
            preds.append(p)

        metrics = evaluate_mission2(np.stack(preds, axis=0), gt_traj)
        self.assertLess(metrics["mean_euclidean_error"], 1.5)


class TestServerResilienceAndMockSession(unittest.TestCase):
    def test_corrupt_detector_governor_ledger_and_mock_session(self) -> None:
        # 1. Latency Governor modes
        gov = LatencyGovernor(total_frames=2250, session_budget_s=3600.0, safety_margin_s=300.0)
        gov.reset(start_time=1000.0)
        self.assertEqual(gov.get_policy(0, now=1000.0)["mode"], "FULL")
        self.assertEqual(gov.get_policy(1250, now=1000.0 + 2400.0)["mode"], "FAST")
        self.assertEqual(gov.get_policy(1250, now=1000.0 + 2800.0)["mode"], "EMERGENCY")

        # 2. Corrupt frame detector (use natural smooth gradient scene, not white pixel noise)
        det = CorruptFrameDetector()
        grad_y, grad_x = np.mgrid[0:240, 0:320]
        base_img = np.stack(
            [
                ((grad_x * 255) // 320).astype(np.uint8),
                ((grad_y * 255) // 240).astype(np.uint8),
                np.full((240, 320), 110, dtype=np.uint8),
            ],
            axis=-1,
        )
        cv2.rectangle(base_img, (60, 60), (140, 140), (40, 190, 90), -1)
        self.assertEqual(det.inspect(base_img).status, "OK")
        self.assertEqual(det.inspect(base_img.copy()).status, "FROZEN_DUPLICATE")
        self.assertEqual(det.inspect(np.zeros((240, 320, 3), dtype=np.uint8)).status, "BLACK_OR_LOST")

        noisy = base_img.copy()
        noisy[::4, ::4] = 255  # 6.25% single-pixel dead-pixel spikes across the frame
        self.assertEqual(det.inspect(noisy).status, "DEAD_PIXELS")

        # 3. Idempotent ledger
        ledger = IdempotentFrameLedger(":memory:")
        self.assertTrue(ledger.mark_in_flight("frame/1", '{"id":1}'))
        self.assertFalse(ledger.mark_in_flight("frame/1", '{"id":1}'))
        ledger.mark_sent("frame/1")
        self.assertEqual(ledger.count_sent(), 1)
        ledger.close()

        # 4. End-to-end MockCompetitionSession with M1 + M2 + M3 + corrupt frame
        ref_patch = np.zeros((40, 40, 3), dtype=np.uint8)
        cv2.rectangle(ref_patch, (4, 4), (36, 36), (255, 255, 255), 3)
        cv2.circle(ref_patch, (20, 20), 8, (0, 220, 255), -1)

        grad_bg_y, grad_bg_x = np.mgrid[0:320, 0:480]
        smooth_bg = np.stack(
            [
                (40 + (grad_bg_x * 90) // 480).astype(np.uint8),
                (60 + (grad_bg_y * 90) // 320).astype(np.uint8),
                np.full((320, 480), 85, dtype=np.uint8),
            ],
            axis=-1,
        )
        frames = []
        for i in range(5):
            bg = smooth_bg.copy()
            # Place reference target at fixed/slightly shifted spot across frames 0..4
            bg[100:140, 180 + i * 2:220 + i * 2] = ref_patch
            if i == 3:
                # Inject lost black frame on index 3 to verify fallback continuity
                frame_img = np.zeros((320, 480, 3), dtype=np.uint8)
            else:
                frame_img = bg

            gt_xyz = [float(i) * 1.5, float(i) * 0.5, 0.0]
            frames.append(
                {
                    "url": f"http://localhost/frames/{i}/",
                    "image": frame_img,
                    "health_status": 1 if i < 3 else 0,
                    "translation_x": gt_xyz[0] if i < 3 else "NaN",
                    "translation_y": gt_xyz[1] if i < 3 else "NaN",
                    "translation_z": gt_xyz[2] if i < 3 else "NaN",
                    "gt_xyz": gt_xyz,
                    "gt_objects": [{"cls": 1, "box": [20, 20, 50, 60], "landing_status": "-1", "motion_status": "-1"}],
                    "gt_undefined_objects": [{"object_id": 99, "box": [180 + i * 2, 100, 220 + i * 2, 140]}],
                }
            )

        # 4a. Default blackout_max_coast_frames=0 returns [] on BLACK_OR_LOST frame 3
        session_default = MockCompetitionSession(frames=frames, references={99: ref_patch})
        m3_default = DualPathwayDINOv2MinimaMatcher(score_threshold=0.70, search_stride=1, min_consecutive_hits=2)

        def dummy_detector(_img, _policy):
            return [{"cls": 1, "score": 0.95, "box": [20.0, 20.0, 50.0, 60.0]}]

        client_default = CompetitionServerClient(
            user_url="http://localhost/users/1/",
            detector_fn=dummy_detector,
            vo_backend=HybridMaskedVO(),
            m3_matcher=m3_default,
            blackout_max_coast_frames=0,
        )
        summary_default = client_default.run_mock_session(session_default)
        self.assertEqual(summary_default["submitted_frames"], 5)
        self.assertEqual(summary_default["duplicate_violations"], 0)
        self.assertEqual(summary_default["mission1"]["per_class"]["Human"]["fn"], 1)
        self.assertLess(summary_default["mission1"]["mAP50"], 1.0)

        # 4b. Configurable blackout_max_coast_frames=2 coasts 1-frame dropout cleanly
        session = MockCompetitionSession(frames=frames, references={99: ref_patch})
        m3 = DualPathwayDINOv2MinimaMatcher(score_threshold=0.70, search_stride=1, min_consecutive_hits=2)
        client = CompetitionServerClient(
            user_url="http://localhost/users/1/",
            detector_fn=dummy_detector,
            vo_backend=HybridMaskedVO(),
            m3_matcher=m3,
            blackout_max_coast_frames=2,
        )
        summary = client.run_mock_session(session)
        self.assertEqual(summary["submitted_frames"], 5)
        self.assertEqual(summary["duplicate_violations"], 0)
        self.assertAlmostEqual(summary["mission1"]["mAP50"], 1.0, places=4)
        self.assertGreater(summary["mission3"]["mAP50"], 0.6)

        # Verify schema formatter produces exact Spec Fig. 17 keys
        sample_payload = format_frame_prediction(
            1, "http://localhost/users/1/", "http://localhost/frames/0/",
            [{"cls": 0, "box": [1, 2, 3, 4], "motion_status": "1"}],
            [1.0, 2.0, 3.0],
            [{"object_id": 99, "box": [10, 20, 30, 40]}],
        )
        self.assertEqual(sample_payload["detected_objects"][0]["landing_status"], "-1")
        self.assertEqual(sample_payload["detected_objects"][0]["motion_status"], "1")
        self.assertIn("translation_z", sample_payload["detected_translations"][0])


class TestMission1DetectorAndPadClassifier(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        register_ultralytics_modules()

    def test_mission1_detector_single_tiled_and_client_integration(self) -> None:
        cfg = ROOT / "configs" / "models" / "yolo11m-p2-bifpn-ca.yaml"
        model = YOLO(str(cfg))
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "m1_test.pt"
            model.save(str(ckpt_path))

            det = Mission1Detector(
                weights=ckpt_path,
                device="cpu",
                single_imgsz=128,
                tile_imgsz=128,
                conf_floor=0.25,
                enable_tta=True,
            )
            self.assertFalse(det.half)

            # 1. SINGLE_RECT_1920 path + TTA
            img_1080 = np.full((480, 640, 3), 120, dtype=np.uint8)
            out_single = det(img_1080, policy={"allow_tta": True, "mode": "FULL"})
            self.assertIsInstance(out_single, list)

            # 2. TILED_2X2_PLUS_FULL path (4K width > 2560)
            img_4k = np.full((2160, 3840, 3), 90, dtype=np.uint8)
            out_4k = det(img_4k, policy={"allow_tta": False, "mode": "FULL"})
            self.assertIsInstance(out_4k, list)

            # 3. Direct integration into CompetitionServerClient
            session = MockCompetitionSession(
                frames=[
                    {
                        "url": "http://localhost/frames/0/",
                        "image": img_1080,
                        "health_status": 1,
                        "translation_x": 0.0,
                        "translation_y": 0.0,
                        "translation_z": 0.0,
                        "gt_xyz": [0.0, 0.0, 0.0],
                        "gt_objects": [],
                        "gt_undefined_objects": [],
                    }
                ]
            )
            client = CompetitionServerClient(
                user_url="http://localhost/users/1/",
                detector_fn=det,
                vo_backend=HybridMaskedVO(),
            )
            summary = client.run_mock_session(session)
            self.assertEqual(summary["submitted_frames"], 1)
            self.assertEqual(summary["duplicate_violations"], 0)

    def test_pad_obstacle_classifier_and_judge_integration(self) -> None:
        clean_pad = TestMission1AttributesAndPostprocess._make_clean_pad_frame()
        crop = clean_pad[180:300, 260:380]

        rng = np.random.default_rng(7)
        obstructed = synthesize_obstructed_pad(crop, rng=rng)
        self.assertEqual(obstructed.shape, crop.shape)
        self.assertGreater(float(np.mean(np.abs(obstructed.astype(np.int16) - crop.astype(np.int16)))), 0.5)

        clf = PadObstacleClassifier(pretrained=False, device="cpu")
        prob = clf.predict_obstacle_prob(crop)
        self.assertGreaterEqual(prob, 0.0)
        self.assertLessEqual(prob, 1.0)
        self.assertAlmostEqual(clf(crop), prob, places=6)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "pad_clf.pt"
            clf.save(ckpt_path)
            loaded = PadObstacleClassifier.load(ckpt_path, device="cpu")
            self.assertAlmostEqual(loaded.predict_obstacle_prob(crop), prob, places=5)

        # Verify LandingSuitabilityJudge invokes crop_classifier cleanly
        judge_clean = LandingSuitabilityJudge(crop_classifier=lambda _c: 0.10)
        res_ok = judge_clean.evaluate(clean_pad, [{"cls": 2, "box": [260, 180, 380, 300]}])
        self.assertEqual(res_ok[0]["landing_status"], "1")

        judge_obs = LandingSuitabilityJudge(crop_classifier=lambda _c: 0.92)
        res_bad = judge_obs.evaluate(clean_pad, [{"cls": 2, "box": [260, 180, 380, 300]}])
        self.assertEqual(res_bad[0]["landing_status"], "0")
        self.assertEqual(res_bad[0]["landing_reason"], "interior_foreign_object")


class TestMission1FirstPlaceUpgrades(unittest.TestCase):
    def test_1080p_slicing_rider_suppression_global_sort_and_tracklet_filter(self) -> None:
        self.assertEqual(select_inference_mode(1920, 1080, slice_1080p=True), "SLICE_1080P_2X1088_PLUS_FULL")
        self.assertEqual(select_inference_mode(3840, 2160, slice_1080p=True), "TILED_4K_3X2_PLUS_FULL")
        slices = generate_slices_1080p(1920, 1080, slice_size=1080, min_overlap=240)
        self.assertEqual(slices, [(0, 0, 1080, 1080), (840, 0, 1920, 1080)])
        tiles_3x2 = generate_tiles_3x2(3840, 2160)
        self.assertEqual(len(tiles_3x2), 6)

        # Cross-class rider merge: cyclist Human inside small motorcycle Vehicle -> merged Vehicle only;
        # Pedestrian beside a large bus remains separate Human.
        dets = [
            {"cls": 0, "score": 0.88, "box": [100, 100, 145, 130]},  # motorcycle
            {"cls": 1, "score": 0.72, "box": [108, 95, 132, 125]},   # rider
            {"cls": 0, "score": 0.95, "box": [500, 400, 820, 560]},  # large bus (> 0.035 of 1080p)
            {"cls": 1, "score": 0.82, "box": [520, 450, 545, 510]},  # pedestrian next to bus
        ]
        merged = suppress_cross_class_riders(dets, frame_shape=(1080, 1920))
        self.assertEqual(len(merged), 3)
        moto = [d for d in merged if d["cls"] == 0 and d["box"][0] < 200][0]
        self.assertEqual(moto["box"][1], 95.0)  # expanded union top

        # Global descending score sort in WBF
        fused = weighted_boxes_fusion_and_dedup(
            [
                {"cls": 0, "score": 0.45, "box": [10, 10, 80, 60]},
                {"cls": 1, "score": 0.91, "box": [400, 400, 430, 460]},
                {"cls": 2, "score": 0.77, "box": [700, 200, 820, 320]},
            ],
            frame_shape=(1080, 1920),
        )
        self.assertEqual([d["cls"] for d in fused], [1, 2, 0])

        # CausalTrackletFilter: T_low/T_high hysteresis + 1-frame coast + scene-cut reset
        tf = CausalTrackletFilter(
            high_thresholds={1: 0.35},
            low_thresholds={1: 0.15},
            confirm_hits=2,
            window_size=3,
            max_coast_frames=1,
        )
        # Frame 0: low-conf human (0.20) suppressed on frame 0, confirmed on frame 1
        out0 = tf.update([{"cls": 1, "score": 0.20, "box": [100, 100, 130, 150]}], frame_shape=(1080, 1920))
        self.assertEqual(len(out0), 0)
        out1 = tf.update([{"cls": 1, "score": 0.22, "box": [102, 100, 132, 150]}], frame_shape=(1080, 1920))
        self.assertEqual(len(out1), 1)
        out2 = tf.update([{"cls": 1, "score": 0.40, "box": [104, 100, 134, 150]}], frame_shape=(1080, 1920))
        self.assertEqual(len(out2), 1)
        # Frame 3: blur dropout -> coasts 1 frame
        out3 = tf.update([], frame_shape=(1080, 1920))
        self.assertEqual(len(out3), 1)
        self.assertTrue(out3[0].get("coasted"))
        # Frame 4: still missing -> expires
        out4 = tf.update([], frame_shape=(1080, 1920))
        self.assertEqual(len(out4), 0)
        # Scene cut resets state
        tf.update([{"cls": 1, "score": 0.20, "box": [200, 200, 230, 250]}], frame_shape=(1080, 1920))
        out_cut = tf.update(
            [{"cls": 1, "score": 0.20, "box": [200, 200, 230, 250]}],
            frame_shape=(1080, 1920),
            scene_cut=True,
        )
        self.assertEqual(len(out_cut), 0)

    def test_scale_normalized_first_frame_lk_flow_and_sea_pose_fallback(self) -> None:
        # 1. Altitude invariance: 160px parked car jittering 4px -> "0"; 20px car moving 2.5px -> "1"
        est = EgoCompensatedMotionEstimator(window_size=4)
        for t in range(3):
            jitter = 4.0 if t == 1 else 0.0
            res = est.update(
                frame_bgr=None,
                detections=[
                    {"cls": 0, "box": [50.0 + jitter, 50.0, 210.0 + jitter, 150.0]},
                    {"cls": 0, "box": [300.0 + 2.5 * t, 300.0, 320.0 + 2.5 * t, 316.0]},
                ],
                homography_prev_to_curr=np.eye(3, dtype=np.float64),
            )
        self.assertEqual(res[0]["motion_status"], "0")
        self.assertEqual(res[1]["motion_status"], "1")

        # 2. First-frame (t=1) newly-entering vehicle detection via interior LK optical flow
        rng = np.random.default_rng(11)
        bg = rng.integers(40, 180, size=(240, 320), dtype=np.uint8)
        bg = cv2.GaussianBlur(bg, (3, 3), 0.7)
        car_patch = rng.integers(20, 240, size=(40, 50), dtype=np.uint8)
        f0 = bg.copy()
        f1 = bg.copy()
        f1[90:130, 150:200] = car_patch
        # Shift textured patch by +8 px in X in f1 relative to f0 at same region
        f0[90:130, 142:192] = car_patch
        est_entry = EgoCompensatedMotionEstimator()
        est_entry.update(cv2.cvtColor(f0, cv2.COLOR_GRAY2BGR), [])
        out_entry = est_entry.update(
            cv2.cvtColor(f1, cv2.COLOR_GRAY2BGR),
            [{"cls": 0, "box": [150.0, 90.0, 200.0, 130.0]}],
            homography_prev_to_curr=np.eye(3, dtype=np.float64),
        )
        self.assertEqual(out_entry[0]["motion_status"], "1")

        # 3. Pose-based ego shift over sea (homography=None)
        shift_xy = compute_ego_pixel_shift_from_pose(
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], altitude_m=50.0, frame_shape=(1080, 1920)
        )
        self.assertIsNotNone(shift_xy)
        assert shift_xy is not None
        est_sea = EgoCompensatedMotionEstimator()
        est_sea.update(None, [{"cls": 0, "box": [400.0, 400.0, 440.0, 430.0]}])
        out_sea = est_sea.update(
            None,
            [{"cls": 0, "box": [400.0 + shift_xy[0], 400.0 + shift_xy[1], 440.0 + shift_xy[0], 430.0 + shift_xy[1]]}],
            homography_prev_to_curr=None,
            camera_ego_shift_xy=shift_xy,
        )
        self.assertEqual(out_sea[0]["motion_status"], "0")

    def test_thermal_pad_shadow_synthesis_temporal_smoothing_and_unscored_eval(self) -> None:
        # 1. Monochrome/Thermal clean pad vs obstructed pad
        clean_rgb = TestMission1AttributesAndPostprocess._make_clean_pad_frame()
        clean_gray_3ch = cv2.cvtColor(cv2.cvtColor(clean_rgb, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        judge = LandingSuitabilityJudge()
        res_clean_ir = judge.evaluate(clean_gray_3ch, [{"cls": 2, "box": [260, 180, 380, 300]}])
        self.assertEqual(res_clean_ir[0]["landing_status"], "1")

        obs_ir = clean_gray_3ch.copy()
        cv2.circle(obs_ir, (345, 250), 12, (255, 255, 255), -1)  # hot foreign object on thermal pad
        res_obs_ir = judge.evaluate(obs_ir, [{"cls": 2, "box": [260, 180, 380, 300]}])
        self.assertEqual(res_obs_ir[0]["landing_status"], "0")

        # 2. Cast-shadow clean pad synthesis + Spec augmentation geometry preservation
        crop = clean_rgb[180:300, 260:380]
        shadowed = synthesize_cast_shadow_clean_pad(crop, rng=np.random.default_rng(5))
        self.assertEqual(shadowed.shape, crop.shape)
        self.assertLess(float(np.mean(shadowed)), float(np.mean(crop)))
        aug = apply_spec_image_augmentation(clean_rgb, rng=np.random.default_rng(3), p_thermal=1.0, p_fault=1.0, p_weather=1.0)
        self.assertEqual(aug.shape, clean_rgb.shape)

        # 3. Tracked-pad temporal probability smoothing filters 1-frame classifier flicker
        probs_seq = iter([0.10, 0.85, 0.12])
        judge_smooth = LandingSuitabilityJudge(
            crop_classifier=lambda _c: next(probs_seq),
            enable_temporal_smoothing=True,
            smooth_window=3,
        )
        r0 = judge_smooth.evaluate(clean_rgb, [{"cls": 2, "box": [260, 180, 380, 300]}])
        r1 = judge_smooth.evaluate(clean_rgb, [{"cls": 2, "box": [260, 180, 380, 300]}])
        r2 = judge_smooth.evaluate(clean_rgb, [{"cls": 2, "box": [260, 180, 380, 300]}])
        self.assertEqual(r0[0]["landing_status"], "1")
        self.assertEqual(r1[0]["landing_status"], "1")  # single 0.85 spike smoothed out: median([0.10, 0.85])=0.475
        self.assertEqual(r2[0]["landing_status"], "1")  # median([0.10, 0.85, 0.12]) = 0.12 -> "1"

        # 4. Unscored Server-Wire evaluation ignores confidence ranking
        gt = {"f1": [{"cls": 1, "box": [10, 10, 50, 50], "landing_status": "-1", "motion_status": "-1"}]}
        preds = {
            "f1": [
                {"cls": 1, "score": 0.20, "box": [200, 200, 240, 240], "landing_status": "-1", "motion_status": "-1"},  # FP first
                {"cls": 1, "score": 0.95, "box": [10, 10, 50, 50], "landing_status": "-1", "motion_status": "-1"},      # TP second
            ]
        }
        scored = evaluate_mission1(preds, gt, classes=(1,), use_confidence=True)
        unscored = evaluate_mission1(preds, gt, classes=(1,), use_confidence=False)
        self.assertAlmostEqual(scored["mAP50"], 1.0, places=5)
        self.assertAlmostEqual(unscored["mAP50"], 0.5, places=5)

    def test_prepare_1080p_and_slice_pipeline_smoke(self) -> None:
        import yaml
        scripts_dir = ROOT / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        from prepare_mission1_1080p_sliced import prepare_dataset

        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            src = troot / "src_ds"
            for sp in ("train", "val", "test"):
                (src / "images" / sp).mkdir(parents=True, exist_ok=True)
                (src / "labels" / sp).mkdir(parents=True, exist_ok=True)
                img = np.full((2160, 3840, 3), 128, dtype=np.uint8)
                cv2.imwrite(str(src / "images" / sp / "sample.jpg"), img)
                # Put 1 human in left slice (x=0.2, y=0.5) and 1 vehicle in right slice (x=0.8, y=0.5)
                (src / "labels" / sp / "sample.txt").write_text(
                    "1 0.200000 0.500000 0.020000 0.040000\n0 0.800000 0.500000 0.040000 0.060000\n",
                    encoding="utf-8",
                )
            src_yaml = troot / "src.yaml"
            src_yaml.write_text(
                yaml.safe_dump({"path": str(src), "train": "images/train", "val": "images/val", "test": "images/test", "nc": 4}),
                encoding="utf-8",
            )
            out_dir = troot / "prepared"
            res = prepare_dataset(src_yaml, out_dir, workers=1)
            self.assertTrue(Path(res["full_yaml"]).is_file())
            self.assertTrue(Path(res["sliced_yaml"]).is_file())
            full_img = cv2.imread(str(out_dir / "full" / "images" / "train" / "sample.jpg"))
            self.assertEqual(full_img.shape[:2], (1080, 1920))
            sl0_lbl = (out_dir / "sliced" / "labels" / "train" / "sample__s0.txt").read_text(encoding="utf-8")
            sl1_lbl = (out_dir / "sliced" / "labels" / "train" / "sample__s1.txt").read_text(encoding="utf-8")
            self.assertTrue(sl0_lbl.startswith("1 "))
            self.assertTrue(sl1_lbl.startswith("0 "))

    def test_train_mission1_callbacks_accumulate_bn_and_best_map50(self) -> None:
        from types import SimpleNamespace

        scripts_dir = ROOT / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        import train_mission1 as tm

        class _DummyModelObj:
            def __init__(self) -> None:
                self.callbacks: dict[str, list] = {}

            def add_callback(self, event: str, fn) -> None:
                self.callbacks.setdefault(event, []).append(fn)

            def fire(self, event: str, trainer) -> None:
                for fn in self.callbacks.get(event, []):
                    fn(trainer)

        net = torch.nn.Sequential(
            torch.nn.Conv2d(3, 4, kernel_size=3, padding=1),
            torch.nn.BatchNorm2d(4),
        )
        net.train()

        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            wdir = troot / "weights"
            wdir.mkdir(parents=True, exist_ok=True)
            last_pt = wdir / "last.pt"

            trainer = SimpleNamespace(
                model=net,
                args=SimpleNamespace(nbs=64, freeze=0),
                batch_size=2,
                accumulate=1,
                epoch=0,
                epochs=25,
                save_dir=troot,
                wdir=wdir,
                last=last_pt,
                metrics={},
                preprocess_batch=lambda batch: batch,
                _model_train=lambda: net.train(),
            )

            dummy = _DummyModelObj()
            tm.attach_training_callbacks(
                dummy,
                batch_size=2,
                bn_safe=True,
                spec_augs=False,
                close_mosaic=6,
                sync_ckpt_dir=None,
                sync_tag="test",
                freeze_all_bn=True,
                lock_accumulate=True,
            )
            dummy.fire("on_train_start", trainer)

            # 1. Warmup accumulation lock restores accumulate=32 despite Ultralytics setting 1
            trainer.accumulate = 1
            trainer.preprocess_batch({"img": torch.zeros(2, 3, 16, 16)})
            self.assertEqual(trainer.accumulate, 32)

            # 2. freeze_all_bn re-locks BatchNorm2d in .eval() after _model_train resets .train()
            trainer._model_train()
            self.assertFalse(net[1].training)

            # 3. best_map50.pt tracks metrics/mAP50(B) and ignores drops even if mAP50-95 rises
            last_pt.write_bytes(b"epoch0-map50-0.86")
            trainer.metrics = {"metrics/mAP50(B)": 0.86, "metrics/mAP50-95(B)": 0.60}
            dummy.fire("on_fit_epoch_end", trainer)
            best_map50_pt = wdir / "best_map50.pt"
            self.assertTrue(best_map50_pt.is_file())
            self.assertEqual(best_map50_pt.read_bytes(), b"epoch0-map50-0.86")

            last_pt.write_bytes(b"epoch1-map50-0.84")
            trainer.metrics = {"metrics/mAP50(B)": 0.84, "metrics/mAP50-95(B)": 0.68}
            dummy.fire("on_fit_epoch_end", trainer)
            self.assertEqual(best_map50_pt.read_bytes(), b"epoch0-map50-0.86")

    def test_cap_batch_gt_instances_and_eval_bypass(self) -> None:
        import sys
        from types import SimpleNamespace

        scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import train_mission1 as tm

        # Image 0 has 120 vehicles (<= 200, untouched); Image 1 has 260 vehicles + 10 rare classes
        img0_cls = torch.zeros((120, 1), dtype=torch.float32)
        img1_common = torch.zeros((260, 1), dtype=torch.float32)
        img1_rare = torch.tensor([[1.0], [2.0], [3.0], [1.0], [2.0], [3.0], [1.0], [2.0], [3.0], [1.0]], dtype=torch.float32)
        cls_tensor = torch.cat([img0_cls, img1_common, img1_rare], dim=0)
        bboxes = torch.rand((cls_tensor.shape[0], 4), dtype=torch.float32)
        batch_idx = torch.cat([
            torch.zeros((120,), dtype=torch.float32),
            torch.ones((270,), dtype=torch.float32),
        ])

        raw_batch = {"img": torch.zeros(2, 3, 16, 16), "cls": cls_tensor, "bboxes": bboxes, "batch_idx": batch_idx}
        capped = tm._cap_batch_gt_instances(raw_batch, max_gt_per_image=200)
        self.assertEqual(capped["cls"].shape, (320, 1))
        self.assertEqual(int((capped["batch_idx"] == 0).sum().item()), 120)
        self.assertEqual(int((capped["batch_idx"] == 1).sum().item()), 200)
        kept_img1_cls = capped["cls"][capped["batch_idx"] == 1].view(-1)
        self.assertEqual(int((kept_img1_cls != 0).sum().item()), 10)

        class _DummyModelObj:
            def __init__(self) -> None:
                self.callbacks: dict[str, list] = {}

            def add_callback(self, event: str, fn) -> None:
                self.callbacks.setdefault(event, []).append(fn)

            def fire(self, event: str, trainer) -> None:
                for fn in self.callbacks.get(event, []):
                    fn(trainer)

        net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, kernel_size=3, padding=1))
        trainer = SimpleNamespace(
            model=net,
            args=SimpleNamespace(nbs=64, freeze=0),
            batch_size=2,
            accumulate=32,
            epoch=0,
            epochs=40,
            save_dir=Path("."),
            wdir=Path("./weights"),
            last=Path("./weights/last.pt"),
            metrics={},
            preprocess_batch=lambda batch: batch,
            _model_train=lambda: net.train(),
        )
        dummy = _DummyModelObj()
        tm.attach_training_callbacks(
            dummy,
            batch_size=2,
            bn_safe=False,
            spec_augs=False,
            close_mosaic=8,
            sync_ckpt_dir=None,
            sync_tag="test",
            max_gt_per_image=200,
        )
        dummy.fire("on_train_start", trainer)

        net.train()
        out_train = trainer.preprocess_batch(raw_batch)
        self.assertEqual(int((out_train["batch_idx"] == 1).sum().item()), 200)

        net.eval()
        out_val = trainer.preprocess_batch(raw_batch)
        self.assertEqual(int((out_val["batch_idx"] == 1).sum().item()), 270)


if __name__ == "__main__":
    unittest.main()
