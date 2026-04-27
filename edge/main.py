"""
main.py — DrowseGuard Edge Processing Entry Point
Raspberry Pi 5 — Real-time Driver Drowsiness Detection

End-to-End Pipeline:
    Camera → MediaPipe → Feature Extraction → Temporal Buffer
    → TCN/TFLite Inference → Alert System → Firebase Upload
"""

import sys
import time
import uuid
import signal
import logging
import datetime
from pathlib import Path

# Ensure edge package is importable when run as script
sys.path.insert(0, str(Path(__file__).parent))

import config as cfg
from acquisition.camera import CameraCapture
from vision.face_detector import FaceDetector
from vision.landmark_detector import LandmarkDetector
from features.eye_features import EyeFeatureExtractor
from features.mouth_features import MouthFeatureExtractor
from features.head_pose import HeadPoseEstimator
from buffer.temporal_buffer import TemporalBuffer
from model.inference import TFLiteInferenceEngine
from alert.alert_manager import AlertManager, AlertLevel
from cloud.firebase_uploader import FirebaseUploader
from utils.logger import setup_logger
from utils.fps_counter import FPSCounter


# ─── Logging ──────────────────────────────────────────────────────────────────
setup_logger(level=cfg.LOG_LEVEL, log_dir=cfg.LOG_DIR)
logger = logging.getLogger("drowseguard.main")


# ─── Session ID ───────────────────────────────────────────────────────────────
SESSION_ID = f"sess_{datetime.datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"


def main() -> None:
    logger.info("=" * 60)
    logger.info(f"DrowseGuard Edge — Session {SESSION_ID}")
    logger.info(f"Driver: {cfg.DRIVER_ID} | Device: {cfg.DEVICE_ID}")
    logger.info("=" * 60)

    # ── Subsystem Initialisation ───────────────────────────────────────────
    cam          = CameraCapture(cfg.CAMERA_INDEX, cfg.FRAME_WIDTH, cfg.FRAME_HEIGHT, cfg.TARGET_FPS)
    face_det     = FaceDetector(min_detection_confidence=cfg.MP_MIN_DETECTION_CONFIDENCE)
    landmark_det = LandmarkDetector(
        max_num_faces=cfg.MP_MAX_FACES,
        refine_landmarks=cfg.MP_REFINE_LANDMARKS,
        min_detection_confidence=cfg.MP_MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=cfg.MP_MIN_TRACKING_CONFIDENCE,
    )
    eye_ext   = EyeFeatureExtractor(
        ear_threshold=cfg.EAR_THRESHOLD,
        blink_consec_frames=cfg.BLINK_CONSEC_FRAMES,
        perclos_window_sec=cfg.PERCLOS_WINDOW_SEC,
        fps=cfg.TARGET_FPS,
    )
    mouth_ext = MouthFeatureExtractor(mar_threshold=cfg.MAR_THRESHOLD)
    pose_est  = HeadPoseEstimator()
    buffer    = TemporalBuffer(sequence_length=cfg.SEQUENCE_LENGTH, feature_dim=cfg.FEATURE_DIM)
    model     = TFLiteInferenceEngine(
        model_path=cfg.TFLITE_MODEL_PATH,
        num_threads=cfg.NUM_THREADS,
        use_quantized=cfg.USE_QUANTIZED,
    )
    alerts    = AlertManager(
        danger_threshold=cfg.ALERT_DANGER_THRESHOLD,
        warning_threshold=cfg.ALERT_WARNING_THRESHOLD,
        buzzer_pin=cfg.BUZZER_GPIO_PIN,
        led_pin=cfg.LED_GPIO_PIN,
    )
    uploader  = FirebaseUploader(
        db_url=cfg.FIREBASE_DB_URL,
        cred_path=cfg.FIREBASE_CREDENTIALS,
        driver_id=cfg.DRIVER_ID,
        device_id=cfg.DEVICE_ID,
        upload_interval_sec=cfg.FIREBASE_UPLOAD_INTERVAL,
        max_queue_size=cfg.FIREBASE_MAX_QUEUE_SIZE,
    )
    fps_counter = FPSCounter(window=30)

    # ── Alert → Firebase callback ──────────────────────────────────────────
    def on_alert(event):
        uploader.push_alert(SESSION_ID, {
            "level":           event.level.value,
            "score":           round(event.score, 4),
            "timestamp":       event.timestamp,
            "eye_closure_prob": round(event.eye_closure_prob, 4),
            "yawn_prob":       round(event.yawn_prob, 4),
            "features":        event.features,
        })
        logger.warning(f"Alert uploaded: {event.level.value} @ {event.score:.3f}")

    alerts.add_callback(on_alert)

    # ── Graceful shutdown ──────────────────────────────────────────────────
    _running = True
    def _shutdown(sig, frame):
        nonlocal _running
        logger.info("Shutdown signal received.")
        _running = False

    signal.signal(signal.SIGINT,  _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    # ── Session meta ───────────────────────────────────────────────────────
    uploader.start()
    uploader.update_session_meta(SESSION_ID, {
        "driver_id":  cfg.DRIVER_ID,
        "device_id":  cfg.DEVICE_ID,
        "start_time": datetime.datetime.utcnow().isoformat() + "Z",
        "status":     "active",
    })

    last_inference_t = 0.0
    last_upload_t    = 0.0
    last_model_out   = None

    # ── Main Loop ─────────────────────────────────────────────────────────
    logger.info("Starting main loop — press Ctrl+C to stop.")
    with cam:
        cam.open()
        for frame_bgr, ts in cam.frames():
            if not _running:
                break

            fps_counter.tick()

            # 1. Face detection (fast pass)
            face = face_det.detect(frame_bgr)
            if face is None:
                logger.debug("No face detected — skipping frame.")
                continue

            # 2. Landmark extraction (468 points)
            lm_result = landmark_det.detect(frame_bgr)
            if lm_result is None:
                continue

            # 3. Feature extraction
            eye_f   = eye_ext.compute(lm_result.left_eye, lm_result.right_eye)
            mouth_f = mouth_ext.compute(lm_result.mouth)
            pose_f  = pose_est.compute(lm_result)

            # 4. Temporal buffer update
            buffer.push(eye_f, mouth_f, pose_f)

            # 5. Inference (at ~1 Hz)
            now = time.monotonic()
            if buffer.is_ready and (now - last_inference_t) >= cfg.INFERENCE_INTERVAL:
                last_inference_t = now
                seq = buffer.get_model_input()
                model_out = model.predict(seq)
                last_model_out = model_out

                if model_out:
                    features_dict = {
                        "ear":            round(eye_f.ear, 4),
                        "mar":            round(mouth_f.mar, 4),
                        "pitch":          round(pose_f.pitch, 2),
                        "yaw":            round(pose_f.yaw, 2),
                        "blink_rate":     round(eye_f.blink_rate, 1),
                        "perclos":        round(eye_f.perclos, 4),
                        "eye_closure_ms": round(eye_f.eye_closure_ms, 1),
                        "mar_delta":      round(mouth_f.mar_delta, 4),
                    }

                    # 6. Alert evaluation + GPIO
                    alert_level = alerts.evaluate(
                        score=model_out.drowsiness_score,
                        model_output=model_out,
                        features=features_dict,
                        session_id=SESSION_ID,
                        driver_id=cfg.DRIVER_ID,
                    )

                    logger.info(
                        f"FPS={fps_counter.fps:.1f} | "
                        f"EAR={eye_f.ear:.3f} MAR={mouth_f.mar:.3f} "
                        f"P={pose_f.pitch:.1f}° Y={pose_f.yaw:.1f}° | "
                        f"Score={model_out.drowsiness_score:.3f} [{alert_level.value.upper()}] | "
                        f"Inf={model_out.inference_ms:.1f}ms"
                    )

                    # 7. Firebase snapshot upload (every FIREBASE_UPLOAD_INTERVAL)
                    if (now - last_upload_t) >= cfg.FIREBASE_UPLOAD_INTERVAL:
                        last_upload_t = now
                        snapshot = {
                            "timestamp":   datetime.datetime.utcnow().isoformat() + "Z",
                            "features":    features_dict,
                            "model_output": {
                                "drowsiness_score": round(model_out.drowsiness_score, 4),
                                "eye_closure_prob": round(model_out.eye_closure_prob, 4),
                                "yawn_prob":        round(model_out.yawn_prob, 4),
                            },
                            "alert_level": alert_level.value,
                            "fps":         round(fps_counter.fps, 1),
                        }
                        uploader.push_snapshot(SESSION_ID, snapshot)

    # ── Cleanup ───────────────────────────────────────────────────────────
    logger.info("Cleaning up resources…")
    uploader.update_session_meta(SESSION_ID, {
        "status":   "completed",
        "end_time": datetime.datetime.utcnow().isoformat() + "Z",
        "total_alerts": alerts.alert_count,
        "total_frames": cam.frame_count,
    })
    uploader.stop()
    alerts.cleanup()
    face_det.close()
    landmark_det.close()
    logger.info("DrowseGuard shutdown complete.")


if __name__ == "__main__":
    main()
