"""
config.py — DrowseGuard Edge Configuration
All tunable parameters in one place.
"""

# ─────────────────────────────────────────────────────────────────────────────
# Camera
# ─────────────────────────────────────────────────────────────────────────────
CAMERA_INDEX        = 0          # 0 = first USB/Pi cam
FRAME_WIDTH         = 640
FRAME_HEIGHT        = 480
TARGET_FPS          = 30

# ─────────────────────────────────────────────────────────────────────────────
# MediaPipe
# ─────────────────────────────────────────────────────────────────────────────
MP_MAX_FACES        = 1
MP_MIN_DETECTION_CONFIDENCE = 0.6
MP_MIN_TRACKING_CONFIDENCE  = 0.5
MP_REFINE_LANDMARKS = True

# ─────────────────────────────────────────────────────────────────────────────
# Feature thresholds
# ─────────────────────────────────────────────────────────────────────────────
EAR_THRESHOLD       = 0.21       # Below → eye considered closed
MAR_THRESHOLD       = 0.50       # Above → yawn detected
BLINK_CONSEC_FRAMES = 2          # Min frames for a blink
PERCLOS_WINDOW_SEC  = 60         # Window for PERCLOS calculation (seconds)

# ─────────────────────────────────────────────────────────────────────────────
# Temporal Buffer
# ─────────────────────────────────────────────────────────────────────────────
SEQUENCE_LENGTH     = 30         # Number of frames per inference window
FEATURE_DIM         = 8          # [EAR, MAR, pitch, yaw, blink_rate,
                                 #  perclos, eye_closure_ms, mar_delta]

# ─────────────────────────────────────────────────────────────────────────────
# Model
# ─────────────────────────────────────────────────────────────────────────────
TFLITE_MODEL_PATH   = "model/drowseguard_tcn.tflite"
INFERENCE_INTERVAL  = 1.0        # Seconds between predictions (≈1 Hz)
NUM_THREADS         = 4          # TFLite interpreter threads (Pi 5 = 4 cores)
USE_QUANTIZED       = True       # INT8 quantized model for speed

# ─────────────────────────────────────────────────────────────────────────────
# Alert thresholds
# ─────────────────────────────────────────────────────────────────────────────
ALERT_DANGER_THRESHOLD  = 0.75
ALERT_WARNING_THRESHOLD = 0.50

# ─────────────────────────────────────────────────────────────────────────────
# GPIO (Raspberry Pi 5 - BCM numbering)
# ─────────────────────────────────────────────────────────────────────────────
BUZZER_GPIO_PIN     = 18
LED_GPIO_PIN        = 23
BUZZER_DANGER_HZ    = 1000       # Hz for danger tone
BUZZER_WARNING_HZ   = 500        # Hz for warning tone
BUZZER_DURATION_MS  = 500        # Beep duration

# ─────────────────────────────────────────────────────────────────────────────
# Firebase
# ─────────────────────────────────────────────────────────────────────────────
FIREBASE_DB_URL         = "https://drowseguard-prod-default-rtdb.firebaseio.com"
FIREBASE_CREDENTIALS    = "credentials/firebase_service_account.json"
FIREBASE_UPLOAD_INTERVAL = 5     # Upload every N seconds
FIREBASE_MAX_QUEUE_SIZE  = 200   # Local queue before dropping oldest

# ─────────────────────────────────────────────────────────────────────────────
# Driver (loaded from Firebase or env)
# ─────────────────────────────────────────────────────────────────────────────
DRIVER_ID           = "driver_001"   # Override per-device
DEVICE_ID           = "pi5_node_01"

# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────
LOG_LEVEL           = "INFO"
LOG_DIR             = "logs"
LOG_MAX_BYTES       = 5 * 1024 * 1024   # 5 MB per file
LOG_BACKUP_COUNT    = 3
