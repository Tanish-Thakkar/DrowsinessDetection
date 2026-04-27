# DrowseGuard — Driver Fatigue Monitoring System

An end-to-end, production-grade driver drowsiness detection system built on Raspberry Pi 5 + Firebase + Web Dashboard.

## 📁 Project Structure

```
drowseguard/
├── edge/                          # Raspberry Pi 5 — Edge Processing
│   ├── main.py                    # Entry point
│   ├── config.py                  # All configuration constants
│   ├── acquisition/
│   │   └── camera.py              # Video capture (Pi Camera / USB)
│   ├── vision/
│   │   ├── face_detector.py       # MediaPipe face detection
│   │   └── landmark_detector.py   # 468-point landmark extraction
│   ├── features/
│   │   ├── eye_features.py        # EAR, PERCLOS, blink detection
│   │   ├── mouth_features.py      # MAR, yawn detection
│   │   └── head_pose.py          # Pitch, yaw estimation
│   ├── buffer/
│   │   └── temporal_buffer.py     # Sliding window sequence builder
│   ├── model/
│   │   ├── inference.py           # TFLite inference engine
│   │   └── model_utils.py         # Model loading, quantization helpers
│   ├── alert/
│   │   ├── buzzer.py              # GPIO buzzer control
│   │   └── alert_manager.py       # Alert logic + LED control
│   ├── cloud/
│   │   └── firebase_uploader.py   # Firebase Realtime Database uploader
│   └── utils/
│       ├── logger.py              # Structured logging
│       └── fps_counter.py         # Frame rate monitoring
│
├── model_training/               # Training Pipeline (runs on PC/Cloud)
│   ├── data_prep.py              # Dataset preprocessing
│   ├── tcn_model.py              # TCN + Attention architecture
│   ├── bilstm_model.py           # BiLSTM + Attention architecture
│   ├── train.py                  # Training script
│   ├── evaluate.py               # Evaluation + confusion matrix
│   └── export_tflite.py          # Convert to TFLite + quantize
│
├── dashboard/                    # Web Dashboard (Firebase-connected)
│   ├── index.html
│   ├── css/
│   │   ├── base.css
│   │   ├── layout.css
│   │   └── components.css
│   └── js/
│       ├── app.js
│       ├── charts.js
│       ├── drivers.js
│       ├── alerts.js
│       └── simulator.js
│
├── firebase/
│   ├── firestore.rules           # Firestore security rules
│   ├── database.rules.json       # Realtime DB rules
│   └── schema.md                 # Firebase data schema documentation
│
├── requirements.txt              # Pi Python dependencies
├── requirements_training.txt     # Training dependencies
└── setup.sh                     # Pi setup script
```

## 🚀 Quick Start

### Raspberry Pi Setup
```bash
chmod +x setup.sh && ./setup.sh
cd edge && python main.py
```

### Dashboard (Local)
```bash
cd dashboard && python -m http.server 8080
# Open http://localhost:8080
```

## 🧠 AI Model
- **Architecture**: TCN (Temporal Convolutional Network) + Multi-head Attention
- **Fallback**: BiLSTM + Attention
- **Runtime**: TensorFlow Lite 2.14 (optimized for ARM)
- **Sequence**: 30 frames × 8 features
- **Outputs**: Drowsiness score, Eye closure prob, Yawn prob

## ⚙️ Alert Thresholds
| Score | Level   | Action           |
|-------|---------|------------------|
| > 0.75 | DANGER  | Buzzer + Firebase |
| > 0.50 | WARNING | LED + Firebase   |
| ≤ 0.50 | NORMAL  | No action        |
