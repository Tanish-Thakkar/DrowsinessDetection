# DrowseGuard — Firebase Data Schema
# Realtime Database structure (JSON path notation)

## Root Structure

```
drowseguard-prod/
├── drivers/
│   └── {driver_id}/
│       ├── profile/
│       └── sessions/
│           └── {session_id}/
│               ├── meta/
│               ├── snapshots/
│               └── alerts/
└── analytics/
    └── {driver_id}/
        └── daily/
            └── {YYYY-MM-DD}/
```

---

## drivers/{driver_id}/profile

| Field         | Type    | Description                          |
|---------------|---------|--------------------------------------|
| name          | string  | Full name of driver                  |
| age           | number  | Age (years)                          |
| vehicle       | string  | Vehicle ID / plate                   |
| shift         | string  | "morning" \| "evening" \| "night"    |
| registered_at | string  | ISO-8601 timestamp                   |
| device_id     | string  | Assigned Raspberry Pi node ID        |
| avatar_url    | string  | Firebase Storage URL (optional)      |

---

## drivers/{driver_id}/sessions/{session_id}/meta

| Field        | Type    | Description                          |
|--------------|---------|--------------------------------------|
| driver_id    | string  | Foreign key → driver profile         |
| device_id    | string  | Pi node that captured this session   |
| start_time   | string  | ISO-8601                             |
| end_time     | string  | ISO-8601 (written on session end)    |
| status       | string  | "active" \| "completed" \| "aborted" |
| total_alerts | number  | Count of alerts in session           |
| total_frames | number  | Total camera frames processed        |
| max_score    | number  | Peak drowsiness score [0.0–1.0]      |

---

## drivers/{driver_id}/sessions/{session_id}/snapshots/{push_id}

Uploaded every ~5 seconds (configurable).

| Field                          | Type    | Description                   |
|--------------------------------|---------|-------------------------------|
| timestamp                      | string  | ISO-8601                      |
| alert_level                    | string  | "normal" \| "warning" \| "danger" |
| fps                            | number  | Actual FPS at capture         |
| features.ear                   | number  | Eye Aspect Ratio [0.0–0.5]    |
| features.mar                   | number  | Mouth Aspect Ratio [0.0–1.0]  |
| features.pitch                 | number  | Head pitch (degrees)          |
| features.yaw                   | number  | Head yaw (degrees)            |
| features.blink_rate            | number  | Blinks per minute             |
| features.perclos               | number  | % closed in last 60s [0–1]   |
| features.eye_closure_ms        | number  | Duration of closure (ms)      |
| features.mar_delta             | number  | Frame-to-frame MAR change     |
| model_output.drowsiness_score  | number  | [0.0–1.0]                    |
| model_output.eye_closure_prob  | number  | [0.0–1.0]                    |
| model_output.yawn_prob         | number  | [0.0–1.0]                    |

---

## drivers/{driver_id}/sessions/{session_id}/alerts/{push_id}

Uploaded immediately when alert fires.

| Field           | Type    | Description                          |
|-----------------|---------|--------------------------------------|
| level           | string  | "warning" \| "danger"               |
| score           | number  | Drowsiness score at alert time       |
| timestamp       | string  | ISO-8601                             |
| eye_closure_prob| number  | [0.0–1.0]                            |
| yawn_prob       | number  | [0.0–1.0]                            |
| features        | object  | Full feature dict at alert moment    |

---

## analytics/{driver_id}/daily/{YYYY-MM-DD}

Written by Firebase Cloud Function (aggregation).

| Field           | Type    | Description                          |
|-----------------|---------|--------------------------------------|
| avg_score       | number  | Daily average drowsiness score       |
| max_score       | number  | Daily peak drowsiness score          |
| total_alerts    | number  | Count of alerts                      |
| danger_count    | number  | Count of DANGER-level alerts         |
| warning_count   | number  | Count of WARNING-level alerts        |
| total_sessions  | number  | Number of driving sessions           |
| total_duration_s| number  | Total driving time in seconds        |

---

## Example JSON Snapshot

```json
{
  "drivers": {
    "driver_001": {
      "profile": {
        "name": "Rajesh Kumar",
        "age": 34,
        "vehicle": "TN-01-AB-1234",
        "shift": "night",
        "registered_at": "2025-01-15T08:30:00Z",
        "device_id": "pi5_node_01"
      },
      "sessions": {
        "sess_20250419_203000_a1b2c3": {
          "meta": {
            "driver_id": "driver_001",
            "device_id": "pi5_node_01",
            "start_time": "2025-04-19T20:30:00Z",
            "status": "active",
            "total_alerts": 3,
            "total_frames": 1800
          },
          "snapshots": {
            "-Nxyz123": {
              "timestamp": "2025-04-19T20:35:00Z",
              "features": {
                "ear": 0.2612,
                "mar": 0.1034,
                "pitch": 8.2,
                "yaw": -3.1,
                "blink_rate": 22,
                "perclos": 0.18,
                "eye_closure_ms": 320.5,
                "mar_delta": 0.002
              },
              "model_output": {
                "drowsiness_score": 0.612,
                "eye_closure_prob": 0.541,
                "yawn_prob": 0.087
              },
              "alert_level": "warning",
              "fps": 28.4
            }
          },
          "alerts": {
            "-Nabc456": {
              "level": "warning",
              "score": 0.612,
              "timestamp": "2025-04-19T20:35:00Z",
              "eye_closure_prob": 0.541,
              "yawn_prob": 0.087
            }
          }
        }
      }
    }
  }
}
```
