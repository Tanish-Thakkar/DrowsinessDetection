"""
alert_manager.py — Alert System Layer
Manages alert state machine, GPIO buzzer/LED control, and cooldown logic.
Decoupled from Firebase (alerts are also forwarded to the cloud uploader).
"""

import time
import threading
import logging
from dataclasses import dataclass, field
from typing import Callable, Optional, List
from enum import Enum

logger = logging.getLogger(__name__)

# Graceful GPIO import for non-Pi environments
try:
    import RPi.GPIO as GPIO
    _HAS_GPIO = True
except ImportError:
    _HAS_GPIO = False
    logger.warning("RPi.GPIO not available — running in simulation mode.")


class AlertLevel(str, Enum):
    NORMAL  = "normal"
    WARNING = "warning"
    DANGER  = "danger"


@dataclass
class AlertEvent:
    level: AlertLevel
    score: float
    timestamp: str        # ISO-8601
    session_id: str
    driver_id: str
    eye_closure_prob: float
    yawn_prob: float
    features: dict = field(default_factory=dict)


AlertCallback = Callable[[AlertEvent], None]


class AlertManager:
    """
    State machine for driver alert levels.

    Transitions:
        NORMAL  → WARNING  when score > WARNING_THRESHOLD
        WARNING → DANGER   when score > DANGER_THRESHOLD
        DANGER  → WARNING  when score drops to warning zone
        WARNING → NORMAL   when score drops to normal zone

    Cooldown prevents alert storms: alerts are emitted once per cooldown window.
    """

    def __init__(
        self,
        danger_threshold: float  = 0.75,
        warning_threshold: float = 0.50,
        buzzer_pin: int  = 18,
        led_pin: int     = 23,
        buzzer_danger_hz: int  = 1000,
        buzzer_warning_hz: int = 500,
        buzzer_duration_ms: int = 500,
        danger_cooldown_sec: float  = 5.0,
        warning_cooldown_sec: float = 10.0,
    ):
        self.danger_threshold   = danger_threshold
        self.warning_threshold  = warning_threshold
        self.buzzer_pin         = buzzer_pin
        self.led_pin            = led_pin
        self.buzzer_danger_hz   = buzzer_danger_hz
        self.buzzer_warning_hz  = buzzer_warning_hz
        self.buzzer_duration_ms = buzzer_duration_ms

        self._current_level = AlertLevel.NORMAL
        self._callbacks: List[AlertCallback] = []
        self._last_alert_time: float = 0.0
        self._danger_cd  = danger_cooldown_sec
        self._warning_cd = warning_cooldown_sec
        self._alert_count = 0

        if _HAS_GPIO:
            GPIO.setmode(GPIO.BCM)
            GPIO.setup(buzzer_pin, GPIO.OUT)
            GPIO.setup(led_pin,    GPIO.OUT)
            self._buzzer_pwm = GPIO.PWM(buzzer_pin, buzzer_danger_hz)
            logger.info(f"GPIO initialised: buzzer={buzzer_pin}, led={led_pin}")

    # ──────────────────────────────────────────────────────────────────────
    def add_callback(self, cb: AlertCallback) -> None:
        """Register a callback invoked whenever an alert fires."""
        self._callbacks.append(cb)

    # ──────────────────────────────────────────────────────────────────────
    def evaluate(
        self,
        score: float,
        model_output,    # ModelOutput dataclass
        features: dict,
        session_id: str,
        driver_id: str,
    ) -> AlertLevel:
        """
        Evaluate score → update state → trigger GPIO and callbacks if needed.
        Returns the current AlertLevel.
        """
        import datetime

        # Determine new level
        if score > self.danger_threshold:
            new_level = AlertLevel.DANGER
        elif score > self.warning_threshold:
            new_level = AlertLevel.WARNING
        else:
            new_level = AlertLevel.NORMAL

        now = time.monotonic()
        level_changed = new_level != self._current_level
        cd = self._danger_cd if new_level == AlertLevel.DANGER else self._warning_cd
        cd_expired = (now - self._last_alert_time) > cd

        if new_level != AlertLevel.NORMAL and (level_changed or cd_expired):
            self._current_level  = new_level
            self._last_alert_time = now
            self._alert_count += 1

            event = AlertEvent(
                level=new_level,
                score=score,
                timestamp=datetime.datetime.utcnow().isoformat() + "Z",
                session_id=session_id,
                driver_id=driver_id,
                eye_closure_prob=model_output.eye_closure_prob,
                yawn_prob=model_output.yawn_prob,
                features=features,
            )

            # Fire GPIO in background thread
            threading.Thread(
                target=self._trigger_gpio,
                args=(new_level,),
                daemon=True,
            ).start()

            # Fire callbacks
            for cb in self._callbacks:
                try:
                    cb(event)
                except Exception as e:
                    logger.error(f"Alert callback error: {e}")

            logger.warning(
                f"[ALERT] {new_level.upper()} | score={score:.3f} | "
                f"#alerts={self._alert_count}"
            )

        elif new_level == AlertLevel.NORMAL and self._current_level != AlertLevel.NORMAL:
            self._current_level = AlertLevel.NORMAL
            self._stop_gpio()
            logger.info("Alert cleared → NORMAL")

        return self._current_level

    # ──────────────────────────────────────────────────────────────────────
    def _trigger_gpio(self, level: AlertLevel) -> None:
        """Activate buzzer and LED for the given alert level."""
        if not _HAS_GPIO:
            logger.debug(f"[SIM] GPIO trigger: {level}")
            return

        try:
            freq = self.buzzer_danger_hz if level == AlertLevel.DANGER \
                   else self.buzzer_warning_hz
            GPIO.output(self.led_pin, GPIO.HIGH)
            self._buzzer_pwm.ChangeFrequency(freq)
            self._buzzer_pwm.start(50)          # 50% duty cycle
            time.sleep(self.buzzer_duration_ms / 1000.0)
            self._buzzer_pwm.stop()
            if self._current_level == AlertLevel.NORMAL:
                GPIO.output(self.led_pin, GPIO.LOW)
        except Exception as e:
            logger.error(f"GPIO trigger error: {e}")

    def _stop_gpio(self) -> None:
        if not _HAS_GPIO:
            return
        try:
            self._buzzer_pwm.stop()
            GPIO.output(self.led_pin, GPIO.LOW)
        except Exception:
            pass

    # ──────────────────────────────────────────────────────────────────────
    def cleanup(self) -> None:
        """Release GPIO resources."""
        self._stop_gpio()
        if _HAS_GPIO:
            GPIO.cleanup()

    @property
    def current_level(self) -> AlertLevel:
        return self._current_level

    @property
    def alert_count(self) -> int:
        return self._alert_count
