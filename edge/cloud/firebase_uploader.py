"""
firebase_uploader.py — Cloud Layer
Batched, non-blocking Firebase Realtime Database uploader.
Queues snapshot dicts and flushes them in a background thread.

Firebase Schema:
    drivers/
      {driver_id}/
        profile/           ← set once from device
        sessions/
          {session_id}/
            meta/          ← session metadata
            snapshots/     ← time-series data (push)
            alerts/        ← alert events (push)
"""

import threading
import queue
import time
import uuid
import logging
import json
from typing import Any, Dict, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Firebase SDK import with graceful fallback
try:
    import firebase_admin
    from firebase_admin import credentials, db as firebase_db
    _HAS_FIREBASE = True
except ImportError:
    _HAS_FIREBASE = False
    logger.warning("firebase_admin not installed — cloud upload disabled.")


@dataclass
class _UploadTask:
    path: str
    data: Dict[str, Any]
    push: bool = True    # True = push (new child), False = update (merge)


class FirebaseUploader:
    """
    Thread-safe, non-blocking Firebase Realtime Database uploader.

    All snapshot and alert data is queued internally and flushed by a
    background daemon thread. This ensures the main processing loop
    is never blocked by network I/O.

    Usage:
        uploader = FirebaseUploader(db_url=..., cred_path=..., ...)
        uploader.start()
        uploader.push_snapshot(session_id, driver_id, snapshot_dict)
        uploader.push_alert(session_id, driver_id, alert_dict)
        uploader.stop()
    """

    def __init__(
        self,
        db_url: str,
        cred_path: str,
        driver_id: str,
        device_id: str,
        upload_interval_sec: float = 5.0,
        max_queue_size: int = 200,
    ):
        self.db_url              = db_url
        self.cred_path           = cred_path
        self.driver_id           = driver_id
        self.device_id           = device_id
        self.upload_interval_sec = upload_interval_sec

        self._queue: queue.Queue = queue.Queue(maxsize=max_queue_size)
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._connected  = False
        self._db_ref     = None

    # ──────────────────────────────────────────────────────────────────────
    def _init_firebase(self) -> bool:
        """Initialise Firebase Admin SDK (once)."""
        if not _HAS_FIREBASE:
            return False
        try:
            if not firebase_admin._apps:
                cred = credentials.Certificate(self.cred_path)
                firebase_admin.initialize_app(cred, {"databaseURL": self.db_url})
            self._db_ref = firebase_db.reference("/")
            self._connected = True
            logger.info(f"Firebase connected: {self.db_url}")
            return True
        except Exception as e:
            logger.error(f"Firebase init failed: {e}")
            return False

    # ──────────────────────────────────────────────────────────────────────
    def start(self) -> None:
        """Start the background upload thread."""
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop, daemon=True, name="firebase-uploader"
        )
        self._thread.start()
        logger.info("FirebaseUploader started.")

    # ──────────────────────────────────────────────────────────────────────
    def stop(self, timeout: float = 5.0) -> None:
        """Signal the background thread to stop and wait for it."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=timeout)
        logger.info("FirebaseUploader stopped.")

    # ──────────────────────────────────────────────────────────────────────
    def push_snapshot(
        self, session_id: str, snapshot: Dict[str, Any]
    ) -> None:
        """Queue a feature/score snapshot for upload."""
        path = f"drivers/{self.driver_id}/sessions/{session_id}/snapshots"
        self._enqueue(_UploadTask(path=path, data=snapshot, push=True))

    def push_alert(
        self, session_id: str, alert: Dict[str, Any]
    ) -> None:
        """Queue an alert event for upload."""
        path = f"drivers/{self.driver_id}/sessions/{session_id}/alerts"
        self._enqueue(_UploadTask(path=path, data=alert, push=True))

    def update_session_meta(
        self, session_id: str, meta: Dict[str, Any]
    ) -> None:
        """Update session metadata (non-push, merge)."""
        path = f"drivers/{self.driver_id}/sessions/{session_id}/meta"
        self._enqueue(_UploadTask(path=path, data=meta, push=False))

    def set_driver_profile(self, profile: Dict[str, Any]) -> None:
        """Write/update driver profile (non-push, merge)."""
        path = f"drivers/{self.driver_id}/profile"
        self._enqueue(_UploadTask(path=path, data=profile, push=False))

    # ──────────────────────────────────────────────────────────────────────
    def _enqueue(self, task: _UploadTask) -> None:
        try:
            self._queue.put_nowait(task)
        except queue.Full:
            # Drop oldest item to make room
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(task)
            except queue.Empty:
                pass
            logger.warning("Upload queue full — oldest item dropped.")

    # ──────────────────────────────────────────────────────────────────────
    def _run_loop(self) -> None:
        """Background thread: connect → drain queue periodically."""
        connected = self._init_firebase()

        while not self._stop_event.is_set():
            tasks = []
            # Drain all available tasks
            while True:
                try:
                    tasks.append(self._queue.get_nowait())
                except queue.Empty:
                    break

            if connected and tasks:
                for task in tasks:
                    self._upload(task)

            elif not connected:
                # Retry connection
                connected = self._init_firebase()

            time.sleep(self.upload_interval_sec)

        # Final flush
        logger.info("FirebaseUploader doing final flush…")
        while not self._queue.empty():
            try:
                self._upload(self._queue.get_nowait())
            except queue.Empty:
                break

    # ──────────────────────────────────────────────────────────────────────
    def _upload(self, task: _UploadTask) -> None:
        if not self._db_ref:
            return
        try:
            ref = self._db_ref.child(task.path)
            if task.push:
                ref.push(task.data)
            else:
                ref.update(task.data)
        except Exception as e:
            logger.error(f"Firebase upload error [{task.path}]: {e}")

    # ──────────────────────────────────────────────────────────────────────
    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def queue_size(self) -> int:
        return self._queue.qsize()
