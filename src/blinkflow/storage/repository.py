"""SQLite persistence repository for BlinkFlow.

Stores minimal, privacy-preserving numerical telemetry, session summaries,
personal baselines, break recommendation history, and user settings locally in
SQLite. Never stores webcam frames, facial recordings, or typed characters.

Database Schema (Version 1)
---------------------------
1. ``schema_metadata``
   - ``key`` (TEXT PRIMARY KEY)
   - ``value`` (TEXT NOT NULL)
2. ``sessions``
   - ``session_id`` (TEXT PRIMARY KEY)
   - ``started_at`` (TEXT NOT NULL, ISO-8601 UTC)
   - ``ended_at`` (TEXT NULL, ISO-8601 UTC)
   - ``status`` (TEXT NOT NULL, ``SessionStatus`` value)
   - ``camera_enabled`` (INTEGER NOT NULL, 0 or 1)
   - ``typing_consent_enabled`` (INTEGER NOT NULL, 0 or 1)
   - ``total_duration_sec`` (REAL NOT NULL)
   - ``active_monitoring_sec`` (REAL NOT NULL)
   - ``mean_blink_rate_per_min`` (REAL NULL)
   - ``mean_ear`` (REAL NULL)
   - ``mean_posture_deviation_deg`` (REAL NULL)
   - ``mean_iki_ms`` (REAL NULL)
   - ``breaks_suggested`` (INTEGER NOT NULL)
   - ``breaks_accepted`` (INTEGER NOT NULL)
   - ``breaks_snoozed`` (INTEGER NOT NULL)
   - ``breaks_dismissed`` (INTEGER NOT NULL)
   - ``confidence`` (REAL NOT NULL)
3. ``telemetry_intervals``
   - ``id`` (INTEGER PRIMARY KEY AUTOINCREMENT)
   - ``session_id`` (TEXT NOT NULL, FK -> ``sessions.session_id`` ON DELETE CASCADE)
   - ``timestamp`` (TEXT NOT NULL, ISO-8601 UTC)
   - Eye summary columns: ``eye_status``, ``ear_left``, ``ear_right``,
     ``ear_mean``, ``blink_detected``, ``blink_count``, ``blink_rate_per_min``,
     ``mean_blink_duration_ms``, ``perclos``, ``eye_confidence``
   - Head-pose summary columns: ``head_pose_status``, ``pitch_deg``,
     ``yaw_deg``, ``roll_deg``, ``posture_deviation_deg``,
     ``head_pose_confidence``
   - Typing summary columns (``NULL`` unless ``typing_consent_granted == 1``):
     ``typing_consent_granted``, ``typing_status``,
     ``typing_window_duration_sec``, ``key_events_count``, ``active_typing_sec``,
     ``mean_iki_ms``, ``iki_std_ms``, ``typing_rate_keys_per_min``,
     ``pause_duration_sec``, ``typing_confidence``
   - Behavioural analysis columns: ``behavioural_state``, ``focus_load_score``,
     ``blink_rate_ratio``, ``posture_drift_deg``, ``typing_cadence_ratio``,
     ``continuous_screen_sec``, ``contributing_signals``, ``analysis_confidence``
4. ``personal_baselines``
   - ``baseline_id`` (TEXT PRIMARY KEY)
   - ``updated_at`` (TEXT NOT NULL, ISO-8601 UTC)
   - ``status`` (TEXT NOT NULL, ``CalibrationStatus`` value)
   - ``sample_count`` (INTEGER NOT NULL)
   - ``baseline_blink_rate_per_min`` (REAL NULL)
   - ``baseline_ear`` (REAL NULL)
   - ``baseline_head_pitch_deg`` (REAL NULL)
   - ``baseline_head_yaw_deg`` (REAL NULL)
   - ``baseline_head_roll_deg`` (REAL NULL)
   - ``baseline_iki_ms`` (REAL NULL)
   - ``confidence`` (REAL NOT NULL)
5. ``break_recommendations``
   - ``id`` (INTEGER PRIMARY KEY AUTOINCREMENT)
   - ``session_id`` (TEXT NOT NULL, FK -> ``sessions.session_id`` ON DELETE CASCADE)
   - ``timestamp`` (TEXT NOT NULL, ISO-8601 UTC)
   - ``urgency`` (TEXT NOT NULL, ``BreakUrgency`` value)
   - ``should_notify`` (INTEGER NOT NULL, 0 or 1)
   - ``recommended_break_sec`` (INTEGER NULL)
   - ``reason_code`` (TEXT NULL)
   - ``message`` (TEXT NULL)
   - ``cooldown_remaining_sec`` (REAL NOT NULL)
   - ``action_state`` (TEXT NOT NULL, ``BreakAction`` value)
   - ``confidence`` (REAL NOT NULL)
6. ``user_settings``
   - ``setting_key`` (TEXT PRIMARY KEY)
   - ``setting_value`` (TEXT NOT NULL, JSON-encoded scalar)
   - ``updated_at`` (TEXT NOT NULL, ISO-8601 UTC)
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Iterator

from blinkflow.config import DatabaseConfig
from blinkflow.models import (
    BehaviouralAnalysis,
    BehaviouralState,
    BreakAction,
    BreakRecommendation,
    BreakUrgency,
    CalibrationStatus,
    EyeActivity,
    HeadPose,
    PersonalBaseline,
    SensorSnapshot,
    SensorStatus,
    SessionStatus,
    SessionSummary,
    TypingActivity,
    utc_now,
)

SCHEMA_VERSION = "1"
SettingValue = str | int | float | bool

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    status TEXT NOT NULL,
    camera_enabled INTEGER NOT NULL,
    typing_consent_enabled INTEGER NOT NULL,
    total_duration_sec REAL NOT NULL,
    active_monitoring_sec REAL NOT NULL,
    mean_blink_rate_per_min REAL,
    mean_ear REAL,
    mean_posture_deviation_deg REAL,
    mean_iki_ms REAL,
    breaks_suggested INTEGER NOT NULL,
    breaks_accepted INTEGER NOT NULL,
    breaks_snoozed INTEGER NOT NULL,
    breaks_dismissed INTEGER NOT NULL,
    confidence REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS telemetry_intervals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    eye_status TEXT,
    ear_left REAL,
    ear_right REAL,
    ear_mean REAL,
    blink_detected INTEGER,
    blink_count INTEGER,
    blink_rate_per_min REAL,
    mean_blink_duration_ms REAL,
    perclos REAL,
    eye_confidence REAL,
    head_pose_status TEXT,
    pitch_deg REAL,
    yaw_deg REAL,
    roll_deg REAL,
    posture_deviation_deg REAL,
    head_pose_confidence REAL,
    typing_consent_granted INTEGER,
    typing_status TEXT,
    typing_window_duration_sec REAL,
    key_events_count INTEGER,
    active_typing_sec REAL,
    mean_iki_ms REAL,
    iki_std_ms REAL,
    typing_rate_keys_per_min REAL,
    pause_duration_sec REAL,
    typing_confidence REAL,
    behavioural_state TEXT,
    focus_load_score REAL,
    blink_rate_ratio REAL,
    posture_drift_deg REAL,
    typing_cadence_ratio REAL,
    continuous_screen_sec REAL,
    contributing_signals TEXT,
    analysis_confidence REAL,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS personal_baselines (
    baseline_id TEXT PRIMARY KEY,
    updated_at TEXT NOT NULL,
    status TEXT NOT NULL,
    sample_count INTEGER NOT NULL,
    baseline_blink_rate_per_min REAL,
    baseline_ear REAL,
    baseline_head_pitch_deg REAL,
    baseline_head_yaw_deg REAL,
    baseline_head_roll_deg REAL,
    baseline_iki_ms REAL,
    confidence REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS break_recommendations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    urgency TEXT NOT NULL,
    should_notify INTEGER NOT NULL,
    recommended_break_sec INTEGER,
    reason_code TEXT,
    message TEXT,
    cooldown_remaining_sec REAL NOT NULL,
    action_state TEXT NOT NULL,
    confidence REAL NOT NULL,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS user_settings (
    setting_key TEXT PRIMARY KEY,
    setting_value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_sessions_started_at
    ON sessions(started_at DESC);

CREATE INDEX IF NOT EXISTS idx_telemetry_session_ts
    ON telemetry_intervals(session_id, timestamp);

CREATE INDEX IF NOT EXISTS idx_breaks_session_ts
    ON break_recommendations(session_id, timestamp);
"""


class StorageError(RuntimeError):
    """Base exception for BlinkFlow SQLite storage failures."""


class DatabaseUnavailableError(StorageError):
    """Raised when the SQLite database file or path cannot be accessed."""


class DatabaseCorruptedError(StorageError):
    """Raised when the SQLite database fails integrity or format checks."""


class StorageIntegrityError(StorageError):
    """Raised when a relational constraint (such as a missing session) fails."""


@dataclass(frozen=True)
class TelemetryRecord:
    """Hydrated numerical telemetry record linked to a session."""

    record_id: int
    session_id: str
    timestamp: datetime
    snapshot: SensorSnapshot
    analysis: BehaviouralAnalysis | None


def _to_iso_utc(dt: datetime) -> str:
    """Validate and serialize a timezone-aware datetime to ISO-8601 UTC."""
    if not isinstance(dt, datetime):
        raise TypeError("Expected a datetime instance.")
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError("Datetime must be timezone-aware (UTC).")
    return dt.astimezone(timezone.utc).isoformat()


def _from_iso_utc(raw: str | None) -> datetime | None:
    """Deserialize an ISO-8601 timestamp string into a UTC-aware datetime."""
    if raw is None:
        return None
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None or dt.utcoffset() is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _validate_non_empty(value: str, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{name} must be a non-empty string.")
    return stripped


def _validate_pagination(limit: int, offset: int = 0) -> None:
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("limit must be a positive integer.")
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError("offset must be a non-negative integer.")


def _bool_to_int(value: bool | None) -> int | None:
    if value is None:
        return None
    return 1 if value else 0


def _int_to_bool(value: int | None) -> bool | None:
    if value is None:
        return None
    return bool(value)


def _is_corruption_error(exc: sqlite3.Error) -> bool:
    msg = str(exc).lower()
    return (
        "not a database" in msg
        or "malformed" in msg
        or "corrupt" in msg
        or isinstance(exc, sqlite3.DatabaseError)
        and "file is encrypted" in msg
    )


class SQLiteRepository:
    """Thread-safe SQLite repository for local BlinkFlow numerical telemetry."""

    def __init__(
        self,
        config: DatabaseConfig,
        *,
        auto_initialize: bool = True,
    ) -> None:
        if not isinstance(config, DatabaseConfig):
            raise TypeError("config must be a DatabaseConfig instance.")
        if not isinstance(auto_initialize, bool):
            raise TypeError("auto_initialize must be a bool.")

        self._config = config
        self._auto_initialize = auto_initialize
        self._lock = threading.RLock()
        self._is_memory = str(config.db_path) == ":memory:"
        self._memory_conn: sqlite3.Connection | None = None

        if self._auto_initialize:
            self.initialize()

    @property
    def db_path(self) -> Path:
        """Return the configured SQLite database path."""
        return self._config.db_path

    def initialize(self) -> None:
        """Create parent directories (if file-backed) and initialize schema."""
        with self._lock:
            if not self._is_memory:
                if self._config.db_path.exists() and self._config.db_path.is_dir():
                    raise DatabaseUnavailableError(
                        f"Database path points to a directory: {self._config.db_path}"
                    )
                try:
                    self._config.db_path.parent.mkdir(parents=True, exist_ok=True)
                except OSError as exc:
                    raise DatabaseUnavailableError(
                        f"Unable to create database directory: {exc}"
                    ) from exc

            with self._transaction(allow_create=True) as conn:
                conn.executescript(SCHEMA_SQL)
                conn.execute(
                    """
                    INSERT INTO schema_metadata (key, value)
                    VALUES ('schema_version', ?)
                    ON CONFLICT(key) DO UPDATE SET value = excluded.value
                    """,
                    (SCHEMA_VERSION,),
                )

    def close(self) -> None:
        """Close any persistent in-memory connection cleanly."""
        with self._lock:
            if self._memory_conn is not None:
                try:
                    self._memory_conn.close()
                finally:
                    self._memory_conn = None

    def is_available(self) -> bool:
        """Return True if the database exists, is readable, and passes integrity check."""
        with self._lock:
            try:
                if not self._is_memory and (
                    not self._config.db_path.exists()
                    or self._config.db_path.is_dir()
                ):
                    return False
                with self._connect(allow_create=False) as conn:
                    row = conn.execute("PRAGMA quick_check").fetchone()
                    return bool(row is not None and row[0] == "ok")
            except StorageError:
                return False

    @contextmanager
    def _connect(self, *, allow_create: bool) -> Iterator[sqlite3.Connection]:
        """Open a configured SQLite connection with error translation."""
        if self._is_memory:
            if self._memory_conn is None:
                if not allow_create:
                    raise DatabaseUnavailableError(
                        "In-memory database has not been initialized."
                    )
                conn = sqlite3.connect(
                    ":memory:",
                    timeout=self._config.connection_timeout_sec,
                    check_same_thread=False,
                )
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA foreign_keys = ON")
                self._memory_conn = conn
            yield self._memory_conn
            return

        db_path = self._config.db_path
        if db_path.exists() and db_path.is_dir():
            raise DatabaseUnavailableError(
                f"Database path points to a directory: {db_path}"
            )
        if not allow_create and not db_path.exists():
            raise DatabaseUnavailableError(
                f"Database file does not exist: {db_path}"
            )

        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(
                str(db_path),
                timeout=self._config.connection_timeout_sec,
                check_same_thread=False,
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            if self._config.enable_wal:
                conn.execute("PRAGMA journal_mode = WAL")
            # Validate readability of existing schema/header early
            conn.execute("SELECT name FROM sqlite_master LIMIT 1").fetchall()
            yield conn
        except sqlite3.IntegrityError as exc:
            raise StorageIntegrityError(str(exc)) from exc
        except sqlite3.DatabaseError as exc:
            if _is_corruption_error(exc):
                raise DatabaseCorruptedError(
                    f"SQLite database appears corrupted: {exc}"
                ) from exc
            raise DatabaseUnavailableError(
                f"SQLite database is unavailable: {exc}"
            ) from exc
        except OSError as exc:
            raise DatabaseUnavailableError(
                f"Filesystem error accessing SQLite database: {exc}"
            ) from exc
        finally:
            if conn is not None:
                conn.close()

    @contextmanager
    def _transaction(
        self, *, allow_create: bool | None = None
    ) -> Iterator[sqlite3.Connection]:
        """Execute a database operation inside an explicit atomic transaction."""
        can_create = self._auto_initialize if allow_create is None else allow_create
        with self._lock:
            with self._connect(allow_create=can_create) as conn:
                try:
                    conn.execute("BEGIN")
                    yield conn
                    conn.commit()
                except sqlite3.IntegrityError as exc:
                    conn.rollback()
                    raise StorageIntegrityError(str(exc)) from exc
                except sqlite3.DatabaseError as exc:
                    conn.rollback()
                    if _is_corruption_error(exc):
                        raise DatabaseCorruptedError(
                            f"SQLite database appears corrupted: {exc}"
                        ) from exc
                    raise DatabaseUnavailableError(
                        f"SQLite database transaction failed: {exc}"
                    ) from exc
                except Exception:
                    conn.rollback()
                    raise

    def _ensure_ready_for_write(self) -> None:
        if self._auto_initialize:
            if self._is_memory and self._memory_conn is None:
                self.initialize()
            elif not self._is_memory and not self._config.db_path.exists():
                self.initialize()

    def save_session(self, summary: SessionSummary) -> None:
        """Create or update a session summary record."""
        if not isinstance(summary, SessionSummary):
            raise TypeError("summary must be a SessionSummary instance.")

        with self._lock:
            self._ensure_ready_for_write()
            with self._transaction() as conn:
                conn.execute(
                    """
                    INSERT INTO sessions (
                        session_id, started_at, ended_at, status,
                        camera_enabled, typing_consent_enabled,
                        total_duration_sec, active_monitoring_sec,
                        mean_blink_rate_per_min, mean_ear,
                        mean_posture_deviation_deg, mean_iki_ms,
                        breaks_suggested, breaks_accepted,
                        breaks_snoozed, breaks_dismissed, confidence
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(session_id) DO UPDATE SET
                        started_at = excluded.started_at,
                        ended_at = excluded.ended_at,
                        status = excluded.status,
                        camera_enabled = excluded.camera_enabled,
                        typing_consent_enabled = excluded.typing_consent_enabled,
                        total_duration_sec = excluded.total_duration_sec,
                        active_monitoring_sec = excluded.active_monitoring_sec,
                        mean_blink_rate_per_min = excluded.mean_blink_rate_per_min,
                        mean_ear = excluded.mean_ear,
                        mean_posture_deviation_deg = excluded.mean_posture_deviation_deg,
                        mean_iki_ms = excluded.mean_iki_ms,
                        breaks_suggested = excluded.breaks_suggested,
                        breaks_accepted = excluded.breaks_accepted,
                        breaks_snoozed = excluded.breaks_snoozed,
                        breaks_dismissed = excluded.breaks_dismissed,
                        confidence = excluded.confidence
                    """,
                    (
                        summary.session_id,
                        _to_iso_utc(summary.started_at),
                        _to_iso_utc(summary.ended_at)
                        if summary.ended_at is not None
                        else None,
                        summary.status.value,
                        1 if summary.camera_enabled else 0,
                        1 if summary.typing_consent_enabled else 0,
                        summary.total_duration_sec,
                        summary.active_monitoring_sec,
                        summary.mean_blink_rate_per_min,
                        summary.mean_ear,
                        summary.mean_posture_deviation_deg,
                        summary.mean_iki_ms,
                        summary.breaks_suggested,
                        summary.breaks_accepted,
                        summary.breaks_snoozed,
                        summary.breaks_dismissed,
                        summary.confidence,
                    ),
                )

    def get_session(self, session_id: str) -> SessionSummary | None:
        """Retrieve a single session summary by ID, or None if absent."""
        clean_id = _validate_non_empty(session_id, "session_id")
        with self._lock:
            with self._connect(allow_create=False) as conn:
                row = conn.execute(
                    "SELECT * FROM sessions WHERE session_id = ?",
                    (clean_id,),
                ).fetchone()
                if row is None:
                    return None
                return self._row_to_session(row)

    def get_session_history(
        self, *, limit: int = 50, offset: int = 0
    ) -> list[SessionSummary]:
        """Retrieve session history ordered newest-first."""
        _validate_pagination(limit, offset)
        with self._lock:
            with self._connect(allow_create=False) as conn:
                rows = conn.execute(
                    """
                    SELECT * FROM sessions
                    ORDER BY started_at DESC
                    LIMIT ? OFFSET ?
                    """,
                    (limit, offset),
                ).fetchall()
                return [self._row_to_session(row) for row in rows]

    def delete_session(self, session_id: str) -> bool:
        """Delete an individual session and its cascading telemetry/break records."""
        clean_id = _validate_non_empty(session_id, "session_id")
        with self._lock:
            with self._transaction(allow_create=False) as conn:
                cursor = conn.execute(
                    "DELETE FROM sessions WHERE session_id = ?",
                    (clean_id,),
                )
                return cursor.rowcount > 0

    def save_telemetry_summary(
        self,
        session_id: str,
        snapshot: SensorSnapshot | None = None,
        analysis: BehaviouralAnalysis | None = None,
        *,
        eye_activity: EyeActivity | None = None,
        head_pose: HeadPose | None = None,
        typing_activity: TypingActivity | None = None,
        timestamp: datetime | None = None,
    ) -> int:
        """Persist permitted numerical summaries for eye, head-pose, typing, and analysis.

        Never stores raw frames, landmarks, or keyboard characters.
        """
        clean_id = _validate_non_empty(session_id, "session_id")
        if snapshot is not None and not isinstance(snapshot, SensorSnapshot):
            raise TypeError("snapshot must be a SensorSnapshot or None.")
        if analysis is not None and not isinstance(analysis, BehaviouralAnalysis):
            raise TypeError("analysis must be a BehaviouralAnalysis or None.")
        if eye_activity is not None and not isinstance(eye_activity, EyeActivity):
            raise TypeError("eye_activity must be an EyeActivity or None.")
        if head_pose is not None and not isinstance(head_pose, HeadPose):
            raise TypeError("head_pose must be a HeadPose or None.")
        if typing_activity is not None and not isinstance(
            typing_activity, TypingActivity
        ):
            raise TypeError("typing_activity must be a TypingActivity or None.")

        eff_eye = eye_activity or (snapshot.eye_activity if snapshot else None)
        eff_pose = head_pose or (snapshot.head_pose if snapshot else None)
        eff_typing = typing_activity or (
            snapshot.typing_activity if snapshot else None
        )

        if (
            eff_eye is None
            and eff_pose is None
            and eff_typing is None
            and analysis is None
        ):
            raise ValueError(
                "At least one numerical summary (eye, head_pose, typing, or analysis) "
                "must be provided."
            )

        eff_timestamp = timestamp
        if eff_timestamp is None:
            if snapshot is not None:
                eff_timestamp = snapshot.timestamp
            elif analysis is not None:
                eff_timestamp = analysis.timestamp
            elif eff_eye is not None:
                eff_timestamp = eff_eye.timestamp
            elif eff_pose is not None:
                eff_timestamp = eff_pose.timestamp
            elif eff_typing is not None:
                eff_timestamp = eff_typing.timestamp
            else:
                eff_timestamp = utc_now()

        # Enforce privacy rule: never store typing metrics unless consent was granted.
        consent_granted = bool(eff_typing is not None and eff_typing.consent_granted)

        with self._lock:
            self._ensure_ready_for_write()
            with self._transaction() as conn:
                cursor = conn.execute(
                    """
                    INSERT INTO telemetry_intervals (
                        session_id, timestamp,
                        eye_status, ear_left, ear_right, ear_mean,
                        blink_detected, blink_count, blink_rate_per_min,
                        mean_blink_duration_ms, perclos, eye_confidence,
                        head_pose_status, pitch_deg, yaw_deg, roll_deg,
                        posture_deviation_deg, head_pose_confidence,
                        typing_consent_granted, typing_status,
                        typing_window_duration_sec, key_events_count,
                        active_typing_sec, mean_iki_ms, iki_std_ms,
                        typing_rate_keys_per_min, pause_duration_sec,
                        typing_confidence,
                        behavioural_state, focus_load_score, blink_rate_ratio,
                        posture_drift_deg, typing_cadence_ratio,
                        continuous_screen_sec, contributing_signals,
                        analysis_confidence
                    ) VALUES (
                        ?, ?,
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                        ?, ?, ?, ?, ?, ?,
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                        ?, ?, ?, ?, ?, ?, ?, ?
                    )
                    """,
                    (
                        clean_id,
                        _to_iso_utc(eff_timestamp),
                        eff_eye.status.value if eff_eye else None,
                        eff_eye.ear_left if eff_eye else None,
                        eff_eye.ear_right if eff_eye else None,
                        eff_eye.ear_mean if eff_eye else None,
                        _bool_to_int(eff_eye.blink_detected) if eff_eye else None,
                        eff_eye.blink_count if eff_eye else None,
                        eff_eye.blink_rate_per_min if eff_eye else None,
                        eff_eye.mean_blink_duration_ms if eff_eye else None,
                        eff_eye.perclos if eff_eye else None,
                        eff_eye.confidence if eff_eye else None,
                        eff_pose.status.value if eff_pose else None,
                        eff_pose.pitch_deg if eff_pose else None,
                        eff_pose.yaw_deg if eff_pose else None,
                        eff_pose.roll_deg if eff_pose else None,
                        eff_pose.posture_deviation_deg if eff_pose else None,
                        eff_pose.confidence if eff_pose else None,
                        _bool_to_int(eff_typing.consent_granted)
                        if eff_typing
                        else None,
                        eff_typing.status.value if eff_typing else None,
                        eff_typing.window_duration_sec
                        if (eff_typing and consent_granted)
                        else None,
                        eff_typing.key_events_count
                        if (eff_typing and consent_granted)
                        else None,
                        eff_typing.active_typing_sec
                        if (eff_typing and consent_granted)
                        else None,
                        eff_typing.mean_iki_ms
                        if (eff_typing and consent_granted)
                        else None,
                        eff_typing.iki_std_ms
                        if (eff_typing and consent_granted)
                        else None,
                        eff_typing.typing_rate_keys_per_min
                        if (eff_typing and consent_granted)
                        else None,
                        eff_typing.pause_duration_sec
                        if (eff_typing and consent_granted)
                        else None,
                        eff_typing.confidence
                        if (eff_typing and consent_granted)
                        else (0.0 if eff_typing else None),
                        analysis.state.value if analysis else None,
                        analysis.focus_load_score if analysis else None,
                        analysis.blink_rate_ratio if analysis else None,
                        analysis.posture_drift_deg if analysis else None,
                        analysis.typing_cadence_ratio if analysis else None,
                        analysis.continuous_screen_sec if analysis else None,
                        json.dumps(list(analysis.contributing_signals))
                        if analysis
                        else None,
                        analysis.confidence if analysis else None,
                    ),
                )
                return int(cursor.lastrowid)

    def get_session_telemetry(
        self, session_id: str, *, limit: int = 500
    ) -> list[TelemetryRecord]:
        """Retrieve numerical telemetry records for a given session in chronological order."""
        clean_id = _validate_non_empty(session_id, "session_id")
        _validate_pagination(limit)
        with self._lock:
            with self._connect(allow_create=False) as conn:
                rows = conn.execute(
                    """
                    SELECT * FROM telemetry_intervals
                    WHERE session_id = ?
                    ORDER BY timestamp ASC, id ASC
                    LIMIT ?
                    """,
                    (clean_id, limit),
                ).fetchall()
                return [self._row_to_telemetry(row) for row in rows]

    def save_baseline(self, baseline: PersonalBaseline) -> None:
        """Persist or update a calibrated personal baseline."""
        if not isinstance(baseline, PersonalBaseline):
            raise TypeError("baseline must be a PersonalBaseline instance.")

        with self._lock:
            self._ensure_ready_for_write()
            with self._transaction() as conn:
                conn.execute(
                    """
                    INSERT INTO personal_baselines (
                        baseline_id, updated_at, status, sample_count,
                        baseline_blink_rate_per_min, baseline_ear,
                        baseline_head_pitch_deg, baseline_head_yaw_deg,
                        baseline_head_roll_deg, baseline_iki_ms, confidence
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(baseline_id) DO UPDATE SET
                        updated_at = excluded.updated_at,
                        status = excluded.status,
                        sample_count = excluded.sample_count,
                        baseline_blink_rate_per_min = excluded.baseline_blink_rate_per_min,
                        baseline_ear = excluded.baseline_ear,
                        baseline_head_pitch_deg = excluded.baseline_head_pitch_deg,
                        baseline_head_yaw_deg = excluded.baseline_head_yaw_deg,
                        baseline_head_roll_deg = excluded.baseline_head_roll_deg,
                        baseline_iki_ms = excluded.baseline_iki_ms,
                        confidence = excluded.confidence
                    """,
                    (
                        baseline.baseline_id,
                        _to_iso_utc(baseline.updated_at),
                        baseline.status.value,
                        baseline.sample_count,
                        baseline.baseline_blink_rate_per_min,
                        baseline.baseline_ear,
                        baseline.baseline_head_pitch_deg,
                        baseline.baseline_head_yaw_deg,
                        baseline.baseline_head_roll_deg,
                        baseline.baseline_iki_ms,
                        baseline.confidence,
                    ),
                )

    def get_baseline(self, baseline_id: str = "default") -> PersonalBaseline | None:
        """Retrieve a persisted personal baseline by ID, or None if absent."""
        clean_id = _validate_non_empty(baseline_id, "baseline_id")
        with self._lock:
            with self._connect(allow_create=False) as conn:
                row = conn.execute(
                    "SELECT * FROM personal_baselines WHERE baseline_id = ?",
                    (clean_id,),
                ).fetchone()
                if row is None:
                    return None
                return PersonalBaseline(
                    baseline_id=str(row["baseline_id"]),
                    updated_at=_from_iso_utc(str(row["updated_at"])) or utc_now(),
                    status=CalibrationStatus(str(row["status"])),
                    sample_count=int(row["sample_count"]),
                    baseline_blink_rate_per_min=row["baseline_blink_rate_per_min"],
                    baseline_ear=row["baseline_ear"],
                    baseline_head_pitch_deg=row["baseline_head_pitch_deg"],
                    baseline_head_yaw_deg=row["baseline_head_yaw_deg"],
                    baseline_head_roll_deg=row["baseline_head_roll_deg"],
                    baseline_iki_ms=row["baseline_iki_ms"],
                    confidence=float(row["confidence"]),
                )

    def save_break_recommendation(
        self, session_id: str, recommendation: BreakRecommendation
    ) -> int:
        """Persist a break recommendation event for a session."""
        clean_id = _validate_non_empty(session_id, "session_id")
        if not isinstance(recommendation, BreakRecommendation):
            raise TypeError(
                "recommendation must be a BreakRecommendation instance."
            )

        with self._lock:
            self._ensure_ready_for_write()
            with self._transaction() as conn:
                cursor = conn.execute(
                    """
                    INSERT INTO break_recommendations (
                        session_id, timestamp, urgency, should_notify,
                        recommended_break_sec, reason_code, message,
                        cooldown_remaining_sec, action_state, confidence
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        clean_id,
                        _to_iso_utc(recommendation.timestamp),
                        recommendation.urgency.value,
                        1 if recommendation.should_notify else 0,
                        recommendation.recommended_break_sec,
                        recommendation.reason_code,
                        recommendation.message,
                        recommendation.cooldown_remaining_sec,
                        recommendation.action_state.value,
                        recommendation.confidence,
                    ),
                )
                return int(cursor.lastrowid)

    def get_break_history(
        self, session_id: str | None = None, *, limit: int = 100
    ) -> list[BreakRecommendation]:
        """Retrieve break recommendation history (optionally filtered by session)."""
        _validate_pagination(limit)
        if session_id is not None:
            session_id = _validate_non_empty(session_id, "session_id")

        with self._lock:
            with self._connect(allow_create=False) as conn:
                if session_id is not None:
                    rows = conn.execute(
                        """
                        SELECT * FROM break_recommendations
                        WHERE session_id = ?
                        ORDER BY timestamp DESC, id DESC
                        LIMIT ?
                        """,
                        (session_id, limit),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT * FROM break_recommendations
                        ORDER BY timestamp DESC, id DESC
                        LIMIT ?
                        """,
                        (limit,),
                    ).fetchall()
                return [
                    BreakRecommendation(
                        timestamp=_from_iso_utc(str(row["timestamp"])) or utc_now(),
                        urgency=BreakUrgency(str(row["urgency"])),
                        should_notify=bool(row["should_notify"]),
                        recommended_break_sec=row["recommended_break_sec"],
                        reason_code=row["reason_code"],
                        message=row["message"],
                        cooldown_remaining_sec=float(row["cooldown_remaining_sec"]),
                        action_state=BreakAction(str(row["action_state"])),
                        confidence=float(row["confidence"]),
                    )
                    for row in rows
                ]

    def save_setting(self, key: str, value: SettingValue) -> None:
        """Persist a scalar user configuration setting."""
        clean_key = _validate_non_empty(key, "key")
        if not isinstance(value, (str, int, float, bool)):
            raise TypeError(
                "Setting value must be a scalar (str, int, float, or bool)."
            )
        encoded = json.dumps(value)
        updated_at = _to_iso_utc(utc_now())

        with self._lock:
            self._ensure_ready_for_write()
            with self._transaction() as conn:
                conn.execute(
                    """
                    INSERT INTO user_settings (setting_key, setting_value, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(setting_key) DO UPDATE SET
                        setting_value = excluded.setting_value,
                        updated_at = excluded.updated_at
                    """,
                    (clean_key, encoded, updated_at),
                )

    def get_setting(
        self, key: str, default: SettingValue | None = None
    ) -> SettingValue | None:
        """Retrieve a persisted scalar user setting, or return ``default``."""
        clean_key = _validate_non_empty(key, "key")
        with self._lock:
            with self._connect(allow_create=False) as conn:
                row = conn.execute(
                    "SELECT setting_value FROM user_settings WHERE setting_key = ?",
                    (clean_key,),
                ).fetchone()
                if row is None:
                    return default
                decoded = json.loads(str(row["setting_value"]))
                if isinstance(decoded, (str, int, float, bool)):
                    return decoded
                return default

    def get_all_settings(self) -> dict[str, SettingValue]:
        """Return all persisted scalar user settings."""
        with self._lock:
            with self._connect(allow_create=False) as conn:
                rows = conn.execute(
                    "SELECT setting_key, setting_value FROM user_settings ORDER BY setting_key"
                ).fetchall()
                result: dict[str, SettingValue] = {}
                for row in rows:
                    decoded = json.loads(str(row["setting_value"]))
                    if isinstance(decoded, (str, int, float, bool)):
                        result[str(row["setting_key"])] = decoded
                return result

    def delete_all_data(self) -> None:
        """Delete all stored application data across all tables atomically."""
        with self._lock:
            with self._transaction(allow_create=False) as conn:
                conn.execute("DELETE FROM break_recommendations")
                conn.execute("DELETE FROM telemetry_intervals")
                conn.execute("DELETE FROM sessions")
                conn.execute("DELETE FROM personal_baselines")
                conn.execute("DELETE FROM user_settings")

    @staticmethod
    def _row_to_session(row: sqlite3.Row) -> SessionSummary:
        started_at = _from_iso_utc(str(row["started_at"]))
        if started_at is None:
            raise DatabaseCorruptedError("Session row missing started_at timestamp.")
        return SessionSummary(
            session_id=str(row["session_id"]),
            started_at=started_at,
            ended_at=_from_iso_utc(row["ended_at"]),
            status=SessionStatus(str(row["status"])),
            camera_enabled=bool(row["camera_enabled"]),
            typing_consent_enabled=bool(row["typing_consent_enabled"]),
            total_duration_sec=float(row["total_duration_sec"]),
            active_monitoring_sec=float(row["active_monitoring_sec"]),
            mean_blink_rate_per_min=row["mean_blink_rate_per_min"],
            mean_ear=row["mean_ear"],
            mean_posture_deviation_deg=row["mean_posture_deviation_deg"],
            mean_iki_ms=row["mean_iki_ms"],
            breaks_suggested=int(row["breaks_suggested"]),
            breaks_accepted=int(row["breaks_accepted"]),
            breaks_snoozed=int(row["breaks_snoozed"]),
            breaks_dismissed=int(row["breaks_dismissed"]),
            confidence=float(row["confidence"]),
        )

    @staticmethod
    def _row_to_telemetry(row: sqlite3.Row) -> TelemetryRecord:
        ts = _from_iso_utc(str(row["timestamp"])) or utc_now()

        eye: EyeActivity | None = None
        if row["eye_status"] is not None:
            eye = EyeActivity(
                timestamp=ts,
                status=SensorStatus(str(row["eye_status"])),
                ear_left=row["ear_left"],
                ear_right=row["ear_right"],
                ear_mean=row["ear_mean"],
                blink_detected=_int_to_bool(row["blink_detected"]),
                blink_count=row["blink_count"],
                blink_rate_per_min=row["blink_rate_per_min"],
                mean_blink_duration_ms=row["mean_blink_duration_ms"],
                perclos=row["perclos"],
                confidence=float(row["eye_confidence"] or 0.0),
            )

        pose: HeadPose | None = None
        if row["head_pose_status"] is not None:
            pose = HeadPose(
                timestamp=ts,
                status=SensorStatus(str(row["head_pose_status"])),
                pitch_deg=row["pitch_deg"],
                yaw_deg=row["yaw_deg"],
                roll_deg=row["roll_deg"],
                posture_deviation_deg=row["posture_deviation_deg"],
                confidence=float(row["head_pose_confidence"] or 0.0),
            )

        typing: TypingActivity | None = None
        if row["typing_status"] is not None:
            consent = bool(row["typing_consent_granted"])
            typing = TypingActivity(
                timestamp=ts,
                consent_granted=consent,
                status=SensorStatus(str(row["typing_status"])),
                window_duration_sec=row["typing_window_duration_sec"]
                if consent
                else None,
                key_events_count=row["key_events_count"] if consent else None,
                active_typing_sec=row["active_typing_sec"] if consent else None,
                mean_iki_ms=row["mean_iki_ms"] if consent else None,
                iki_std_ms=row["iki_std_ms"] if consent else None,
                typing_rate_keys_per_min=row["typing_rate_keys_per_min"]
                if consent
                else None,
                pause_duration_sec=row["pause_duration_sec"] if consent else None,
                confidence=float(row["typing_confidence"] or 0.0)
                if consent
                else 0.0,
            )

        cam_status = eye.status if eye else (pose.status if pose else SensorStatus.UNAVAILABLE)
        typ_status = typing.status if typing else SensorStatus.NO_CONSENT
        confs = [
            c
            for c in (
                eye.confidence if eye else None,
                pose.confidence if pose else None,
                typing.confidence if typing else None,
            )
            if c is not None
        ]
        snap_conf = sum(confs) / len(confs) if confs else 0.0
        snapshot = SensorSnapshot(
            timestamp=ts,
            eye_activity=eye,
            head_pose=pose,
            typing_activity=typing,
            camera_status=cam_status,
            typing_status=typ_status,
            confidence=snap_conf,
        )

        analysis: BehaviouralAnalysis | None = None
        if row["behavioural_state"] is not None:
            raw_signals = row["contributing_signals"]
            signals = (
                tuple(str(s) for s in json.loads(str(raw_signals)))
                if raw_signals is not None
                else ()
            )
            analysis = BehaviouralAnalysis(
                timestamp=ts,
                state=BehaviouralState(str(row["behavioural_state"])),
                focus_load_score=row["focus_load_score"],
                blink_rate_ratio=row["blink_rate_ratio"],
                posture_drift_deg=row["posture_drift_deg"],
                typing_cadence_ratio=row["typing_cadence_ratio"],
                continuous_screen_sec=float(row["continuous_screen_sec"] or 0.0),
                contributing_signals=signals,
                confidence=float(row["analysis_confidence"] or 0.0),
            )

        return TelemetryRecord(
            record_id=int(row["id"]),
            session_id=str(row["session_id"]),
            timestamp=ts,
            snapshot=snapshot,
            analysis=analysis,
        )


__all__ = [
    "DatabaseCorruptedError",
    "DatabaseUnavailableError",
    "SCHEMA_SQL",
    "SCHEMA_VERSION",
    "SQLiteRepository",
    "StorageError",
    "StorageIntegrityError",
    "TelemetryRecord",
]
