"""Tests for ``blinkflow.storage.repository``."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3

import pytest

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
)
from blinkflow.storage import (
    DatabaseCorruptedError,
    DatabaseUnavailableError,
    SCHEMA_VERSION,
    SQLiteRepository,
    StorageIntegrityError,
)


def _utc(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 12, 16, hour, minute, 0, tzinfo=timezone.utc)


def test_database_auto_initialization_and_idempotency(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "dir" / "blinkflow.db"
    repo = SQLiteRepository(DatabaseConfig(db_path=db_path))

    assert db_path.exists()
    assert repo.is_available() is True

    # Calling initialize again is safe and keeps schema version intact
    repo.initialize()
    with sqlite3.connect(str(db_path)) as conn:
        row = conn.execute(
            "SELECT value FROM schema_metadata WHERE key = 'schema_version'"
        ).fetchone()
        assert row is not None
        assert row[0] == SCHEMA_VERSION


def test_save_and_retrieve_sessions_and_history(tmp_path: Path) -> None:
    db_path = tmp_path / "blinkflow.db"
    repo = SQLiteRepository(DatabaseConfig(db_path=db_path))

    s1 = SessionSummary(
        session_id="sess-1",
        started_at=_utc(9, 0),
        ended_at=_utc(9, 30),
        status=SessionStatus.COMPLETED,
        camera_enabled=True,
        typing_consent_enabled=False,
        total_duration_sec=1800.0,
        active_monitoring_sec=1700.0,
        mean_blink_rate_per_min=14.5,
        mean_ear=0.27,
        mean_posture_deviation_deg=None,
        mean_iki_ms=None,
        breaks_suggested=2,
        breaks_accepted=1,
        breaks_snoozed=1,
        breaks_dismissed=0,
        confidence=0.85,
    )
    s2 = SessionSummary(
        session_id="sess-2",
        started_at=_utc(11, 0),
        status=SessionStatus.RUNNING,
        camera_enabled=True,
        typing_consent_enabled=True,
        total_duration_sec=300.0,
        active_monitoring_sec=300.0,
        confidence=0.9,
    )

    repo.save_session(s1)
    repo.save_session(s2)

    loaded_1 = repo.get_session("sess-1")
    assert loaded_1 == s1
    assert loaded_1 is not None
    assert loaded_1.mean_posture_deviation_deg is None
    assert loaded_1.mean_iki_ms is None

    # Update s2 with end timestamp
    s2_ended = SessionSummary(
        session_id="sess-2",
        started_at=_utc(11, 0),
        ended_at=_utc(11, 15),
        status=SessionStatus.COMPLETED,
        camera_enabled=True,
        typing_consent_enabled=True,
        total_duration_sec=900.0,
        active_monitoring_sec=880.0,
        mean_iki_ms=195.0,
        confidence=0.92,
    )
    repo.save_session(s2_ended)

    history = repo.get_session_history(limit=10, offset=0)
    assert [s.session_id for s in history] == ["sess-2", "sess-1"]
    assert history[0].ended_at == _utc(11, 15)
    assert repo.get_session("non-existent") is None


def test_save_and_retrieve_telemetry_baseline_breaks_and_settings(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "blinkflow.db"
    repo = SQLiteRepository(DatabaseConfig(db_path=db_path))
    ts = _utc(10, 0)

    repo.save_session(
        SessionSummary(
            session_id="sess-1",
            started_at=ts,
            status=SessionStatus.RUNNING,
            camera_enabled=True,
            typing_consent_enabled=True,
        )
    )

    eye = EyeActivity(
        timestamp=ts,
        status=SensorStatus.ACTIVE,
        ear_left=0.27,
        ear_right=0.28,
        ear_mean=0.275,
        blink_detected=True,
        blink_count=5,
        blink_rate_per_min=15.0,
        mean_blink_duration_ms=135.0,
        perclos=0.04,
        confidence=0.91,
    )
    pose = HeadPose(
        timestamp=ts,
        status=SensorStatus.ACTIVE,
        pitch_deg=-5.0,
        yaw_deg=1.5,
        roll_deg=0.5,
        posture_deviation_deg=5.2,
        confidence=0.87,
    )
    typing = TypingActivity(
        timestamp=ts,
        consent_granted=True,
        status=SensorStatus.ACTIVE,
        window_duration_sec=60.0,
        key_events_count=85,
        active_typing_sec=35.0,
        mean_iki_ms=215.0,
        iki_std_ms=42.0,
        typing_rate_keys_per_min=85.0,
        pause_duration_sec=2.0,
        confidence=0.95,
    )
    snapshot = SensorSnapshot(
        timestamp=ts,
        eye_activity=eye,
        head_pose=pose,
        typing_activity=typing,
        camera_status=SensorStatus.ACTIVE,
        typing_status=SensorStatus.ACTIVE,
        confidence=0.91,
    )
    analysis = BehaviouralAnalysis(
        timestamp=ts,
        state=BehaviouralState.TYPICAL,
        focus_load_score=0.42,
        blink_rate_ratio=0.95,
        posture_drift_deg=3.0,
        typing_cadence_ratio=1.02,
        continuous_screen_sec=600.0,
        contributing_signals=("eye_activity", "head_pose", "typing_activity"),
        confidence=0.88,
    )

    row_id = repo.save_telemetry_summary("sess-1", snapshot, analysis)
    assert row_id >= 1

    telemetry = repo.get_session_telemetry("sess-1")
    assert len(telemetry) == 1
    rec = telemetry[0]
    assert rec.snapshot.eye_activity == eye
    assert rec.snapshot.head_pose == pose
    assert rec.snapshot.typing_activity == typing
    assert rec.analysis == analysis

    baseline = PersonalBaseline(
        baseline_id="default",
        updated_at=ts,
        status=CalibrationStatus.CALIBRATED,
        sample_count=50,
        baseline_blink_rate_per_min=16.0,
        baseline_ear=0.28,
        baseline_head_pitch_deg=-2.0,
        baseline_head_yaw_deg=0.0,
        baseline_head_roll_deg=0.0,
        baseline_iki_ms=210.0,
        confidence=0.9,
    )
    repo.save_baseline(baseline)
    assert repo.get_baseline("default") == baseline
    assert repo.get_baseline("other") is None

    rec_break = BreakRecommendation(
        timestamp=ts + timedelta(minutes=20),
        urgency=BreakUrgency.RECOMMENDED,
        should_notify=True,
        recommended_break_sec=120,
        reason_code="prolonged_focus",
        message="Take a brief 2-minute visual and posture break.",
        cooldown_remaining_sec=0.0,
        action_state=BreakAction.ACCEPTED,
        confidence=0.86,
    )
    break_id = repo.save_break_recommendation("sess-1", rec_break)
    assert break_id >= 1
    breaks = repo.get_break_history("sess-1")
    assert breaks == [rec_break]

    repo.save_setting("break_interval_sec", 1200)
    repo.save_setting("theme", "calm")
    repo.save_setting("sound_enabled", False)
    assert repo.get_setting("break_interval_sec") == 1200
    assert repo.get_setting("missing_key", "fallback") == "fallback"
    assert repo.get_all_settings() == {
        "break_interval_sec": 1200,
        "sound_enabled": False,
        "theme": "calm",
    }


def test_delete_individual_session_cascades_and_preserves_other_sessions(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "blinkflow.db"
    repo = SQLiteRepository(DatabaseConfig(db_path=db_path))
    ts = _utc(12, 0)

    for sid in ("sess-a", "sess-b"):
        repo.save_session(
            SessionSummary(
                session_id=sid,
                started_at=ts,
                status=SessionStatus.COMPLETED,
            )
        )
        repo.save_telemetry_summary(
            sid,
            eye_activity=EyeActivity(
                timestamp=ts, status=SensorStatus.ACTIVE, ear_mean=0.28, confidence=0.9
            ),
        )
        repo.save_break_recommendation(
            sid,
            BreakRecommendation(
                timestamp=ts,
                urgency=BreakUrgency.ADVISORY,
                should_notify=True,
                recommended_break_sec=20,
                reason_code="prolonged_focus",
                message="Rest eyes briefly.",
                confidence=0.8,
            ),
        )

    assert repo.delete_session("sess-a") is True
    assert repo.delete_session("sess-a") is False
    assert repo.get_session("sess-a") is None
    assert repo.get_session_telemetry("sess-a") == []
    assert repo.get_break_history("sess-a") == []

    # sess-b remains untouched
    assert repo.get_session("sess-b") is not None
    assert len(repo.get_session_telemetry("sess-b")) == 1
    assert len(repo.get_break_history("sess-b")) == 1


def test_delete_all_data_clears_every_table(tmp_path: Path) -> None:
    db_path = tmp_path / "blinkflow.db"
    repo = SQLiteRepository(DatabaseConfig(db_path=db_path))
    ts = _utc(14, 0)

    repo.save_session(
        SessionSummary(session_id="sess-1", started_at=ts, status=SessionStatus.IDLE)
    )
    repo.save_telemetry_summary(
        "sess-1",
        head_pose=HeadPose(
            timestamp=ts, status=SensorStatus.ACTIVE, pitch_deg=1.0, confidence=0.8
        ),
    )
    repo.save_break_recommendation(
        "sess-1",
        BreakRecommendation(timestamp=ts, urgency=BreakUrgency.NONE),
    )
    repo.save_baseline(
        PersonalBaseline(baseline_id="default", updated_at=ts, sample_count=10)
    )
    repo.save_setting("notifications_muted", True)

    repo.delete_all_data()

    assert repo.get_session_history() == []
    assert repo.get_session_telemetry("sess-1") == []
    assert repo.get_break_history() == []
    assert repo.get_baseline("default") is None
    assert repo.get_all_settings() == {}
    assert repo.is_available() is True


def test_missing_and_corrupted_and_unavailable_database_handling(
    tmp_path: Path,
) -> None:
    missing_path = tmp_path / "does_not_exist.db"
    repo_no_init = SQLiteRepository(
        DatabaseConfig(db_path=missing_path), auto_initialize=False
    )
    assert repo_no_init.is_available() is False
    with pytest.raises(DatabaseUnavailableError, match="does not exist"):
        repo_no_init.get_session_history()
    # Must not create an accidental empty database file
    assert not missing_path.exists()

    # Corrupted database file
    corrupt_path = tmp_path / "corrupt.db"
    corrupt_path.write_bytes(b"NOT A VALID SQLITE DATABASE FILE")
    with pytest.raises(DatabaseCorruptedError, match="corrupted"):
        SQLiteRepository(DatabaseConfig(db_path=corrupt_path))

    # Directory path passed as database file
    dir_path = tmp_path / "a_directory"
    dir_path.mkdir()
    with pytest.raises(DatabaseUnavailableError, match="directory"):
        SQLiteRepository(DatabaseConfig(db_path=dir_path))


def test_invalid_inputs_raise_explicit_errors(tmp_path: Path) -> None:
    repo = SQLiteRepository(DatabaseConfig(db_path=Path(":memory:")))
    ts = _utc(15, 0)

    with pytest.raises(TypeError):
        SQLiteRepository("not-a-config")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        repo.get_session("   ")
    with pytest.raises(ValueError):
        repo.get_session_history(limit=0)
    with pytest.raises(ValueError):
        repo.get_session_history(limit=10, offset=-1)
    with pytest.raises(TypeError):
        repo.save_session("not-a-summary")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="At least one"):
        repo.save_telemetry_summary("sess-1")
    with pytest.raises(TypeError):
        repo.save_setting("k", ["list-not-allowed"])  # type: ignore[arg-type]

    # Foreign key integrity error when saving telemetry for unknown session
    with pytest.raises(StorageIntegrityError):
        repo.save_telemetry_summary(
            "missing-session",
            eye_activity=EyeActivity(timestamp=ts, status=SensorStatus.UNAVAILABLE),
        )

    repo.close()
