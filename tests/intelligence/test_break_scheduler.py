"""Unit tests for ``blinkflow.intelligence.break_scheduler``."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from blinkflow.config import ConfidenceConfig, NotificationConfig
from blinkflow.intelligence import (
    BreakDecisionDetail,
    BreakScheduler,
    NotificationPreferences,
    SchedulerDecisionState,
)
from blinkflow.models import (
    BehaviouralAnalysis,
    BehaviouralState,
    BreakAction,
    BreakRecommendation,
    BreakUrgency,
    SensorStatus,
    TypingActivity,
)


def _make_analysis(
    ts: datetime,
    *,
    state: BehaviouralState = BehaviouralState.TYPICAL,
    score: float | None = 0.15,
    screen_sec: float = 120.0,
    confidence: float = 0.9,
    signals: tuple[str, ...] = ("eye_activity", "head_pose"),
) -> BehaviouralAnalysis:
    return BehaviouralAnalysis(
        timestamp=ts,
        state=state,
        focus_load_score=score,
        continuous_screen_sec=screen_sec,
        contributing_signals=signals if state != BehaviouralState.INSUFFICIENT_DATA else (),
        confidence=confidence,
    )


def _make_typing(
    ts: datetime,
    *,
    consent: bool = True,
    status: SensorStatus = SensorStatus.ACTIVE,
    key_events: int | None = 25,
    pause_sec: float | None = 0.5,
) -> TypingActivity:
    if not consent:
        return TypingActivity(
            timestamp=ts,
            consent_granted=False,
            status=SensorStatus.NO_CONSENT,
            confidence=0.0,
        )
    return TypingActivity(
        timestamp=ts,
        consent_granted=True,
        status=status,
        window_duration_sec=60.0,
        key_events_count=key_events,
        active_typing_sec=10.0 if key_events else 0.0,
        mean_iki_ms=200.0 if key_events and key_events >= 2 else None,
        pause_duration_sec=pause_sec,
        confidence=0.9 if status == SensorStatus.ACTIVE else 0.0,
    )


def test_observe_state_for_typical_behaviour_and_typing_pause_neutrality() -> None:
    start = datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc)
    scheduler = BreakScheduler(NotificationConfig(), ConfidenceConfig())

    # Typing inactivity (long pause) with typical behaviour must NOT assume user is free or suggest break.
    idle_typing = _make_typing(start, key_events=0, pause_sec=90.0)
    detail = scheduler.evaluate_detailed(
        _make_analysis(start, state=BehaviouralState.TYPICAL, score=0.1, screen_sec=180.0),
        now=start,
        typing_activity=idle_typing,
    )

    assert isinstance(detail, BreakDecisionDetail)
    assert isinstance(detail.recommendation, BreakRecommendation)
    assert detail.decision_state == SchedulerDecisionState.OBSERVE
    assert detail.recommendation.urgency == BreakUrgency.NONE
    assert detail.recommendation.should_notify is False
    assert detail.recommendation.recommended_break_sec is None
    assert detail.explanation


def test_insufficient_data_state_under_low_confidence_or_missing_signals() -> None:
    start = datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc)
    scheduler = BreakScheduler(NotificationConfig(), ConfidenceConfig(min_analysis_confidence=0.4))

    low_conf = _make_analysis(
        start, state=BehaviouralState.TYPICAL, score=0.8, confidence=0.25
    )
    detail_low = scheduler.evaluate_detailed(low_conf, now=start)
    assert detail_low.decision_state == SchedulerDecisionState.INSUFFICIENT_DATA
    assert detail_low.recommendation.urgency == BreakUrgency.NONE
    assert detail_low.recommendation.should_notify is False

    insuff = _make_analysis(
        start + timedelta(seconds=2),
        state=BehaviouralState.INSUFFICIENT_DATA,
        score=None,
        confidence=0.0,
    )
    detail_insuff = scheduler.evaluate_detailed(insuff, now=start + timedelta(seconds=2))
    assert detail_insuff.decision_state == SchedulerDecisionState.INSUFFICIENT_DATA
    assert detail_insuff.recommendation.should_notify is False
    assert "insufficient" in detail_insuff.explanation.lower()


def test_suggest_break_on_sustained_deviation_and_prolonged_session() -> None:
    start = datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc)
    prefs = NotificationPreferences(sustained_deviation_sec=10.0)
    notif_cfg = NotificationConfig(
        cooldown_sec=300.0,
        snooze_duration_sec=180.0,
        advisory_break_sec=20,
        recommended_break_sec=120,
        break_interval_sec=1200.0,
    )
    scheduler = BreakScheduler(notif_cfg, ConfidenceConfig(), preferences=prefs)

    # First elevated tick (0s elapsed) observes before confirming sustained deviation.
    d0 = scheduler.evaluate_detailed(
        _make_analysis(start, state=BehaviouralState.LOW_BLINK_TREND, score=0.72, screen_sec=300.0),
        now=start,
    )
    assert d0.decision_state == SchedulerDecisionState.OBSERVE
    assert d0.recommendation.should_notify is False

    # After 12s of sustained deviation (>= 10s), SUGGEST_BREAK triggers.
    t1 = start + timedelta(seconds=12)
    d1 = scheduler.evaluate_detailed(
        _make_analysis(t1, state=BehaviouralState.LOW_BLINK_TREND, score=0.75, screen_sec=312.0),
        now=t1,
    )
    assert d1.decision_state == SchedulerDecisionState.SUGGEST_BREAK
    assert d1.recommendation.urgency == BreakUrgency.RECOMMENDED
    assert d1.recommendation.should_notify is True
    assert d1.recommendation.recommended_break_sec == 120
    assert "sustained" in d1.explanation.lower()

    # Uncertainty-aware softening: borderline confidence (0.45 < 0.55) softens to ADVISORY.
    scheduler.reset()
    scheduler.evaluate(
        _make_analysis(start, state=BehaviouralState.LOW_BLINK_TREND, score=0.7, confidence=0.45),
        now=start,
    )
    soft = scheduler.evaluate_detailed(
        _make_analysis(t1, state=BehaviouralState.LOW_BLINK_TREND, score=0.7, confidence=0.45),
        now=t1,
    )
    assert soft.decision_state == SchedulerDecisionState.SUGGEST_BREAK
    assert soft.recommendation.urgency == BreakUrgency.ADVISORY
    assert soft.recommendation.should_notify is True


def test_defer_notification_during_active_typing_burst_and_muted_preferences() -> None:
    start = datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc)
    prefs = NotificationPreferences(
        notifications_enabled=True,
        defer_during_active_typing=True,
        max_deferral_sec=60.0,
        active_typing_pause_threshold_sec=2.5,
        sustained_deviation_sec=0.0,
    )
    scheduler = BreakScheduler(NotificationConfig(), ConfidenceConfig(), preferences=prefs)

    # User is mid-typing burst (pause_duration_sec=0.4s < 2.5s): notification is deferred.
    burst_typing = _make_typing(start, key_events=20, pause_sec=0.4)
    deferred = scheduler.evaluate_detailed(
        _make_analysis(start, state=BehaviouralState.ELEVATED_FOCUS_LOAD, score=0.75),
        now=start,
        typing_activity=burst_typing,
    )
    assert deferred.decision_state == SchedulerDecisionState.DEFER_NOTIFICATION
    assert deferred.recommendation.should_notify is False
    assert deferred.recommendation.reason_code == "deferred_active_typing"

    # Once typing pauses naturally (pause_duration_sec=3.0s >= 2.5s), deferred suggestion delivers.
    t_pause = start + timedelta(seconds=10)
    paused_typing = _make_typing(t_pause, key_events=20, pause_sec=3.0)
    delivered = scheduler.evaluate_detailed(
        _make_analysis(t_pause, state=BehaviouralState.ELEVATED_FOCUS_LOAD, score=0.75),
        now=t_pause,
        typing_activity=paused_typing,
    )
    assert delivered.decision_state == SchedulerDecisionState.SUGGEST_BREAK
    assert delivered.recommendation.should_notify is True

    # Max deferral bound ensures continuous burst doesn't defer indefinitely.
    scheduler.reset()
    scheduler.evaluate(
        _make_analysis(start, state=BehaviouralState.ELEVATED_FOCUS_LOAD, score=0.75),
        now=start,
        typing_activity=burst_typing,
    )
    t_max = start + timedelta(seconds=65)
    after_max = scheduler.evaluate_detailed(
        _make_analysis(t_max, state=BehaviouralState.ELEVATED_FOCUS_LOAD, score=0.75),
        now=t_max,
        typing_activity=_make_typing(t_max, key_events=40, pause_sec=0.2),
    )
    assert after_max.decision_state == SchedulerDecisionState.SUGGEST_BREAK
    assert after_max.recommendation.should_notify is True

    # User disables notifications completely -> DEFER_NOTIFICATION with should_notify=False.
    scheduler.reset()
    scheduler.update_preferences(
        NotificationPreferences(notifications_enabled=False, sustained_deviation_sec=0.0)
    )
    muted = scheduler.evaluate_detailed(
        _make_analysis(start, state=BehaviouralState.ELEVATED_FOCUS_LOAD, score=0.8),
        now=start,
    )
    assert muted.decision_state == SchedulerDecisionState.DEFER_NOTIFICATION
    assert muted.recommendation.should_notify is False
    assert "disabled" in muted.explanation.lower()


def test_cooldown_snooze_dismissal_acceptance_and_hourly_cap() -> None:
    start = datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc)
    notif_cfg = NotificationConfig(
        cooldown_sec=300.0,
        snooze_duration_sec=120.0,
        advisory_break_sec=20,
        recommended_break_sec=120,
        break_interval_sec=1200.0,
        max_break_prompts_per_hour=2,
    )
    prefs = NotificationPreferences(sustained_deviation_sec=0.0)
    scheduler = BreakScheduler(notif_cfg, ConfidenceConfig(), preferences=prefs)

    # Prompt 1 -> SNOOZED.
    rec1 = scheduler.evaluate(
        _make_analysis(start, state=BehaviouralState.ELEVATED_FOCUS_LOAD, score=0.7),
        now=start,
    )
    assert rec1.should_notify is True

    snoozed = scheduler.record_action(BreakAction.SNOOZED, now=start + timedelta(seconds=2))
    assert snoozed.urgency == BreakUrgency.SNOOZED
    assert snoozed.should_notify is False
    assert snoozed.cooldown_remaining_sec == pytest.approx(120.0)

    during_snooze = scheduler.evaluate_detailed(
        _make_analysis(start + timedelta(seconds=60), state=BehaviouralState.ELEVATED_FOCUS_LOAD, score=0.8),
        now=start + timedelta(seconds=60),
    )
    assert during_snooze.decision_state == SchedulerDecisionState.COOLDOWN
    assert during_snooze.recommendation.should_notify is False

    # After snooze expires -> Prompt 2 -> DISMISSED -> COOLDOWN.
    t_after_snooze = start + timedelta(seconds=130)
    rec2 = scheduler.evaluate_detailed(
        _make_analysis(t_after_snooze, state=BehaviouralState.ELEVATED_FOCUS_LOAD, score=0.8),
        now=t_after_snooze,
    )
    assert rec2.decision_state == SchedulerDecisionState.SUGGEST_BREAK
    assert rec2.recommendation.should_notify is True

    dismissed = scheduler.record_action(BreakAction.DISMISSED, now=t_after_snooze + timedelta(seconds=1))
    assert dismissed.action_state == BreakAction.DISMISSED
    assert dismissed.should_notify is False
    assert dismissed.cooldown_remaining_sec == pytest.approx(300.0)

    # After dismissal cooldown expires, hourly cap (2/hr) prevents 3rd prompt.
    t_after_cd = t_after_snooze + timedelta(seconds=310)
    capped = scheduler.evaluate_detailed(
        _make_analysis(t_after_cd, state=BehaviouralState.ELEVATED_FOCUS_LOAD, score=0.8),
        now=t_after_cd,
    )
    assert capped.decision_state == SchedulerDecisionState.COOLDOWN
    assert capped.recommendation.should_notify is False
    assert capped.recommendation.reason_code == "hourly_prompt_cap"

    # Reset clears hourly cap and tests ACCEPTED -> IN_BREAK -> COMPLETED -> COOLDOWN.
    scheduler.reset()
    scheduler.evaluate(
        _make_analysis(start, state=BehaviouralState.PROLONGED_SESSION, score=0.75, screen_sec=1300.0),
        now=start,
    )
    accepted = scheduler.record_action(BreakAction.ACCEPTED, now=start + timedelta(seconds=5))
    assert accepted.urgency == BreakUrgency.IN_BREAK
    assert accepted.should_notify is False

    mid_break = scheduler.evaluate_detailed(
        _make_analysis(start + timedelta(seconds=30), state=BehaviouralState.TYPICAL, score=0.2),
        now=start + timedelta(seconds=30),
    )
    assert mid_break.decision_state == SchedulerDecisionState.COOLDOWN
    assert mid_break.recommendation.urgency == BreakUrgency.IN_BREAK

    completed = scheduler.record_action(BreakAction.COMPLETED, now=start + timedelta(seconds=125))
    assert completed.action_state == BreakAction.COMPLETED
    assert completed.cooldown_remaining_sec == pytest.approx(300.0)


def test_manual_break_suggestion_and_optional_20_20_20_reminders() -> None:
    start = datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc)
    prefs = NotificationPreferences(
        enable_20_20_20_reminders=True,
        twenty_twenty_twenty_interval_sec=1200.0,
        twenty_twenty_twenty_break_sec=20,
    )
    notif_cfg = NotificationConfig(break_interval_sec=2400.0)
    scheduler = BreakScheduler(notif_cfg, ConfidenceConfig(), preferences=prefs)

    # Optional 20-20-20 reminder triggers at 1200s even with TYPICAL behavioural score.
    t_20 = start + timedelta(seconds=1200)
    detail_20 = scheduler.evaluate_detailed(
        _make_analysis(t_20, state=BehaviouralState.TYPICAL, score=0.1, screen_sec=1200.0),
        now=t_20,
    )
    assert detail_20.decision_state == SchedulerDecisionState.SUGGEST_BREAK
    assert detail_20.recommendation.urgency == BreakUrgency.ADVISORY
    assert detail_20.recommendation.should_notify is True
    assert detail_20.recommendation.recommended_break_sec == 20
    assert detail_20.recommendation.reason_code == "twenty_twenty_twenty_reminder"
    assert "20-20-20" in detail_20.recommendation.message

    # Manual break suggestion works on demand, even if muted or in cooldown.
    scheduler.record_action(BreakAction.DISMISSED, now=t_20 + timedelta(seconds=5))
    scheduler.update_preferences(NotificationPreferences(notifications_enabled=False))
    manual = scheduler.suggest_manual_break(
        now=t_20 + timedelta(seconds=10), recommended_break_sec=30
    )
    assert manual.urgency == BreakUrgency.ADVISORY
    assert manual.should_notify is True
    assert manual.recommended_break_sec == 30
    assert manual.reason_code == "manual_break_suggestion"
    assert scheduler.get_last_decision().is_manual is True


def test_input_validation() -> None:
    with pytest.raises(TypeError):
        BreakScheduler("bad", ConfidenceConfig())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        BreakScheduler(NotificationConfig(), "bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        NotificationPreferences(notifications_enabled="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        NotificationPreferences(advisory_focus_threshold=0.8, elevated_focus_threshold=0.5)

    scheduler = BreakScheduler(NotificationConfig(), ConfidenceConfig())
    ts = datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc)
    analysis = _make_analysis(ts)

    with pytest.raises(TypeError):
        scheduler.evaluate("not-analysis")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="timezone-aware"):
        scheduler.evaluate(analysis, now=datetime(2026, 12, 16, 12, 0, 0))
    with pytest.raises(TypeError):
        scheduler.evaluate(analysis, typing_activity="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        scheduler.evaluate(analysis, session_active_sec=-5.0)
    with pytest.raises(TypeError):
        scheduler.record_action("accepted")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        scheduler.suggest_manual_break(recommended_break_sec=0)
