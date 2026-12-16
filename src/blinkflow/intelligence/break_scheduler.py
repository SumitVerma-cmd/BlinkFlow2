"""Adaptive, user-respecting break scheduling engine for BlinkFlow.

Evaluates ``BehaviouralAnalysis`` outputs alongside optional ``TypingActivity``,
session duration, and user-defined ``NotificationPreferences`` to decide when
a gentle, non-clinical wellness break suggestion is warranted without causing
alert fatigue or assuming typing silence proves user availability.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
import math
import threading

from blinkflow.config import ConfidenceConfig, NotificationConfig
from blinkflow.models import (
    BehaviouralAnalysis,
    BehaviouralState,
    BreakAction,
    BreakRecommendation,
    BreakUrgency,
    SensorStatus,
    TypingActivity,
    utc_now,
)


class SchedulerDecisionState(str, Enum):
    """Explicit high-level decision state of the adaptive break scheduler."""

    OBSERVE = "observe"
    SUGGEST_BREAK = "suggest_break"
    DEFER_NOTIFICATION = "defer_notification"
    INSUFFICIENT_DATA = "insufficient_data"
    COOLDOWN = "cooldown"


def _normalize_utc(value: datetime | None, field_name: str = "now") -> datetime:
    """Validate an optional datetime and normalize it to timezone-aware UTC."""
    if value is None:
        return utc_now()
    if not isinstance(value, datetime):
        raise TypeError(f"{field_name} must be a datetime instance or None.")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware (UTC).")
    if value.tzinfo != timezone.utc:
        return value.astimezone(timezone.utc)
    return value


def _validate_positive_float(value: float, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a real number.")
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{field_name} must be a finite number > 0.")


def _validate_non_negative_float(value: float, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a real number.")
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{field_name} must be a finite number >= 0.")


@dataclass(frozen=True)
class NotificationPreferences:
    """User-configurable break notification and pacing preferences."""

    notifications_enabled: bool = True
    defer_during_active_typing: bool = True
    enable_20_20_20_reminders: bool = False
    twenty_twenty_twenty_interval_sec: float = 1200.0
    twenty_twenty_twenty_break_sec: int = 20
    max_deferral_sec: float = 120.0
    active_typing_pause_threshold_sec: float = 2.5
    sustained_deviation_sec: float = 10.0
    elevated_focus_threshold: float = 0.55
    advisory_focus_threshold: float = 0.45
    prompt_expiry_sec: float = 180.0
    allow_fallback_timer_reminders: bool = True

    def __post_init__(self) -> None:
        for bool_name, bool_val in (
            ("notifications_enabled", self.notifications_enabled),
            ("defer_during_active_typing", self.defer_during_active_typing),
            ("enable_20_20_20_reminders", self.enable_20_20_20_reminders),
            ("allow_fallback_timer_reminders", self.allow_fallback_timer_reminders),
        ):
            if not isinstance(bool_val, bool):
                raise TypeError(f"{bool_name} must be a bool.")

        _validate_positive_float(
            self.twenty_twenty_twenty_interval_sec,
            "twenty_twenty_twenty_interval_sec",
        )
        if (
            isinstance(self.twenty_twenty_twenty_break_sec, bool)
            or not isinstance(self.twenty_twenty_twenty_break_sec, int)
            or self.twenty_twenty_twenty_break_sec <= 0
        ):
            raise ValueError("twenty_twenty_twenty_break_sec must be a positive int.")
        _validate_non_negative_float(self.max_deferral_sec, "max_deferral_sec")
        _validate_non_negative_float(
            self.active_typing_pause_threshold_sec,
            "active_typing_pause_threshold_sec",
        )
        _validate_non_negative_float(
            self.sustained_deviation_sec, "sustained_deviation_sec"
        )
        _validate_non_negative_float(
            self.elevated_focus_threshold, "elevated_focus_threshold"
        )
        _validate_non_negative_float(
            self.advisory_focus_threshold, "advisory_focus_threshold"
        )
        if self.elevated_focus_threshold > 1.0 or self.advisory_focus_threshold > 1.0:
            raise ValueError("Focus thresholds must be <= 1.0.")
        if self.advisory_focus_threshold > self.elevated_focus_threshold:
            raise ValueError(
                "advisory_focus_threshold cannot exceed elevated_focus_threshold."
            )
        _validate_positive_float(self.prompt_expiry_sec, "prompt_expiry_sec")


@dataclass(frozen=True)
class BreakDecisionDetail:
    """Explainable decision wrapper pairing state and explanation with recommendation."""

    decision_state: SchedulerDecisionState
    explanation: str
    recommendation: BreakRecommendation
    is_manual: bool = False


class BreakScheduler:
    """Adaptive break scheduler respecting user preferences, pacing, and uncertainty."""

    def __init__(
        self,
        notification_config: NotificationConfig,
        confidence_config: ConfidenceConfig,
        *,
        preferences: NotificationPreferences | None = None,
    ) -> None:
        """Initialize the break scheduler with validated configuration objects."""
        if not isinstance(notification_config, NotificationConfig):
            raise TypeError(
                "notification_config must be a NotificationConfig instance."
            )
        if not isinstance(confidence_config, ConfidenceConfig):
            raise TypeError("confidence_config must be a ConfidenceConfig instance.")
        if preferences is not None and not isinstance(
            preferences, NotificationPreferences
        ):
            raise TypeError(
                "preferences must be a NotificationPreferences instance or None."
            )

        self._notification_config = notification_config
        self._confidence_config = confidence_config
        self._preferences = preferences or NotificationPreferences()
        self._lock = threading.Lock()

        self._last_eval_ts: datetime | None = None
        self._deviation_duration_sec: float = 0.0
        self._deferral_started_ts: datetime | None = None
        self._snoozed_until: datetime | None = None
        self._cooldown_until: datetime | None = None
        self._in_break_until: datetime | None = None
        self._prompt_timestamps: deque[datetime] = deque()

        self._pending_since: datetime | None = None
        self._last_recommended_break_sec: int = notification_config.advisory_break_sec
        self._last_break_screen_sec: float = 0.0
        self._last_20_20_20_screen_sec: float = 0.0
        self._last_observed_screen_sec: float = 0.0

        self._last_decision: BreakDecisionDetail = BreakDecisionDetail(
            decision_state=SchedulerDecisionState.OBSERVE,
            explanation="Scheduler initialized; observing session activity.",
            recommendation=BreakRecommendation(
                timestamp=utc_now(),
                urgency=BreakUrgency.NONE,
                should_notify=False,
                action_state=BreakAction.PENDING,
                confidence=0.0,
            ),
        )

    def update_preferences(self, preferences: NotificationPreferences) -> None:
        """Update user-defined notification preferences dynamically."""
        if not isinstance(preferences, NotificationPreferences):
            raise TypeError(
                "preferences must be a NotificationPreferences instance."
            )
        with self._lock:
            self._preferences = preferences

    def get_preferences(self) -> NotificationPreferences:
        """Return the active user notification preferences."""
        with self._lock:
            return self._preferences

    def evaluate(
        self,
        analysis: BehaviouralAnalysis,
        now: datetime | None = None,
        *,
        typing_activity: TypingActivity | None = None,
        session_active_sec: float | None = None,
    ) -> BreakRecommendation:
        """Evaluate current behavioural state and return a ``BreakRecommendation``."""
        detail = self.evaluate_detailed(
            analysis,
            now=now,
            typing_activity=typing_activity,
            session_active_sec=session_active_sec,
        )
        return detail.recommendation

    def evaluate_detailed(
        self,
        analysis: BehaviouralAnalysis,
        now: datetime | None = None,
        *,
        typing_activity: TypingActivity | None = None,
        session_active_sec: float | None = None,
    ) -> BreakDecisionDetail:
        """Evaluate break timing and return both recommendation and explanation."""
        if not isinstance(analysis, BehaviouralAnalysis):
            raise TypeError("analysis must be a BehaviouralAnalysis instance.")
        if typing_activity is not None and not isinstance(
            typing_activity, TypingActivity
        ):
            raise TypeError(
                "typing_activity must be a TypingActivity instance or None."
            )
        if session_active_sec is not None:
            _validate_non_negative_float(session_active_sec, "session_active_sec")

        resolved_now = _normalize_utc(
            now if now is not None else analysis.timestamp, "now"
        )

        with self._lock:
            dt_sec = 0.0
            if self._last_eval_ts is not None:
                dt_sec = max(0.0, (resolved_now - self._last_eval_ts).total_seconds())
            self._last_eval_ts = resolved_now

            effective_screen_sec = max(
                analysis.continuous_screen_sec,
                float(session_active_sec) if session_active_sec is not None else 0.0,
            )
            if effective_screen_sec < self._last_observed_screen_sec:
                # Session counter restarted (e.g. after break or new session).
                self._last_break_screen_sec = 0.0
                self._last_20_20_20_screen_sec = 0.0
            self._last_observed_screen_sec = effective_screen_sec

            self._prune_prompt_history_locked(resolved_now)

            # 1. Handle active break completion if elapsed.
            if self._in_break_until is not None:
                if resolved_now < self._in_break_until:
                    remaining = (self._in_break_until - resolved_now).total_seconds()
                    return self._store_decision_locked(
                        SchedulerDecisionState.COOLDOWN,
                        (
                            f"Break is currently in progress ({remaining:.0f}s remaining "
                            "before monitoring resumes)."
                        ),
                        BreakRecommendation(
                            timestamp=resolved_now,
                            urgency=BreakUrgency.IN_BREAK,
                            should_notify=False,
                            recommended_break_sec=self._last_recommended_break_sec,
                            reason_code="in_break",
                            message="Take your time with your current break.",
                            cooldown_remaining_sec=remaining,
                            action_state=BreakAction.ACCEPTED,
                            confidence=analysis.confidence,
                        ),
                    )
                finished_at = self._in_break_until
                self._in_break_until = None
                self._cooldown_until = finished_at + timedelta(
                    seconds=self._notification_config.cooldown_sec
                )

            # 2. Check active snooze window.
            if self._snoozed_until is not None and resolved_now < self._snoozed_until:
                remaining = (self._snoozed_until - resolved_now).total_seconds()
                return self._store_decision_locked(
                    SchedulerDecisionState.COOLDOWN,
                    (
                        f"Break reminder was snoozed by the user ({remaining:.0f}s "
                        "remaining in snooze window)."
                    ),
                    BreakRecommendation(
                        timestamp=resolved_now,
                        urgency=BreakUrgency.SNOOZED,
                        should_notify=False,
                        reason_code="snoozed",
                        message="Break reminder snoozed per your preference.",
                        cooldown_remaining_sec=remaining,
                        action_state=BreakAction.SNOOZED,
                        confidence=analysis.confidence,
                    ),
                )
            self._snoozed_until = None

            # 3. Check post-dismissal/post-break cooldown.
            if self._cooldown_until is not None and resolved_now < self._cooldown_until:
                remaining = (self._cooldown_until - resolved_now).total_seconds()
                return self._store_decision_locked(
                    SchedulerDecisionState.COOLDOWN,
                    (
                        f"Notification cooldown active ({remaining:.0f}s remaining) "
                        "to prevent repeated interruptions."
                    ),
                    BreakRecommendation(
                        timestamp=resolved_now,
                        urgency=BreakUrgency.NONE,
                        should_notify=False,
                        reason_code="cooldown_active",
                        message="Break notifications are in cooldown.",
                        cooldown_remaining_sec=remaining,
                        action_state=BreakAction.PENDING,
                        confidence=analysis.confidence,
                    ),
                )
            self._cooldown_until = None

            # 4. Enforce hourly prompt cap when not already holding an active pending prompt.
            if (
                self._pending_since is None
                and len(self._prompt_timestamps)
                >= self._notification_config.max_break_prompts_per_hour
            ):
                oldest = self._prompt_timestamps[0]
                remaining = max(
                    0.0, (oldest + timedelta(hours=1) - resolved_now).total_seconds()
                )
                return self._store_decision_locked(
                    SchedulerDecisionState.COOLDOWN,
                    (
                        f"Hourly notification cap ({self._notification_config.max_break_prompts_per_hour}/hr) "
                        f"reached; waiting {remaining:.0f}s before next prompt."
                    ),
                    BreakRecommendation(
                        timestamp=resolved_now,
                        urgency=BreakUrgency.NONE,
                        should_notify=False,
                        reason_code="hourly_prompt_cap",
                        message="Paused break notifications to avoid alert fatigue.",
                        cooldown_remaining_sec=remaining,
                        action_state=BreakAction.PENDING,
                        confidence=analysis.confidence,
                    ),
                )

            # 5. Expire stale unanswered pending prompt cleanly into cooldown.
            if self._pending_since is not None:
                pending_age = (resolved_now - self._pending_since).total_seconds()
                if pending_age >= self._preferences.prompt_expiry_sec:
                    self._pending_since = None
                    self._cooldown_until = resolved_now + timedelta(
                        seconds=self._notification_config.cooldown_sec
                    )
                    return self._store_decision_locked(
                        SchedulerDecisionState.COOLDOWN,
                        (
                            "Previous break suggestion expired without interaction; "
                            "entering cooldown."
                        ),
                        BreakRecommendation(
                            timestamp=resolved_now,
                            urgency=BreakUrgency.NONE,
                            should_notify=False,
                            reason_code="prompt_expired",
                            message="Previous break reminder expired.",
                            cooldown_remaining_sec=self._notification_config.cooldown_sec,
                            action_state=BreakAction.EXPIRED,
                            confidence=analysis.confidence,
                        ),
                    )

            # 6. Optional conventional 20-20-20 timer check (if explicitly enabled by user).
            twenty_due = (
                self._preferences.enable_20_20_20_reminders
                and (effective_screen_sec - self._last_20_20_20_screen_sec)
                >= self._preferences.twenty_twenty_twenty_interval_sec
            )

            # 7. Check data sufficiency & uncertainty threshold.
            has_sufficient_data = (
                analysis.state != BehaviouralState.INSUFFICIENT_DATA
                and analysis.confidence
                >= self._confidence_config.min_analysis_confidence
            )

            if not has_sufficient_data:
                self._deviation_duration_sec = 0.0
                self._deferral_started_ts = None
                if twenty_due and self._preferences.allow_fallback_timer_reminders:
                    return self._emit_or_defer_locked(
                        now=resolved_now,
                        urgency=BreakUrgency.ADVISORY,
                        break_sec=self._preferences.twenty_twenty_twenty_break_sec,
                        reason_code="twenty_twenty_twenty_reminder",
                        message=(
                            "20-20-20 reminder: consider looking about 20 feet away "
                            "for 20 seconds."
                        ),
                        rationale=(
                            "Optional 20-20-20 timer interval elapsed while sensor "
                            "confidence was limited."
                        ),
                        confidence=max(analysis.confidence, 0.5),
                        typing_activity=typing_activity,
                        screen_sec=effective_screen_sec,
                        is_20_20_20=True,
                    )

                return self._store_decision_locked(
                    SchedulerDecisionState.INSUFFICIENT_DATA,
                    (
                        f"Insufficient reliable behavioural data (state={analysis.state.value}, "
                        f"confidence={analysis.confidence:.2f} < "
                        f"{self._confidence_config.min_analysis_confidence:.2f})."
                    ),
                    BreakRecommendation(
                        timestamp=resolved_now,
                        urgency=BreakUrgency.NONE,
                        should_notify=False,
                        reason_code="insufficient_data",
                        message="Insufficient reliable data to evaluate break timing.",
                        cooldown_remaining_sec=0.0,
                        action_state=BreakAction.PENDING,
                        confidence=analysis.confidence,
                    ),
                )

            # 8. Track sustained behavioural deviation duration.
            score = (
                analysis.focus_load_score
                if analysis.focus_load_score is not None
                else 0.0
            )
            is_deviating = (
                analysis.state
                in (
                    BehaviouralState.ELEVATED_FOCUS_LOAD,
                    BehaviouralState.LOW_BLINK_TREND,
                    BehaviouralState.POSTURE_DRIFT,
                    BehaviouralState.PROLONGED_SESSION,
                )
                or score >= self._preferences.advisory_focus_threshold
            )
            if is_deviating:
                self._deviation_duration_sec += dt_sec
            else:
                self._deviation_duration_sec = max(
                    0.0, self._deviation_duration_sec - dt_sec
                )

            # 9. Determine whether any break trigger condition is satisfied.
            session_due = (
                effective_screen_sec - self._last_break_screen_sec
                >= self._notification_config.break_interval_sec
            )
            sustained_ready = (
                self._deviation_duration_sec
                >= self._preferences.sustained_deviation_sec
            )
            strong_deviation = (
                sustained_ready
                and (
                    score >= self._preferences.elevated_focus_threshold
                    or analysis.state
                    in (
                        BehaviouralState.ELEVATED_FOCUS_LOAD,
                        BehaviouralState.LOW_BLINK_TREND,
                        BehaviouralState.POSTURE_DRIFT,
                    )
                )
            )
            mild_deviation = (
                sustained_ready
                and score >= self._preferences.advisory_focus_threshold
            )

            if session_due:
                return self._emit_or_defer_locked(
                    now=resolved_now,
                    urgency=BreakUrgency.RECOMMENDED,
                    break_sec=self._notification_config.recommended_break_sec,
                    reason_code="prolonged_screen_session",
                    message=(
                        f"You have been on-screen continuously for "
                        f"{effective_screen_sec / 60.0:.0f} minutes. A short break "
                        "may help refresh focus and posture."
                    ),
                    rationale=(
                        f"Continuous screen time ({effective_screen_sec:.0f}s) reached "
                        f"configured break interval ({self._notification_config.break_interval_sec:.0f}s)."
                    ),
                    confidence=analysis.confidence,
                    typing_activity=typing_activity,
                    screen_sec=effective_screen_sec,
                )

            if strong_deviation:
                signals_text = (
                    ", ".join(analysis.contributing_signals)
                    if analysis.contributing_signals
                    else analysis.state.value
                )
                return self._emit_or_defer_locked(
                    now=resolved_now,
                    urgency=BreakUrgency.RECOMMENDED,
                    break_sec=self._notification_config.recommended_break_sec,
                    reason_code=f"sustained_{analysis.state.value}",
                    message=(
                        "Sustained shifts in screen-use patterns were observed "
                        f"({signals_text}). Consider taking a brief wellness break."
                    ),
                    rationale=(
                        f"Sustained behavioural deviation ({analysis.state.value}, "
                        f"score={score:.2f}) persisted for "
                        f"{self._deviation_duration_sec:.1f}s across {signals_text}."
                    ),
                    confidence=analysis.confidence,
                    typing_activity=typing_activity,
                    screen_sec=effective_screen_sec,
                )

            if twenty_due:
                return self._emit_or_defer_locked(
                    now=resolved_now,
                    urgency=BreakUrgency.ADVISORY,
                    break_sec=self._preferences.twenty_twenty_twenty_break_sec,
                    reason_code="twenty_twenty_twenty_reminder",
                    message=(
                        "20-20-20 reminder: consider looking about 20 feet away "
                        "for 20 seconds."
                    ),
                    rationale=(
                        f"User-enabled 20-20-20 interval "
                        f"({self._preferences.twenty_twenty_twenty_interval_sec:.0f}s) elapsed."
                    ),
                    confidence=analysis.confidence,
                    typing_activity=typing_activity,
                    screen_sec=effective_screen_sec,
                    is_20_20_20=True,
                )

            if mild_deviation:
                return self._emit_or_defer_locked(
                    now=resolved_now,
                    urgency=BreakUrgency.ADVISORY,
                    break_sec=self._notification_config.advisory_break_sec,
                    reason_code="mild_behavioural_shift",
                    message=(
                        "A mild shift from your usual screen-use pattern was "
                        "observed. A brief 20-second pause may feel helpful."
                    ),
                    rationale=(
                        f"Mild behavioural change (score={score:.2f}) sustained for "
                        f"{self._deviation_duration_sec:.1f}s."
                    ),
                    confidence=analysis.confidence,
                    typing_activity=typing_activity,
                    screen_sec=effective_screen_sec,
                )

            # 10. Default OBSERVE state.
            self._deferral_started_ts = None
            self._pending_since = None
            return self._store_decision_locked(
                SchedulerDecisionState.OBSERVE,
                (
                    f"Observing screen use (state={analysis.state.value}, "
                    f"score={score:.2f}, confidence={analysis.confidence:.2f}); "
                    "no break threshold reached."
                ),
                BreakRecommendation(
                    timestamp=resolved_now,
                    urgency=BreakUrgency.NONE,
                    should_notify=False,
                    reason_code="observing",
                    message="Screen-use patterns remain comfortable; continuing observation.",
                    cooldown_remaining_sec=0.0,
                    action_state=BreakAction.PENDING,
                    confidence=analysis.confidence,
                ),
            )

    def suggest_manual_break(
        self,
        now: datetime | None = None,
        *,
        recommended_break_sec: int | None = None,
    ) -> BreakRecommendation:
        """Generate an on-demand manual break suggestion when requested by the user."""
        resolved_now = _normalize_utc(now, "now")
        duration_sec = (
            recommended_break_sec
            if recommended_break_sec is not None
            else self._notification_config.advisory_break_sec
        )
        if (
            isinstance(duration_sec, bool)
            or not isinstance(duration_sec, int)
            or duration_sec <= 0
        ):
            raise ValueError("recommended_break_sec must be a positive integer.")

        with self._lock:
            self._last_recommended_break_sec = duration_sec
            self._pending_since = resolved_now
            rec = BreakRecommendation(
                timestamp=resolved_now,
                urgency=BreakUrgency.ADVISORY,
                should_notify=True,
                recommended_break_sec=duration_sec,
                reason_code="manual_break_suggestion",
                message=(
                    f"Manual break suggested: consider stepping back or looking "
                    f"away from the screen for {duration_sec} seconds."
                ),
                cooldown_remaining_sec=0.0,
                action_state=BreakAction.PENDING,
                confidence=1.0,
            )
            self._last_decision = BreakDecisionDetail(
                decision_state=SchedulerDecisionState.SUGGEST_BREAK,
                explanation=(
                    f"Manual break suggestion requested by user ({duration_sec}s)."
                ),
                recommendation=rec,
                is_manual=True,
            )
            return rec

    def record_action(
        self, action: BreakAction, now: datetime | None = None
    ) -> BreakRecommendation:
        """Record user interaction with a break suggestion and update pacing timers."""
        if not isinstance(action, BreakAction):
            raise TypeError("action must be a BreakAction enum.")
        resolved_now = _normalize_utc(now, "now")

        with self._lock:
            self._deferral_started_ts = None
            self._pending_since = None

            if action == BreakAction.ACCEPTED:
                break_sec = self._last_recommended_break_sec
                self._in_break_until = resolved_now + timedelta(seconds=break_sec)
                self._snoozed_until = None
                self._cooldown_until = None
                self._deviation_duration_sec = 0.0
                self._last_break_screen_sec = self._last_observed_screen_sec
                self._last_20_20_20_screen_sec = self._last_observed_screen_sec
                detail = self._store_decision_locked(
                    SchedulerDecisionState.COOLDOWN,
                    f"User accepted break ({break_sec}s).",
                    BreakRecommendation(
                        timestamp=resolved_now,
                        urgency=BreakUrgency.IN_BREAK,
                        should_notify=False,
                        recommended_break_sec=break_sec,
                        reason_code="break_accepted",
                        message="Break started; enjoy your rest.",
                        cooldown_remaining_sec=float(break_sec),
                        action_state=BreakAction.ACCEPTED,
                        confidence=1.0,
                    ),
                )
                return detail.recommendation

            if action == BreakAction.SNOOZED:
                snooze_sec = self._notification_config.snooze_duration_sec
                self._snoozed_until = resolved_now + timedelta(seconds=snooze_sec)
                self._in_break_until = None
                self._cooldown_until = None
                detail = self._store_decision_locked(
                    SchedulerDecisionState.COOLDOWN,
                    f"User snoozed break reminder for {snooze_sec:.0f}s.",
                    BreakRecommendation(
                        timestamp=resolved_now,
                        urgency=BreakUrgency.SNOOZED,
                        should_notify=False,
                        reason_code="break_snoozed",
                        message="Break reminder snoozed.",
                        cooldown_remaining_sec=snooze_sec,
                        action_state=BreakAction.SNOOZED,
                        confidence=1.0,
                    ),
                )
                return detail.recommendation

            if action in (
                BreakAction.DISMISSED,
                BreakAction.COMPLETED,
                BreakAction.EXPIRED,
            ):
                cooldown_sec = self._notification_config.cooldown_sec
                self._in_break_until = None
                self._snoozed_until = None
                self._cooldown_until = resolved_now + timedelta(seconds=cooldown_sec)
                self._deviation_duration_sec = 0.0
                self._last_break_screen_sec = self._last_observed_screen_sec
                self._last_20_20_20_screen_sec = self._last_observed_screen_sec
                detail = self._store_decision_locked(
                    SchedulerDecisionState.COOLDOWN,
                    f"Break {action.value}; cooldown active for {cooldown_sec:.0f}s.",
                    BreakRecommendation(
                        timestamp=resolved_now,
                        urgency=BreakUrgency.NONE,
                        should_notify=False,
                        reason_code=f"break_{action.value}",
                        message=f"Break {action.value}; resuming quiet observation.",
                        cooldown_remaining_sec=cooldown_sec,
                        action_state=action,
                        confidence=1.0,
                    ),
                )
                return detail.recommendation

            # BreakAction.PENDING
            return self._last_decision.recommendation

    def get_last_decision(self) -> BreakDecisionDetail:
        """Return the latest ``BreakDecisionDetail`` including state and rationale."""
        with self._lock:
            return self._last_decision

    def reset(self) -> None:
        """Clear session break timers, cooldowns, and deviation accumulators."""
        with self._lock:
            self._last_eval_ts = None
            self._deviation_duration_sec = 0.0
            self._deferral_started_ts = None
            self._snoozed_until = None
            self._cooldown_until = None
            self._in_break_until = None
            self._prompt_timestamps.clear()
            self._pending_since = None
            self._last_recommended_break_sec = (
                self._notification_config.advisory_break_sec
            )
            self._last_break_screen_sec = 0.0
            self._last_20_20_20_screen_sec = 0.0
            self._last_observed_screen_sec = 0.0
            self._last_decision = BreakDecisionDetail(
                decision_state=SchedulerDecisionState.OBSERVE,
                explanation="Scheduler reset; observing session activity.",
                recommendation=BreakRecommendation(
                    timestamp=utc_now(),
                    urgency=BreakUrgency.NONE,
                    should_notify=False,
                    action_state=BreakAction.PENDING,
                    confidence=0.0,
                ),
            )

    def _emit_or_defer_locked(
        self,
        *,
        now: datetime,
        urgency: BreakUrgency,
        break_sec: int,
        reason_code: str,
        message: str,
        rationale: str,
        confidence: float,
        typing_activity: TypingActivity | None,
        screen_sec: float,
        is_20_20_20: bool = False,
    ) -> BreakDecisionDetail:
        """Decide between SUGGEST_BREAK and DEFER_NOTIFICATION based on preferences and typing context."""
        # User explicitly disabled proactive notification popups.
        if not self._preferences.notifications_enabled:
            self._pending_since = None
            return self._store_decision_locked(
                SchedulerDecisionState.DEFER_NOTIFICATION,
                (
                    f"{rationale} Notification delivery is disabled by user "
                    "notification preferences."
                ),
                BreakRecommendation(
                    timestamp=now,
                    urgency=urgency,
                    should_notify=False,
                    recommended_break_sec=break_sec,
                    reason_code=f"{reason_code}_muted",
                    message=message,
                    cooldown_remaining_sec=0.0,
                    action_state=BreakAction.PENDING,
                    confidence=confidence,
                ),
            )

        # Defer briefly if user is actively in a live typing burst (consent-gated).
        # Note: typing pauses are NOT assumed to indicate user availability.
        if (
            self._preferences.defer_during_active_typing
            and self._is_actively_typing_burst(typing_activity)
        ):
            if self._deferral_started_ts is None:
                self._deferral_started_ts = now
            deferred_for = (now - self._deferral_started_ts).total_seconds()
            if deferred_for < self._preferences.max_deferral_sec:
                return self._store_decision_locked(
                    SchedulerDecisionState.DEFER_NOTIFICATION,
                    (
                        f"{rationale} Deferring notification during active typing "
                        f"burst ({deferred_for:.0f}s / "
                        f"{self._preferences.max_deferral_sec:.0f}s max deferral)."
                    ),
                    BreakRecommendation(
                        timestamp=now,
                        urgency=urgency,
                        should_notify=False,
                        recommended_break_sec=break_sec,
                        reason_code="deferred_active_typing",
                        message=(
                            "A gentle break suggestion is queued and deferred while "
                            "active typing is underway."
                        ),
                        cooldown_remaining_sec=0.0,
                        action_state=BreakAction.PENDING,
                        confidence=confidence,
                    ),
                )

        # Uncertainty-aware softening: if confidence is moderate (<0.55) and not a
        # timer-driven trigger, keep urgency as gentle ADVISORY rather than RECOMMENDED.
        resolved_urgency = urgency
        if (
            confidence < 0.55
            and not is_20_20_20
            and reason_code != "prolonged_screen_session"
        ):
            resolved_urgency = BreakUrgency.ADVISORY

        self._deferral_started_ts = None
        self._last_recommended_break_sec = break_sec
        if self._pending_since is None:
            self._pending_since = now
            self._prompt_timestamps.append(now)
        if is_20_20_20:
            self._last_20_20_20_screen_sec = screen_sec

        return self._store_decision_locked(
            SchedulerDecisionState.SUGGEST_BREAK,
            rationale,
            BreakRecommendation(
                timestamp=now,
                urgency=resolved_urgency,
                should_notify=True,
                recommended_break_sec=break_sec,
                reason_code=reason_code,
                message=message,
                cooldown_remaining_sec=0.0,
                action_state=BreakAction.PENDING,
                confidence=confidence,
            ),
        )

    def _is_actively_typing_burst(
        self, typing_activity: TypingActivity | None
    ) -> bool:
        """Return True only when consented, active typing indicates an ongoing burst."""
        if (
            typing_activity is None
            or not typing_activity.consent_granted
            or typing_activity.status != SensorStatus.ACTIVE
        ):
            return False
        if (
            typing_activity.key_events_count is None
            or typing_activity.key_events_count <= 0
            or typing_activity.pause_duration_sec is None
        ):
            return False
        return (
            typing_activity.pause_duration_sec
            < self._preferences.active_typing_pause_threshold_sec
        )

    def _prune_prompt_history_locked(self, now: datetime) -> None:
        cutoff = now - timedelta(hours=1)
        while self._prompt_timestamps and self._prompt_timestamps[0] <= cutoff:
            self._prompt_timestamps.popleft()

    def _store_decision_locked(
        self,
        state: SchedulerDecisionState,
        explanation: str,
        recommendation: BreakRecommendation,
    ) -> BreakDecisionDetail:
        detail = BreakDecisionDetail(
            decision_state=state,
            explanation=explanation,
            recommendation=recommendation,
        )
        self._last_decision = detail
        return detail


__all__ = [
    "BreakDecisionDetail",
    "BreakScheduler",
    "NotificationPreferences",
    "SchedulerDecisionState",
]
