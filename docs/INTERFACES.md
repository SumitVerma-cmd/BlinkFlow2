# BlinkFlow Official Communication Contracts & Interfaces

This document is the authoritative communication contract shared across **Person 1 (Vision)**, **Person 2 (Behaviour & Intelligence)**, and **Person 3 (Application & Integration)**.

---

## 1. Status Legend & Contract Governance

### Implementation Status Labels
Every interface in this document is explicitly labeled with one of two statuses:
- **`IMPLEMENTED`** — Exists and is verified in the repository today (`src/blinkflow/models.py`, `src/blinkflow/config.py`).
- **`PLANNED`** — Agreed target contract not yet implemented in source files; developers must implement to these exact signatures.

### Change Control Rule
- **Contract Owner:** Person 3 (Application and Integration Engineer).
- **Mandatory Approval:** **Before changing any shared model in `src/blinkflow/models.py`, configuration schema in `src/blinkflow/config.py`, or cross-subsystem interface in this document, explicit review and approval from Person 3 is required.**
- **Non-Negotiable Invariants:**
  - All timestamps (`datetime`) must be **timezone-aware UTC** (`timezone.utc`).
  - Unavailable measurements must be **`None`**, never `0` or `0.0`.
  - Floating-point values must be finite (`math.isfinite`; no `NaN` or `inf`).
  - Confidence fields are explicit floats in `[0.0, 1.0]`.
  - Missing measurements or unavailable hardware must degrade gracefully into `SensorStatus` / `None` rather than crashing callers.

---

## 2. Shared Data Models & Configuration (`IMPLEMENTED`)

### 2.1 Shared Models (`src/blinkflow/models.py`) — `IMPLEMENTED`

All 8 dataclasses are `@dataclass(frozen=True)` with `__post_init__` validation and zero hardware, Streamlit, Plotly, or SQLite dependencies.

#### Enums (`IMPLEMENTED`)
- `SensorStatus(str, Enum)`: `ACTIVE`, `PAUSED`, `DISABLED`, `NO_CONSENT`, `FACE_NOT_DETECTED`, `OCCLUDED`, `UNAVAILABLE`, `PERMISSION_DENIED`, `DEVICE_BUSY`, `ERROR`
- `CalibrationStatus(str, Enum)`: `UNINITIALIZED`, `CALIBRATING`, `CALIBRATED`, `STALE`
- `BehaviouralState(str, Enum)`: `INSUFFICIENT_DATA`, `TYPICAL`, `ELEVATED_FOCUS_LOAD`, `LOW_BLINK_TREND`, `POSTURE_DRIFT`, `PROLONGED_SESSION`
- `BreakUrgency(str, Enum)`: `NONE`, `ADVISORY`, `RECOMMENDED`, `SNOOZED`, `IN_BREAK`
- `BreakAction(str, Enum)`: `PENDING`, `ACCEPTED`, `SNOOZED`, `DISMISSED`, `COMPLETED`, `EXPIRED`
- `SessionStatus(str, Enum)`: `IDLE`, `STARTING`, `RUNNING`, `DEGRADED`, `PAUSED`, `STOPPING`, `COMPLETED`, `ERROR`

#### Helper Function (`IMPLEMENTED`)
- `utc_now() -> datetime`: Returns `datetime.now(timezone.utc)`.

#### Dataclasses (`IMPLEMENTED`)

1. **`EyeActivity`**
   - `timestamp: datetime` (UTC-aware)
   - `status: SensorStatus = SensorStatus.UNAVAILABLE`
   - `ear_left: float | None = None` (`[0.0, 1.0]`)
   - `ear_right: float | None = None` (`[0.0, 1.0]`)
   - `ear_mean: float | None = None` (`[0.0, 1.0]`)
   - `blink_detected: bool | None = None`
   - `blink_count: int | None = None` (`>= 0`)
   - `blink_rate_per_min: float | None = None` (`>= 0.0`)
   - `mean_blink_duration_ms: float | None = None` (`>= 0.0`)
   - `perclos: float | None = None` (`[0.0, 1.0]`)
   - `confidence: float = 0.0` (`[0.0, 1.0]`)

2. **`HeadPose`** *(approximate head orientation only; not neck fatigue)*
   - `timestamp: datetime` (UTC-aware)
   - `status: SensorStatus = SensorStatus.UNAVAILABLE`
   - `pitch_deg: float | None = None` (`[-180.0, 180.0]`)
   - `yaw_deg: float | None = None` (`[-180.0, 180.0]`)
   - `roll_deg: float | None = None` (`[-180.0, 180.0]`)
   - `posture_deviation_deg: float | None = None` (`[0.0, 180.0]`)
   - `confidence: float = 0.0` (`[0.0, 1.0]`)

3. **`TypingActivity`** *(timing-only aggregates; never characters; inactivity never proves availability)*
   - `timestamp: datetime` (UTC-aware)
   - `consent_granted: bool = False` *(if `False`, all numeric fields must be `None` and `confidence == 0.0`)*
   - `status: SensorStatus = SensorStatus.NO_CONSENT`
   - `window_duration_sec: float | None = None` (`> 0.0`)
   - `key_events_count: int | None = None` (`>= 0`)
   - `active_typing_sec: float | None = None` (`>= 0.0`, `<= window_duration_sec`)
   - `mean_iki_ms: float | None = None` (`>= 0.0`)
   - `iki_std_ms: float | None = None` (`>= 0.0`)
   - `typing_rate_keys_per_min: float | None = None` (`>= 0.0`)
   - `pause_duration_sec: float | None = None` (`>= 0.0`)
   - `confidence: float = 0.0` (`[0.0, 1.0]`)

4. **`SensorSnapshot`**
   - `timestamp: datetime` (UTC-aware)
   - `eye_activity: EyeActivity | None = None`
   - `head_pose: HeadPose | None = None`
   - `typing_activity: TypingActivity | None = None`
   - `camera_status: SensorStatus = SensorStatus.UNAVAILABLE`
   - `typing_status: SensorStatus = SensorStatus.NO_CONSENT`
   - `confidence: float = 0.0` (`[0.0, 1.0]`)

5. **`PersonalBaseline`**
   - `baseline_id: str` (non-empty)
   - `updated_at: datetime` (UTC-aware)
   - `status: CalibrationStatus = CalibrationStatus.UNINITIALIZED`
   - `sample_count: int = 0` (`>= 0`)
   - `baseline_blink_rate_per_min: float | None = None` (`>= 0.0`)
   - `baseline_ear: float | None = None` (`[0.0, 1.0]`)
   - `baseline_head_pitch_deg: float | None = None` (`[-180.0, 180.0]`)
   - `baseline_head_yaw_deg: float | None = None` (`[-180.0, 180.0]`)
   - `baseline_head_roll_deg: float | None = None` (`[-180.0, 180.0]`)
   - `baseline_iki_ms: float | None = None` (`>= 0.0`)
   - `confidence: float = 0.0` (`[0.0, 1.0]`)

6. **`BehaviouralAnalysis`** *(non-diagnostic wellness assessment)*
   - `timestamp: datetime` (UTC-aware)
   - `state: BehaviouralState = BehaviouralState.INSUFFICIENT_DATA`
   - `focus_load_score: float | None = None` (`[0.0, 1.0]`)
   - `blink_rate_ratio: float | None = None` (`>= 0.0`)
   - `posture_drift_deg: float | None = None` (`[0.0, 180.0]`)
   - `typing_cadence_ratio: float | None = None` (`>= 0.0`)
   - `continuous_screen_sec: float = 0.0` (`>= 0.0`)
   - `contributing_signals: tuple[str, ...] = ()` (non-empty strings)
   - `confidence: float = 0.0` (`[0.0, 1.0]`)

7. **`BreakRecommendation`**
   - `timestamp: datetime` (UTC-aware)
   - `urgency: BreakUrgency = BreakUrgency.NONE`
   - `should_notify: bool = False` *(must be `False` when `urgency == BreakUrgency.NONE`)*
   - `recommended_break_sec: int | None = None` (`> 0`)
   - `reason_code: str | None = None` (non-empty if set)
   - `message: str | None = None` (non-empty if set; supportive, non-clinical)
   - `cooldown_remaining_sec: float = 0.0` (`>= 0.0`)
   - `action_state: BreakAction = BreakAction.PENDING`
   - `confidence: float = 0.0` (`[0.0, 1.0]`)

8. **`SessionSummary`**
   - `session_id: str` (non-empty)
   - `started_at: datetime` (UTC-aware)
   - `ended_at: datetime | None = None` (UTC-aware, `>= started_at`)
   - `status: SessionStatus = SessionStatus.IDLE`
   - `camera_enabled: bool = False`
   - `typing_consent_enabled: bool = False`
   - `total_duration_sec: float = 0.0` (`>= 0.0`)
   - `active_monitoring_sec: float = 0.0` (`>= 0.0`, `<= total_duration_sec`)
   - `mean_blink_rate_per_min: float | None = None` (`>= 0.0`)
   - `mean_ear: float | None = None` (`[0.0, 1.0]`)
   - `mean_posture_deviation_deg: float | None = None` (`[0.0, 180.0]`)
   - `mean_iki_ms: float | None = None` (`>= 0.0`)
   - `breaks_suggested: int = 0` (`>= 0`)
   - `breaks_accepted: int = 0` (`>= 0`)
   - `breaks_snoozed: int = 0` (`>= 0`)
   - `breaks_dismissed: int = 0` (`>= 0`)
   - `confidence: float = 0.0` (`[0.0, 1.0]`)

### 2.2 Shared Configuration (`src/blinkflow/config.py`) — `IMPLEMENTED`

- `WebcamConfig`, `VisionProcessingConfig`, `CalibrationConfig`, `ConfidenceConfig`, `AnalysisWindowConfig`, `NotificationConfig`, `DatabaseConfig`, `PrivacyConfig`, `BlinkFlowConfig`, and `default_config() -> BlinkFlowConfig`.
- `PrivacyConfig` enforces `keyboard_monitoring_default_enabled=False`, `require_explicit_typing_consent=True`, `in_memory_frames_only=True`, `allow_frame_disk_storage=False`, `allow_external_network_transmission=False`, and `store_typed_characters=False`.

---

## 3. Vision Subsystem Interfaces (Person 1) — `PLANNED`

Owner: **Person 1** (`src/blinkflow/vision/`). `ApplicationController` interacts exclusively with `VisionAdapter`; internal Vision classes are documented below so Person 1 modules compose cleanly.

### 3.1 `VisionAdapter` (`src/blinkflow/vision/adapter.py`) — `PLANNED`

Primary facade consumed by `ApplicationController`.

| Method | Signature | Returns | Exceptions |
| :--- | :--- | :--- | :--- |
| `__init__` | `(self, config: BlinkFlowConfig) -> None` | `None` | `TypeError` if `config` is not `BlinkFlowConfig`. |
| `start` | `(self) -> SensorStatus` | `SensorStatus` (`ACTIVE`, `UNAVAILABLE`, `PERMISSION_DENIED`, `DEVICE_BUSY`, or `ERROR`). | Must not raise on missing camera or missing `.task` file; returns failure `SensorStatus`. |
| `poll` | `(self) -> tuple[EyeActivity, HeadPose, SensorStatus]` | Latest `(EyeActivity, HeadPose, SensorStatus)` with UTC `timestamp`. Unavailable metrics are `None`. | Must not raise on dropped frames or occluded faces; catches unexpected runtime errors and returns `(unavailable EyeActivity, unavailable HeadPose, SensorStatus.ERROR)`. |
| `get_status` | `(self) -> SensorStatus` | Current `SensorStatus` of the vision pipeline. | None. |
| `stop` | `(self) -> None` | `None` | None (catches and logs cleanup issues safely). |

- **Threading Requirements:** Owned and called exclusively by the Vision worker thread inside `ApplicationController` (`start()`, `poll()`, `stop()` on the same thread/serialized lifecycle). `get_status()` must be thread-safe (`threading.Lock`) for status inspection.
- **Startup & Shutdown Behaviour:**
  - `start()` initializes `WebcamCapture` and `FaceTracker`, resets `EyeAnalyzer` state, and returns `SensorStatus.ACTIVE` only when both hardware capture and MediaPipe model initialization succeed.
  - `poll()` processes a single frame strictly in memory and drops all image/frame references before returning.
  - `stop()` is idempotent, releases `cv2.VideoCapture`, closes `FaceLandmarker`, and sets status to `SensorStatus.DISABLED`.

### 3.2 `WebcamCapture` (`src/blinkflow/vision/webcam.py`) — `PLANNED`

| Method | Signature | Returns | Exceptions |
| :--- | :--- | :--- | :--- |
| `__init__` | `(self, config: WebcamConfig) -> None` | `None` | `TypeError` if invalid config type. |
| `open` | `(self) -> SensorStatus` | `SensorStatus.ACTIVE`, `UNAVAILABLE`, `PERMISSION_DENIED`, `DEVICE_BUSY`, or `ERROR`. | Does not raise on hardware/OS errors; maps to `SensorStatus`. |
| `read_frame` | `(self) -> tuple[Any \| None, SensorStatus]` | `(rgb_frame_ndarray_or_None, SensorStatus)`. Returns `None` frame on read failure or closed device. | Does not raise on dropped frames. |
| `is_open` | `(self) -> bool` | `True` if device handle is open and ready. | None. |
| `get_status` | `(self) -> SensorStatus` | Current capture `SensorStatus`. | None. |
| `release` | `(self) -> None` | `None` | None. |

- **Threading Requirements:** Not required to be multi-writer thread-safe; accessed sequentially by Vision worker thread (`get_status()` thread-safe).
- **Startup & Shutdown Behaviour:** `open()` configures width, height, and capture FPS via OpenCV without writing files. `release()` is idempotent and releases `cv2.VideoCapture` deterministically.

### 3.3 `FaceTracker` (`src/blinkflow/vision/face_tracker.py`) — `PLANNED`

Internal vision support dataclass (`PLANNED` in `face_tracker.py`):
- `FaceTrackingOutput(timestamp: datetime, status: SensorStatus, left_eye_landmarks: tuple[tuple[float, float], ...] | None, right_eye_landmarks: tuple[tuple[float, float], ...] | None, head_pose: HeadPose, confidence: float)`

| Method | Signature | Returns | Exceptions |
| :--- | :--- | :--- | :--- |
| `__init__` | `(self, model_path: Path) -> None` | `None` | `TypeError` if `model_path` is not `Path`. |
| `initialize` | `(self) -> SensorStatus` | `SensorStatus.ACTIVE`, `UNAVAILABLE` (missing asset), or `ERROR`. | Does not raise on missing/corrupt `.task` file; returns status. |
| `process_frame` | `(self, frame_rgb: Any, timestamp: datetime) -> FaceTrackingOutput` | `FaceTrackingOutput` with UTC `timestamp`, eye landmark tuples (`None` if no face), and `HeadPose`. | `ValueError` if `timestamp` is naive. Hardware/inference exceptions are caught and mapped to `SensorStatus.ERROR`. |
| `close` | `(self) -> None` | `None` | None. |

- **Threading Requirements:** Single-owner sequential invocation from Vision worker thread (MediaPipe `FaceLandmarker` in `IMAGE` or `VIDEO` mode with monotonic timestamps).
- **Startup & Shutdown Behaviour:** `initialize()` validates local `.task` model path under `assets/` before instantiating `FaceLandmarker`. `close()` is idempotent and closes the MediaPipe landmarker instance.

### 3.4 `EyeAnalyzer` (`src/blinkflow/vision/eye_analyzer.py`) — `PLANNED`

| Method | Signature | Returns | Exceptions |
| :--- | :--- | :--- | :--- |
| `__init__` | `(self, vision_config: VisionProcessingConfig, window_config: AnalysisWindowConfig) -> None` | `None` | `TypeError` if invalid config types. |
| `analyze` | `(self, left_eye_landmarks: tuple[tuple[float, float], ...] \| None, right_eye_landmarks: tuple[tuple[float, float], ...] \| None, timestamp: datetime, status: SensorStatus) -> EyeActivity` | `EyeActivity` with UTC `timestamp`, EAR values, blink detection/counts, rolling blink rate, PERCLOS, and `confidence`. | `ValueError` if `timestamp` is naive. Missing/`None`/`NaN` landmarks never raise; return `EyeActivity` with `None` unavailable fields. |
| `reset` | `(self) -> None` | `None` | None. |

- **Threading Requirements:** Stateful rolling window over sequential timestamps; called from Vision worker thread or under caller synchronization.
- **Startup & Shutdown Behaviour:** Pure in-memory signal processor; `reset()` clears rolling blink buffers and closure state without side effects.

---

## 4. Behaviour Subsystem Interfaces (Person 2) — `PLANNED`

Owner: **Person 2** (`src/blinkflow/behaviour/`).

### 4.1 `TypingMonitor` (`src/blinkflow/behaviour/typing_monitor.py`) — `PLANNED`

Privacy-preserving keyboard timing observer wrapping `pynput.keyboard.Listener`.

| Method | Signature | Returns | Exceptions |
| :--- | :--- | :--- | :--- |
| `__init__` | `(self, window_config: AnalysisWindowConfig, privacy_config: PrivacyConfig) -> None` | `None` | `TypeError` if invalid config types. |
| `set_consent` | `(self, granted: bool) -> SensorStatus` | Updated `SensorStatus` (`NO_CONSENT` when `False`; `DISABLED` or `ACTIVE` depending on running state when `True`). | `TypeError` if `granted` is not `bool`. |
| `start` | `(self) -> SensorStatus` | `SensorStatus.NO_CONSENT` if consent is `False`; `ACTIVE` if listener starts; `PERMISSION_DENIED` / `UNAVAILABLE` / `ERROR` on OS/listener failure. | Must not raise if `pynput` listener fails or consent is missing. |
| `stop` | `(self) -> None` | `None` | None. |
| `pause` | `(self) -> SensorStatus` | `SensorStatus.PAUSED` (or `NO_CONSENT` if consent not granted). | None. |
| `resume` | `(self) -> SensorStatus` | `SensorStatus.ACTIVE` (or `NO_CONSENT` / error status). | None. |
| `get_activity` | `(self, now: datetime \| None = None) -> TypingActivity` | Aggregate `TypingActivity` for the configured window. When consent is `False`, returns `TypingActivity(timestamp=..., consent_granted=False, status=SensorStatus.NO_CONSENT)` with all numeric fields `None` and `confidence=0.0`. | `ValueError` if explicit `now` is naive. |
| `get_status` | `(self) -> SensorStatus` | Current `SensorStatus`. | None. |

- **Threading Requirements:** **Must be thread-safe.** `pynput.keyboard.Listener` delivers key events on its own internal OS hook thread while `ApplicationController` calls `set_consent()`, `pause()`, `resume()`, `stop()`, and `get_activity()` from controller/coordinator threads. Internal timestamp buffers and state transitions must be protected by `threading.Lock`.
- **Startup & Shutdown Behaviour:**
  - Initializes with `consent_granted = False` (enforced by `PrivacyConfig.keyboard_monitoring_default_enabled == False`) and does **not** instantiate or start a `pynput` listener on `__init__` or `start()` until `set_consent(True)` is called.
  - Event callbacks ignore key character values completely and record only monotonic/UTC timestamps.
  - Calling `set_consent(False)` or `stop()` immediately stops the `pynput` listener, joins it with a bounded timeout, and clears transient keystroke timestamp buffers. `stop()` is idempotent.

---

## 5. Intelligence Subsystem Interfaces (Person 2) — `PLANNED`

Owner: **Person 2** (`src/blinkflow/intelligence/`). All intelligence classes are hardware-independent and consume/produce `models.py` dataclasses.

### 5.1 `PersonalBaselineManager` (`src/blinkflow/intelligence/baseline.py`) — `PLANNED`

| Method | Signature | Returns | Exceptions |
| :--- | :--- | :--- | :--- |
| `__init__` | `(self, calibration_config: CalibrationConfig, confidence_config: ConfidenceConfig, initial_baseline: PersonalBaseline \| None = None, baseline_id: str = "default") -> None` | `None` | `TypeError` / `ValueError` on invalid `baseline_id` or config types. |
| `update` | `(self, snapshot: SensorSnapshot) -> PersonalBaseline` | Updated immutable `PersonalBaseline`. Ignores `None` or sub-threshold confidence modalities without crashing. | `TypeError` if `snapshot` is not `SensorSnapshot`. |
| `get_baseline` | `(self, now: datetime \| None = None) -> PersonalBaseline` | Current `PersonalBaseline`; transitions status to `CalibrationStatus.STALE` if `now - updated_at` exceeds `max_baseline_age_hours`. | `ValueError` if explicit `now` is naive. |
| `reset` | `(self, baseline_id: str \| None = None, now: datetime \| None = None) -> PersonalBaseline` | Fresh `PersonalBaseline` with `CalibrationStatus.UNINITIALIZED`, `sample_count=0`, `None` metrics, and `confidence=0.0`. | `ValueError` if `baseline_id` is empty or `now` is naive. |

- **Threading Requirements:** Called from the Coordinator/Intelligence thread in `ApplicationController`; protect internal state with `threading.Lock` if queried across threads.
- **Startup & Shutdown Behaviour:** Supports hydration from a previously persisted `PersonalBaseline` loaded from SQLite at startup; stateless on shutdown (persistence is handled by `ApplicationController` + `repository.py`).

### 5.2 `BehaviouralAnalyzer` (`src/blinkflow/intelligence/behavioural_analyzer.py`) — `PLANNED`

| Method | Signature | Returns | Exceptions |
| :--- | :--- | :--- | :--- |
| `__init__` | `(self, window_config: AnalysisWindowConfig, confidence_config: ConfidenceConfig, calibration_config: CalibrationConfig) -> None` | `None` | `TypeError` on invalid config types. |
| `analyze` | `(self, snapshot: SensorSnapshot, baseline: PersonalBaseline, continuous_screen_sec: float) -> BehaviouralAnalysis` | Non-diagnostic `BehaviouralAnalysis` (`INSUFFICIENT_DATA` if no usable signal meets confidence thresholds). Supports vision-only or typing-only degraded modes. | `TypeError` on invalid input types; `ValueError` if `continuous_screen_sec < 0` or non-finite. |
| `reset` | `(self) -> None` | `None` | None. |

- **Threading Requirements:** Called sequentially by Coordinator thread; internal sliding state (and optional River online estimator) guarded by `threading.Lock` if shared.
- **Startup & Shutdown Behaviour:** Ready immediately on construction; `reset()` clears transient trend accumulators between sessions. Never makes medical diagnoses or infers user availability from typing silence.

### 5.3 `BreakScheduler` (`src/blinkflow/intelligence/break_scheduler.py`) — `PLANNED`

| Method | Signature | Returns | Exceptions |
| :--- | :--- | :--- | :--- |
| `__init__` | `(self, notification_config: NotificationConfig, confidence_config: ConfidenceConfig) -> None` | `None` | `TypeError` on invalid config types. |
| `evaluate` | `(self, analysis: BehaviouralAnalysis, now: datetime \| None = None) -> BreakRecommendation` | Current `BreakRecommendation` respecting cooldowns, snooze timers, and hourly prompt caps. | `TypeError` if `analysis` is not `BehaviouralAnalysis`; `ValueError` if explicit `now` is naive. |
| `record_action` | `(self, action: BreakAction, now: datetime \| None = None) -> BreakRecommendation` | Updated `BreakRecommendation` reflecting `ACCEPTED`, `SNOOZED`, `DISMISSED`, `COMPLETED`, or `EXPIRED`. | `TypeError` if `action` is not `BreakAction`; `ValueError` if explicit `now` is naive. |
| `reset` | `(self) -> None` | `None` | None. |

- **Threading Requirements:** Invoked by Coordinator thread on intelligence ticks and when processing user break actions from the controller's command queue; internal timer state protected by `threading.Lock`.
- **Startup & Shutdown Behaviour:** Initializes with no active break prompt (`BreakUrgency.NONE`, `should_notify=False`); `reset()` clears session break timers and cooldown windows.

---

## 6. Application Controller Interface (Person 3) — `PLANNED`

Owner: **Person 3** (`src/blinkflow/application/controller.py`). Isolates all background sensor threads from Streamlit UI reruns.

### 6.1 `AppStateSnapshot` (`src/blinkflow/application/controller.py`) — `PLANNED`

Immutable (`@dataclass(frozen=True)`) state snapshot published for lock-free/non-blocking UI rendering:

- `timestamp: datetime` (UTC-aware)
- `session_status: SessionStatus`
- `camera_status: SensorStatus`
- `typing_status: SensorStatus`
- `typing_consent_granted: bool`
- `latest_snapshot: SensorSnapshot | None = None`
- `baseline: PersonalBaseline | None = None`
- `behavioural_analysis: BehaviouralAnalysis | None = None`
- `break_recommendation: BreakRecommendation | None = None`
- `session_summary: SessionSummary | None = None`
- `last_error: str | None = None`

### 6.2 `ApplicationController` (`src/blinkflow/application/controller.py`) — `PLANNED`

| Method | Signature | Returns | Exceptions |
| :--- | :--- | :--- | :--- |
| `__init__` | `(self, config: BlinkFlowConfig, repository: Any, vision_adapter: Any \| None = None, typing_monitor: Any \| None = None, baseline_manager: Any \| None = None, behavioural_analyzer: Any \| None = None, break_scheduler: Any \| None = None) -> None` | `None` | `TypeError` if `config` is not `BlinkFlowConfig`. |
| `start_monitoring` | `(self) -> SessionStatus` | `SessionStatus.RUNNING` or `SessionStatus.DEGRADED` (e.g., if camera unavailable). | Does not crash on unavailable hardware; captures status in `AppStateSnapshot`. |
| `pause_monitoring` | `(self) -> SessionStatus` | `SessionStatus.PAUSED` (or current status if not running). | None. |
| `resume_monitoring` | `(self) -> SessionStatus` | `SessionStatus.RUNNING` or `SessionStatus.DEGRADED`. | None. |
| `stop_monitoring` | `(self) -> SessionSummary \| None` | Final `SessionSummary` for the ended session, or `None` if no session was active. | None. |
| `set_typing_consent` | `(self, granted: bool) -> SensorStatus` | Updated `typing_status` (`SensorStatus`). | `TypeError` if `granted` is not `bool`. |
| `handle_break_action` | `(self, action: BreakAction) -> BreakRecommendation \| None` | Updated `BreakRecommendation` after recording user action, or `None` if no active session. | `TypeError` if `action` is not `BreakAction`. |
| `reset_baseline` | `(self) -> PersonalBaseline` | Reset `PersonalBaseline` persisted via `repository`. | None. |
| `get_state_snapshot` | `(self) -> AppStateSnapshot` | Latest immutable `AppStateSnapshot`. | None. |
| `shutdown` | `(self) -> None` | `None` | None. |

- **Threading Requirements:**
  - **UI callers (`dashboard/interface.py`):** May call `get_state_snapshot()` and dispatch control commands (`start_monitoring`, `pause_monitoring`, `resume_monitoring`, `stop_monitoring`, `set_typing_consent`, `handle_break_action`, `reset_baseline`) safely from any Streamlit rerun thread without blocking on camera I/O or ML inference.
  - **Worker Threads Managed Internally:**
    1. *Vision worker thread:* Calls `VisionAdapter.poll()` at `config.vision.processing_fps`, guarded by pause and stop `threading.Event`s.
    2. *Coordinator / Intelligence thread:* Processes queued UI commands (`queue.Queue`), polls `TypingMonitor.get_activity()`, assembles `SensorSnapshot`, runs `PersonalBaselineManager`, `BehaviouralAnalyzer`, and `BreakScheduler` every `config.windows.intelligence_tick_sec`, flushes numerical telemetry to `repository` every `config.windows.telemetry_flush_interval_sec`, and atomically swaps `AppStateSnapshot` under a short-lived `threading.Lock`.
- **Startup & Shutdown Behaviour:**
  - On `__init__`: Initializes SQLite schema (via `repository`), loads any persisted `PersonalBaseline`, and starts in `SessionStatus.IDLE` with `typing_consent_granted = False` (unless `config.privacy.auto_start_monitoring` is explicitly configured; default is `False`). No camera or keyboard hook opens on construction.
  - On `stop_monitoring()` / `shutdown()`: Sets stop `threading.Event`, stops `TypingMonitor` and `VisionAdapter`, joins worker threads with bounded timeouts, flushes final session/telemetry aggregates to SQLite, and guarantees hardware handles are released even on exceptions (`try`/`finally`). `shutdown()` is idempotent.

---

## 7. Subsystem Interaction Summary

```text
VisionAdapter (Person 1) ──▶ EyeActivity, HeadPose ──┐
                                                     ├──▶ SensorSnapshot ──▶ Intelligence (Person 2)
TypingMonitor (Person 2) ──▶ TypingActivity ─────────┘                             │
  (opt-in consent required)                                                        ▼
                                                         PersonalBaseline, BehaviouralAnalysis, BreakRecommendation
                                                                                   │
                                                                                   ▼
                                                    ApplicationController (Person 3) ──▶ AppStateSnapshot ──▶ Dashboard
                                                                   │
                                                                   ▼
                                                          SQLite Repository (Person 3)
```
