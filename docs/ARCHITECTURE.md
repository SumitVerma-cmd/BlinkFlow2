# BlinkFlow System Architecture

This document defines the overall software architecture for **BlinkFlow**, an adaptive screen-wellness assistant. It establishes subsystem boundaries, module responsibilities, data flow, concurrency and thread communication, error handling, lifecycle management, privacy controls, database design, and testing structure in accordance with [AGENTS.md](../AGENTS.md).

---

## 1. Overall Architecture

BlinkFlow is organized into **three decoupled subsystems** coordinated through shared data contracts (`src/blinkflow/models.py`) and centralized configuration (`src/blinkflow/config.py`):

1. **Vision Subsystem (Person 1 — `src/blinkflow/vision/`)**
   Captures ephemeral webcam frames in memory, runs MediaPipe Tasks `FaceLandmarker` inference, computes eye-aspect/blink metrics and approximate head orientation indicators, and normalizes outputs via an adapter into shared contract snapshots.
2. **Behaviour & Intelligence Subsystem (Person 2 — `src/blinkflow/behaviour/`, `src/blinkflow/intelligence/`)**
   Collects opt-in, privacy-preserving typing cadence metrics (timestamps/intervals only), builds and updates a personal wellness baseline, analyzes multi-signal behavioural patterns (optionally using River for online adaptation), and recommends adaptive break timing.
3. **Application, Storage & Dashboard Subsystem (Person 3 — `src/blinkflow/application/`, `src/blinkflow/storage/`, `src/blinkflow/dashboard/`, `app.py`)**
   Manages shared models and configuration, orchestrates background sensor/intelligence threads, persists minimal numerical telemetry to SQLite, and renders an interactive Streamlit + Plotly dashboard strictly separated from sensor execution.

### Architectural Principle: Sensor Processing Separate from Dashboard Rendering

Streamlit re-executes the UI script on every user interaction or refresh cycle. Running webcam capture, MediaPipe inference, or `pynput` listeners inside Streamlit's render loop would cause dropped frames, device lock conflicts, duplicate listener hooks, and UI stalls.

Therefore, BlinkFlow enforces a strict separation:

- **Background Workers (managed by `application/controller.py`):** Own hardware handles, inference pipelines, consent-gated input listeners, intelligence evaluation, and persistence writes.
- **Presentation Layer (`dashboard/interface.py`, `dashboard/charts.py`):** Reads immutable/thread-safe state snapshots and historical SQLite aggregates, and dispatches user commands (start, pause, stop, consent toggle, break acknowledgement) back to the controller without touching hardware or raw sensor loops.

### System Architecture Diagram

```mermaid
flowchart TB
    subgraph Vision["Subsystem 1: Vision (Person 1)"]
        Webcam["webcam.py (OpenCV Capture)"]
        FaceTracker["face_tracker.py (MediaPipe FaceLandmarker & Head Pose)"]
        EyeAnalyzer["eye_analyzer.py (Eye Activity & Blink Detection)"]
        VisionAdapter["adapter.py (Shared Snapshot Adapter)"]
        Webcam -->|"In-memory RGB frame"| FaceTracker
        FaceTracker -->|"Eye landmarks & blendshapes"| EyeAnalyzer
        FaceTracker -->|"Approximate head pose"| VisionAdapter
        EyeAnalyzer -->|"Blink & EAR metrics"| VisionAdapter
    end

    subgraph Intelligence["Subsystem 2: Behaviour & Intelligence (Person 2)"]
        TypingMon["typing_monitor.py (Consent-gated pynput timing)"]
        Baseline["baseline.py (Personal Baseline)"]
        BehAnalyzer["behavioural_analyzer.py (Behavioural & Adaptive Analysis)"]
        BreakSched["break_scheduler.py (Adaptive Break Scheduler)"]
        TypingMon -->|"Aggregate cadence metrics"| Baseline
        TypingMon -->|"Aggregate cadence metrics"| BehAnalyzer
        Baseline -->|"Baseline reference"| BehAnalyzer
        BehAnalyzer -->|"Wellness & load indicators"| BreakSched
    end

    subgraph App["Subsystem 3: Application, Storage & Dashboard (Person 3)"]
        Models["models.py & config.py (Shared Contracts & Settings)"]
        Controller["controller.py (Lifecycle, Threads & State Snapshots)"]
        Repo["repository.py (SQLite Persistence)"]
        Charts["charts.py (Plotly Visualizations)"]
        UI["interface.py & app.py (Streamlit Dashboard)"]

        VisionAdapter -->|"VisionSnapshot"| Controller
        Controller -->|"Vision & Typing Signals"| Baseline
        Controller -->|"Vision & Typing Signals"| BehAnalyzer
        BreakSched -->|"BreakRecommendation"| Controller
        Controller -->|"Numerical telemetry"| Repo
        Controller <-->|"Thread-safe commands & state snapshots"| UI
        Repo -->|"Historical aggregates"| UI
        UI --> Charts
    end
```

---

## 2. Module Responsibilities

Exact public symbol signatures and dataclass fields are defined in `src/blinkflow/models.py` and documented in `docs/INTERFACES.md`.

### Shared Foundation (Person 3)

| Module | Responsibility |
| :--- | :--- |
| `src/blinkflow/models.py` | Defines immutable/typed shared data contracts exchanged across subsystem boundaries (e.g., sensor snapshots, typing summaries, baseline profiles, behavioural state, break recommendations, system health/status enums). |
| `src/blinkflow/config.py` | Defines typed configuration defaults and runtime settings (sampling rates, threshold defaults, consent flags, SQLite path under `data/`, model asset path under `assets/`). |
| `src/blinkflow/utils/` | Provides cross-cutting, stateless helpers (e.g., timestamp normalization, safe numeric clamping) without introducing business logic coupling. |

### Subsystem 1: Vision (Person 1)

| Module | Responsibility |
| :--- | :--- |
| `src/blinkflow/vision/webcam.py` | Opens, configures, reads from, and releases the local OpenCV `VideoCapture` device. Handles device unavailability, busy cameras, permission errors, and frame drops cleanly. Never writes frames to disk. |
| `src/blinkflow/vision/face_tracker.py` | Wraps the MediaPipe Tasks `FaceLandmarker` API (loading local task model assets from `assets/`). Extracts facial/eye landmarks, optional blendshape scores, and approximate head orientation indicators (pitch, yaw, roll) from in-memory frames. |
| `src/blinkflow/vision/eye_analyzer.py` | Computes eye-opening metrics (such as Eye Aspect Ratio / aperture indicators), tracks blink events, blink duration/completeness indicators, and rolling blink rate over time while handling `None`/`NaN` or occluded frames. |
| `src/blinkflow/vision/adapter.py` | Translates raw vision outputs (`webcam`, `face_tracker`, `eye_analyzer`) into the shared vision contract in `models.py`, attaching capture status, confidence/validity flags, and timestamps, and discarding frame references immediately. |

### Subsystem 2: Behaviour & Intelligence (Person 2)

| Module | Responsibility |
| :--- | :--- |
| `src/blinkflow/behaviour/typing_monitor.py` | Opt-in, consent-gated `pynput` keyboard activity listener. Observes only event timestamps (and coarse inter-key interval / burst cadence statistics). Never inspects, logs, or stores key characters, key codes, or text buffers. |
| `src/blinkflow/intelligence/baseline.py` | Maintains and updates an individualized baseline for blink frequency, eye-closure patterns, posture orientation stability, and typing cadence, supporting cold-start defaults before personal calibration matures. |
| `src/blinkflow/intelligence/behavioural_analyzer.py` | Combines vision and typing signals against the personal baseline to produce neutral behavioural state indicators (e.g., sustained screen focus, reduced blink rate relative to personal baseline, elevated posture drift), optionally incorporating online adaptation via River. |
| `src/blinkflow/intelligence/break_scheduler.py` | Determines when to suggest a gentle wellness break or micro-pause based on behavioural state, elapsed continuous screen time, cooldown windows, and user snooze/dismissal feedback—without assuming typing silence equals user availability. |

### Subsystem 3: Application, Storage & Dashboard (Person 3)

| Module | Responsibility |
| :--- | :--- |
| `src/blinkflow/application/controller.py` | Owns the runtime lifecycle, starts/stops worker threads, enforces user consent and pause/stop controls, coordinates signal flow from Vision and Behaviour into Intelligence, writes periodic aggregates to SQLite, and exposes thread-safe snapshots for the UI. |
| `src/blinkflow/storage/repository.py` | Encapsulates SQLite connection management, schema initialization/migrations, transactional writes of numerical telemetry and break events, and read queries for dashboard trends. |
| `src/blinkflow/dashboard/interface.py` | Implements the Streamlit page layout, live status indicators, explicit privacy/consent controls, monitoring start/pause/stop actions, break prompt banner/controls, and historical view wiring. |
| `src/blinkflow/dashboard/charts.py` | Builds Plotly figures (blink rate trends, baseline comparisons, typing cadence summaries, break adherence timelines) from pre-aggregated DataFrames/models without performing heavy inference. |
| `app.py` | Thin application entry point invoked by Streamlit that initializes configuration, obtains/attaches the singleton application controller in session/process state, and delegates rendering to `dashboard/interface.py`. |

---

## 3. Data Flow

Data moves unidirectionally through well-defined stages, ensuring sensor details remain encapsulated and only minimal numerical records reach storage or the UI.

```mermaid
sequenceDiagram
    participant Cam as Webcam & FaceLandmarker
    participant Vis as EyeAnalyzer & Adapter
    participant Typ as TypingMonitor (Opt-in)
    participant Ctrl as ApplicationController
    participant Int as Baseline, Analyzer & Scheduler
    participant DB as SQLite Repository
    participant UI as Streamlit Dashboard

    loop Vision Worker Loop
        Cam->>Vis: Ephemeral RGB frame (in-memory)
        Vis-->>Cam: Release frame reference
        Vis->>Ctrl: VisionSnapshot (EAR, blink rate, head pose, status)
    end

    opt Explicit User Consent Granted
        Typ->>Ctrl: TypingActivitySummary (inter-key timing, active seconds)
    end

    loop Intelligence & Persistence Tick
        Ctrl->>Int: Latest VisionSnapshot + TypingActivitySummary
        Int->>Ctrl: BaselineState + BehaviouralAssessment + BreakRecommendation
        Ctrl->>DB: Persist numeric telemetry & break events
    end

    loop Dashboard Render Cycle
        UI->>Ctrl: Poll latest UIStateSnapshot
        UI->>DB: Query recent time-series aggregates
        UI->>Ctrl: User command (Start / Pause / Stop / Consent / Acknowledge Break)
    end
```

### Data Flow Rules

1. **Ephemeral Frames:** Raw `numpy.ndarray` image buffers exist only inside the Vision worker iteration and are never placed in queues, logs, SQLite, or Streamlit session state.
2. **Missing Measurements:** If a face is occluded, lighting is poor, or a sensor is paused/unavailable, `VisionSnapshot` and `TypingActivitySummary` carry explicit status flags and `None` fields rather than fabricated zeros.
3. **Neutral Wellness Semantics:** Outputs passed to `dashboard/` express observable indicators (e.g., current blink rate vs. personal baseline, continuous session duration, suggested micro-break) and never medical diagnoses or productivity claims.

---

## 4. Error Handling

BlinkFlow is designed to degrade gracefully when hardware, permissions, or model files are unavailable:

| Failure Mode | Handling Strategy |
| :--- | :--- |
| **Webcam missing, busy, or permission-denied** | `webcam.py` catches capture open/read failures and reports a structured hardware status (`UNAVAILABLE`, `PERMISSION_DENIED`, `DEVICE_BUSY`). The Vision worker backs off safely without crashing the app; typing/timer-based wellness reminders remain operational if enabled. |
| **MediaPipe model asset missing or initialization error** | `face_tracker.py` validates the local model file path before constructing `FaceLandmarker`, logs a clear diagnostic without sensitive paths/data, and marks the vision pipeline degraded. |
| **Face not detected / occluded / `NaN` landmarks** | `eye_analyzer.py` and `face_tracker.py` emit `None` for missing eye/pose metrics and preserve continuity in rolling windows rather than throwing exceptions or resetting the baseline. |
| **`pynput` listener denied or unsupported (e.g., OS input permissions)** | `typing_monitor.py` catches listener startup/runtime errors, sets typing status to unavailable/disabled, and reports status to `controller.py` so vision-based monitoring and break timers continue unaffected. |
| **SQLite lock or transient write failure** | `repository.py` uses bounded connection timeouts, WAL mode (where supported), and parameterized transactions; failed telemetry flushes are logged and bounded-retried or dropped cleanly without blocking sensor threads. |
| **Unexpected worker exception** | Each background thread wraps its loop in top-level exception handling that transitions subsystem state to `ERROR`, releases hardware handles in `finally`, and surfaces a clear recovery action in the dashboard. |

---

## 5. Thread Communication

Because Streamlit reruns UI scripts on a separate execution thread/cycle, `application/controller.py` isolates all concurrency primitives behind a clean API.

### Concurrency Model

- **Main / Streamlit UI Thread:** Stateless per rerun with respect to hardware; obtains a reference to a long-lived `ApplicationController` instance (managed via Streamlit resource caching or process-level singleton) and reads snapshots on demand.
- **Vision Worker Thread:** Runs capture + `FaceLandmarker` + `EyeAnalyzer` at a configurable target FPS (e.g., 10–15 FPS or adaptive sampling) while monitoring is active.
- **Typing Listener Thread (`pynput`):** Managed by `typing_monitor.py` only when the user has explicitly granted consent and monitoring is active; aggregates keystroke timestamps into rolling numeric buckets inside a thread-safe lock.
- **Coordinator / Intelligence Loop Thread (or Timer Loop):** Periodically (e.g., every 1–5 seconds) pulls the latest `VisionSnapshot` and `TypingActivitySummary`, updates `Baseline`, `BehaviouralAnalyzer`, and `BreakScheduler`, refreshes the controller's published `AppStateSnapshot`, and flushes interval aggregates to SQLite.

### Synchronization Mechanisms

- **Stop & Pause Events (`threading.Event`):** Dedicated shutdown and pause events allow immediate, deterministic halting of camera capture and keyboard listening when the user clicks Pause or Stop.
- **Bounded Lock-Protected Snapshot (`threading.Lock`):** The controller maintains a latest immutable `AppStateSnapshot` dataclass replaced atomically under a short-lived lock. UI reruns copy the reference in microseconds with zero blocking on camera I/O or ML inference.
- **Command Queue (`queue.Queue`):** User actions from the dashboard (start, pause, stop, toggle typing consent, snooze/complete break, reset baseline) are enqueued as lightweight command objects and processed deterministically by the controller, avoiding race conditions on hardware start/stop transitions.
- **SQLite Thread Safety:** Database writes are serialized through `repository.py` (either via a dedicated writer queue/lock or per-operation connections with WAL mode and short transactions) so concurrent UI reads never contend with background writes.

---

## 6. Application Lifecycle

The application transitions through explicit, user-controlled states managed by `application/controller.py`:

```mermaid
stateDiagram-v2
    [*] --> Idle: App started (sensors off, consent unchecked)
    Idle --> Starting: User clicks Start Monitoring
    Starting --> Running: Hardware/modules initialized
    Starting --> Degraded: Partial hardware failure (e.g. no webcam)
    Running --> Paused: User clicks Pause
    Degraded --> Paused: User clicks Pause
    Paused --> Running: User clicks Resume
    Running --> Stopping: User clicks Stop / App shutdown
    Degraded --> Stopping: User clicks Stop / App shutdown
    Paused --> Stopping: User clicks Stop / App shutdown
    Stopping --> Idle: Threads joined & handles released
```

### Lifecycle Phases

1. **Initialization (`app.py` -> `controller.py`):**
   Load `config.py`, initialize SQLite schema via `repository.py`, load saved user baseline/settings (if present), and start in `Idle` state. No camera or keyboard listener starts automatically without user action.
2. **Consent & Opt-In Gate:**
   Camera capture starts only when monitoring is started; keyboard activity monitoring remains strictly disabled until the user explicitly grants typing consent in the UI.
3. **Active Monitoring (`Running` / `Degraded`):**
   Worker threads sample signals, update behavioural baselines/analytics, evaluate break schedules, and flush periodic numeric telemetry to SQLite.
4. **Immediate Pause / Stop:**
   Triggering Pause or Stop immediately stops frame processing and keystroke timestamping, releases `cv2.VideoCapture` and `pynput` listener resources on Stop, and flushes any final pending interval metrics.
5. **Graceful Shutdown:**
   On process exit (`atexit` / signal handler / controller `shutdown()`), stop events are set, worker threads are joined with bounded timeouts, hardware handles are released, and SQLite connections are closed cleanly.

---

## 7. Privacy Architecture

Privacy constraints from [AGENTS.md](../AGENTS.md) are enforced structurally at module boundaries rather than relying solely on convention:

1. **In-Memory-Only Vision Processing:**
   `webcam.py` and `face_tracker.py` operate strictly on transient in-memory buffers. No image serialization (`cv2.imwrite`, pickle, base64 export, temporary image files) is permitted anywhere in the codebase.
2. **No External Network Transmission:**
   All inference (MediaPipe Tasks local model in `assets/`, NumPy/Pandas/River computation) and storage (local SQLite file in `data/`) execute 100% locally. No frames, landmarks, or telemetry leave the machine.
3. **Explicit Keyboard Consent & Content Blindness:**
   - `typing_monitor.py` defaults to disabled and refuses to attach a `pynput` listener unless an explicit `consent_granted=True` state is active.
   - `on_press` / `on_release` callbacks record only monotonic/UTC timestamps (and coarse active/pause counts). Key values, character codes, scan codes, modifier strings, and text buffers are never read, logged, or returned.
4. **Data Minimization in Contracts & Storage:**
   `models.py` and `repository.py` store only minimal numerical telemetry (timestamps, blink counts/rates, EAR summary statistics, approximate head orientation angles, aggregate typing cadence metrics, break states).
5. **User Control & Transparency:**
   The dashboard exposes persistent, one-click controls to pause or stop all monitoring, independently toggle keyboard monitoring consent, and inspect active sensor status.

---

## 8. Database Architecture

BlinkFlow uses a local **SQLite** database (default location under `data/`, configured via `config.py`) managed exclusively by `src/blinkflow/storage/repository.py`.

### Design Goals

- Store only minimal, time-bucketed numerical telemetry and wellness session metadata.
- Keep write frequency low (e.g., periodic interval summaries rather than per-frame rows) to minimize disk I/O and lock contention.
- Support fast time-range queries for Plotly charts in `dashboard/charts.py`.

### Core Logical Tables (Schema Version 1)

| Table | Purpose | Key Numerical / Categorical Columns |
| :--- | :--- | :--- |
| `schema_metadata` | Tracks schema version for migrations | `key` (PK), `value` |
| `sessions` | Tracks monitoring sessions and aggregate `SessionSummary` metrics | `session_id` (PK), `started_at`, `ended_at`, `status`, `camera_enabled`, `typing_consent_enabled`, `total_duration_sec`, `active_monitoring_sec`, `mean_blink_rate_per_min`, `mean_ear`, `mean_posture_deviation_deg`, `mean_iki_ms`, `breaks_suggested`, `breaks_accepted`, `breaks_snoozed`, `breaks_dismissed`, `confidence` |
| `telemetry_intervals` | Stores periodic aggregated eye, head-pose, consent-gated typing, and behavioural analysis summaries (FK `session_id` `ON DELETE CASCADE`) | `id` (PK), `session_id`, `timestamp`, `eye_status`, `ear_left`, `ear_right`, `ear_mean`, `blink_detected`, `blink_count`, `blink_rate_per_min`, `mean_blink_duration_ms`, `perclos`, `eye_confidence`, `head_pose_status`, `pitch_deg`, `yaw_deg`, `roll_deg`, `posture_deviation_deg`, `head_pose_confidence`, `typing_consent_granted`, `typing_status`, `typing_window_duration_sec`, `key_events_count`, `active_typing_sec`, `mean_iki_ms`, `iki_std_ms`, `typing_rate_keys_per_min`, `pause_duration_sec`, `typing_confidence`, `behavioural_state`, `focus_load_score`, `blink_rate_ratio`, `posture_drift_deg`, `typing_cadence_ratio`, `continuous_screen_sec`, `contributing_signals`, `analysis_confidence` |
| `personal_baselines` | Persists calibrated `PersonalBaseline` parameters across sessions | `baseline_id` (PK), `updated_at`, `status`, `sample_count`, `baseline_blink_rate_per_min`, `baseline_ear`, `baseline_head_pitch_deg`, `baseline_head_yaw_deg`, `baseline_head_roll_deg`, `baseline_iki_ms`, `confidence` |
| `break_recommendations` | Records `BreakRecommendation` prompts and user actions (FK `session_id` `ON DELETE CASCADE`) | `id` (PK), `session_id`, `timestamp`, `urgency`, `should_notify`, `recommended_break_sec`, `reason_code`, `message`, `cooldown_remaining_sec`, `action_state`, `confidence` |
| `user_settings` | Persists scalar user settings (JSON-encoded `str \| int \| float \| bool`) | `setting_key` (PK), `setting_value`, `updated_at` |

### Privacy & Retention Safeguards

- No raw frames, landmark coordinate arrays, key characters, application window titles, or user-identifiable text are stored in any table.
- Foreign keys (`session_id`) link telemetry and break records cleanly; optional retention pruning removes records older than a user-configured retention window.

---

## 9. Testing Architecture

Testing mirrors the three-subsystem ownership structure using `pytest`, enabling independent verification of Vision, Intelligence, and Application layers without requiring live hardware in CI/local test runs.

### Test Directory Layout

| Directory | Owner | Scope & Strategy |
| :--- | :--- | :--- |
| `tests/vision/` | Person 1 | Unit tests for `webcam.py`, `face_tracker.py`, `eye_analyzer.py`, and `adapter.py` using synthetic frames, mock `VideoCapture`, mock MediaPipe landmark outputs, occluded/`None`/`NaN` edge cases, and hardware-failure simulations. |
| `tests/behaviour/` | Person 2 | Unit tests for `typing_monitor.py` verifying explicit consent enforcement, key-content blindness (mock key events never leak characters), rolling cadence/IKI calculations, and graceful error handling when `pynput` fails. |
| `tests/intelligence/` | Person 2 | Unit tests for `baseline.py`, `behavioural_analyzer.py`, and `break_scheduler.py` covering cold-start defaults, baseline updates, missing measurement handling (`None`/`NaN`), typing-inactivity neutrality, and break cooldown/snooze logic. |
| `tests/integration/` | Person 3 | Integration tests for `models.py`, `config.py`, `storage/repository.py`, `application/controller.py`, and `dashboard/charts.py` using temporary SQLite databases (`tmp_path`), mocked vision/typing providers, thread lifecycle start/pause/stop tests, and end-to-end data flow verification. |

### Cross-Cutting Verification Principles

- **Hardware-Independent Default Runs:** All automated `pytest` suites must pass without requiring a physical webcam, active display server, or OS accessibility hook permissions.
- **Contract Compliance Tests:** Integration tests validate that outputs from `vision/adapter.py` and `intelligence/` conform strictly to the shared types in `src/blinkflow/models.py`.
- **Privacy Regression Checks:** Tests explicitly verify that keyboard monitoring remains inactive without consent, no key values are retained in summaries, and no image files are created on disk.
