# BlinkFlow Test Plan

This document defines the verification strategy, test procedures, failure scenarios, privacy checks, hardware test boundaries, and acceptance criteria for **BlinkFlow**, aligned with [AGENTS.md](../AGENTS.md) and [ARCHITECTURE.md](./ARCHITECTURE.md).

> **Note:** This plan defines test procedures prior to implementation. No tests have been executed yet, and no test results are reported here.

---

## 1. Automated Tests vs. Physical Hardware Tests

BlinkFlow strictly separates **automated, hardware-independent `pytest` suites** from **physical hardware verification** so that local developer runs and CI pipelines execute deterministically without a webcam, display server, or OS-level input hook permissions.

| Dimension | Automated Tests (`pytest`) | Physical Hardware Tests (Manual / Opt-in) |
| :--- | :--- | :--- |
| **Execution Environment** | Standard `pytest` run (`tests/vision/`, `tests/behaviour/`, `tests/intelligence/`, `tests/integration/`). | Local developer workstation with a real webcam, display/browser, and OS input permissions. |
| **Dependencies / Mocks** | Mocked `cv2.VideoCapture`, synthetic NumPy frames, mock MediaPipe landmark/blendshape results, synthetic `pynput` callbacks, `tmp_path` SQLite DBs. | Live USB/integrated camera, real lighting/glasses/movement, live `pynput` keyboard events, live Streamlit browser session. |
| **Default CI Behavior** | **Runs by default** on every change. Must pass 100% without hardware. | **Excluded from default `pytest` runs** (executed via manual QA checklists or explicit `@pytest.mark.hardware` opt-in). |
| **Primary Purpose** | Verify math, state transitions, missing-data handling, privacy invariants, thread safety, schema persistence, and subsystem contracts. | Validate real-world landmark stability, lighting sensitivity, camera release latency, OS permission dialogs, and live Streamlit responsiveness. |

---

## 2. Subsystem Test Procedures

### 2.1 Person 1 — Vision Subsystem (`tests/vision/`)

Covers `webcam.py`, `face_tracker.py`, `eye_analyzer.py`, and `adapter.py`.

#### Unit Tests (Automated)
1. **Webcam Wrapper (`webcam.py`)**
   - Verify clean open, frame read, RGB conversion/shape validation, and deterministic resource release via mocked `cv2.VideoCapture`.
   - Verify frame references are transient and no image files are written during read cycles.
2. **Face Detection & Head Pose (`face_tracker.py`)**
   - Verify `FaceLandmarker` initialization with a valid local model path and clean handling of empty/missing detection results (zero faces detected).
   - Verify approximate head orientation indicators (pitch, yaw, roll) stay within expected bounds for known synthetic landmark/transformation inputs.
   - Verify missing landmarks or `NaN` coordinates propagate safely as `None` without raising exceptions.
3. **Eye Activity & Blink Measurements (`eye_analyzer.py`)**
   - Verify eye-opening metric (e.g., Eye Aspect Ratio / aperture) decreases below threshold during simulated eye closure sequences and recovers afterward.
   - Verify blink event counting accurately distinguishes valid blink durations from single-frame noise/glitches and prolonged closure.
   - Verify rolling blink-rate calculation over partial windows, empty windows, and windows containing `None`/`NaN` frames.
4. **Vision Adapter (`adapter.py`)**
   - Verify raw vision measurements and capture/tracking statuses map accurately into the shared vision snapshot model in `src/blinkflow/models.py`.
   - Verify missing/occluded face states populate explicit status flags and `None` metric fields rather than fabricated zeros.

#### Hardware Tests (Physical / Manual — Person 1)
- **Live Webcam Capture & Release:** Start capture on a physical camera, confirm frames flow smoothly, click Stop, and confirm the camera indicator LED turns off and the device can immediately be reopened by another application.
- **Lighting & Occlusion Check:** Test normal indoor lighting, low light, glasses glare, turning head away, and covering the lens; confirm neutral status reporting without crashes.
- **Blink & Head Pose Sanity Check:** Perform 10 deliberate blinks and controlled head turns (left/right/up/down); confirm blink counts increment accurately and approximate head pose angles change directionally as expected.

---

### 2.2 Person 2 — Behaviour & Intelligence Subsystem (`tests/behaviour/`, `tests/intelligence/`)

Covers `typing_monitor.py`, `baseline.py`, `behavioural_analyzer.py`, and `break_scheduler.py`.

#### Unit Tests (Automated)
1. **Keyboard Consent & Typing Activity (`typing_monitor.py`)**
   - Verify the monitor initializes disabled (`consent_granted=False`) and refuses to start or attach a `pynput` listener without explicit consent.
   - Verify revoking consent or stopping the monitor immediately halts event recording and detaches/stops the listener.
   - Verify simulated key-press/release timestamps accurately compute event counts, active typing seconds, and inter-key interval (IKI) summaries.
   - Verify typing inactivity produces neutral zero-activity/idle-input timing metrics without asserting user availability or away status.
2. **Calibration & Personal Baseline (`baseline.py`)**
   - Verify cold-start behavior returns sensible default bounds before calibration samples reach the minimum threshold.
   - Verify incremental updates converge toward synthetic steady-state blink rate, eye aperture, head pose stability, and IKI values.
   - Verify `None`/`NaN` measurements are ignored during baseline updates without corrupting stored averages or variance.
3. **Behavioural Analysis (`behavioural_analyzer.py`)**
   - Verify multi-signal evaluation compares current vision and typing summaries against the personal baseline accurately (including vision-only mode when typing consent is off, and typing-only/timer mode when webcam is unavailable).
   - Verify output labels and scores remain strictly non-diagnostic and scientifically accurate (no medical claims, no neck-fatigue claims from head pose, no availability assumptions from typing pauses).
   - If optional River online learning is enabled, verify bounded updates and safe fallback when River is absent or receives incomplete feature dicts.
4. **Adaptive Break Recommendations (`break_scheduler.py`)**
   - Verify break recommendations trigger appropriately after sustained continuous screen time or elevated strain/load indicators.
   - Verify cooldown intervals prevent repeated immediate re-prompting after a user accepts, snoozes, or dismisses a break.
   - Verify active break timers reset or adapt cleanly when breaks are completed vs. snoozed.

#### Hardware Tests (Physical / Manual — Person 2)
- **Live `pynput` Consent Flow:** Toggle keyboard consent ON and OFF on the target OS; verify keystrokes are counted only while ON and check OS accessibility/input permission prompts if applicable.
- **Live Calibration Run:** Run a short live session (e.g., 2–5 minutes of natural reading and typing) and confirm baseline calibration transitions smoothly from cold-start to calibrated state.

---

### 2.3 Person 3 — Application, Storage, Dashboard & Integration (`tests/integration/`)

Covers `models.py`, `config.py`, `storage/repository.py`, `application/controller.py`, `dashboard/charts.py`, and `dashboard/interface.py`.

#### Unit & Component Tests (Automated)
1. **Shared Models & Configuration (`models.py`, `config.py`)**
   - Verify default instantiation, type constraints, serialization/immutability guarantees, and validation boundaries on configuration thresholds and paths.
2. **SQLite Database (`storage/repository.py`)**
   - Using `tmp_path` temporary SQLite databases, verify schema initialization is idempotent across repeated startups.
   - Verify CRUD operations for `sessions`, `telemetry_intervals`, `personal_baselines`, and `break_events`.
   - Verify queries return cleanly ordered time-series records (including empty-database and missing-nullable-column cases).
   - Verify concurrent read/write calls do not raise `OperationalError` under expected thread locking/WAL settings.
3. **Dashboard Charts (`dashboard/charts.py`)**
   - Verify Plotly figure builders return valid `plotly.graph_objects.Figure` instances for empty datasets, single-row datasets, datasets with `None`/`NaN` gaps, and multi-session series.
4. **Application Controller (`application/controller.py`)**
   - Using mocked Vision and Typing providers plus a temporary SQLite repository, verify full lifecycle transitions (`Idle` → `Starting` → `Running`/`Degraded` → `Paused` → `Running` → `Stopping` → `Idle`).
   - Verify thread-safe snapshot reads remain non-blocking while background loops run.
   - Verify user commands (pause, stop, toggle typing consent, accept/snooze/dismiss break) apply deterministically.

#### Integration Tests (Automated)
1. **End-to-End Mocked Pipeline:** Wire `vision/adapter.py` (fed with synthetic/mocked landmarks), `typing_monitor.py` (mocked events with consent), `baseline.py`, `behavioural_analyzer.py`, `break_scheduler.py`, `application/controller.py`, and `repository.py`. Run multiple ticks and verify:
   - Snapshots update cleanly in the controller.
   - Numerical interval records persist to SQLite.
   - Break recommendation triggers and user acknowledgement persist to `break_events`.
   - Dashboard chart functions render the persisted telemetry without errors.
2. **Sensor/UI Separation Test:** Verify repeated calls to read controller state snapshots do not instantiate or block on webcam/listener threads and never expose raw frame arrays.

#### Hardware / End-to-End Manual Tests (Physical — Person 3)
- **Live Streamlit App Run:** Launch `streamlit run app.py`, verify initial `Idle` state (camera off, typing consent unchecked), click Start Monitoring, verify live chart/metric updates across Streamlit reruns, pause/resume/stop monitoring, and verify clean process shutdown (`Ctrl+C`) with no hanging background threads.

---

## 3. Cross-Cutting Test Categories

### 3.1 Privacy Tests (Automated)

Every subsystem must include explicit privacy regression checks:

1. **No Saved Facial Recordings:** Run full Vision + Controller integration cycles with a temporary workspace/data directory and assert zero image/video files (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.avi`, `.mp4`, `.npy`) are created anywhere on disk.
2. **In-Memory Frame Containment:** Verify shared `models.py` contracts, controller `AppStateSnapshot` objects, and SQLite tables contain no raw frame buffers or landmark coordinate dumps.
3. **Zero External Network Calls:** Run unit/integration suites offline or with socket creation blocked/monitored where applicable to confirm all inference and persistence execute locally.
4. **Explicit Keyboard Consent Gate:** Assert `typing_monitor.py` performs zero listener registration and produces zero typing activity metrics until `consent_granted=True` is explicitly set.
5. **Typed Character Blindness:** Feed simulated character keys (e.g., `'a'`, `'Password123!'`, `Key.space`, `Key.enter`) into `typing_monitor.py` callbacks and assert that returned summaries, logs, and SQLite rows contain **no** character strings, key names, key codes, or reconstructed text.
6. **Immediate Monitoring Stop:** Assert that issuing a Stop or Pause command stops both camera frame polling and keystroke timestamp capture promptly.

### 3.2 Failure & Resilience Tests (Automated)

| Scenario | Test Verification |
| :--- | :--- |
| **Missing or unplugged webcam** | Mock `VideoCapture.isOpened()` returning `False`; verify `webcam.py` reports `UNAVAILABLE` status and `controller.py` enters `Degraded` mode without crashing. |
| **Busy or permission-denied webcam** | Mock open/read exceptions or empty frames; verify bounded backoff, clean handle cleanup, and non-blocking UI snapshot availability. |
| **Missing MediaPipe task asset** | Point `config` to a non-existent `.task` path; verify `face_tracker.py` reports a clear initialization error without unhandled tracebacks. |
| **Occluded face / `None` / `NaN` inputs** | Feed empty detections and `float("nan")` values into `eye_analyzer.py`, `baseline.py`, and `behavioural_analyzer.py`; verify safe `None`/fallback handling. |
| **`pynput` listener failure / OS denial** | Mock `pynput.keyboard.Listener.start()` raising `RuntimeError` or `OSError`; verify `typing_monitor.py` surfaces unavailable status while Vision and break timers keep running. |
| **SQLite write/lock error** | Simulate read-only DB path or transient lock in `repository.py`; verify error is caught/logged cleanly without crashing background sensor threads. |
| **Abrupt shutdown during active run** | Trigger controller shutdown mid-loop; verify worker threads exit within timeout and all handles close. |

---

## 4. Acceptance Criteria

BlinkFlow is ready for milestone sign-off only when **all** of the following criteria are verified by actual execution:

### Automated Verification Criteria
- [ ] All unit and integration suites pass under `pytest` (`tests/vision/`, `tests/behaviour/`, `tests/intelligence/`, `tests/integration/`) with **zero** skipped privacy or failure assertions and **no** physical hardware required.
- [ ] Every public function, method, and dataclass in `src/blinkflow/` includes complete type hints and concise docstrings.
- [ ] Contract tests confirm Person 1, Person 2, and Person 3 modules interchange `src/blinkflow/models.py` instances cleanly without undocumented schema drift.
- [ ] Privacy test suite passes: no frames on disk, no external network calls, no keystroke capture before consent, and no character/key content in memory summaries, logs, or SQLite tables.
- [ ] Failure test suite passes for missing/busy webcam, missing MediaPipe model file, `None`/`NaN`/occluded frames, `pynput` errors, and SQLite transient errors.
- [ ] Scientific accuracy review confirms all UI text, break prompts, docstrings, and docs avoid medical diagnoses, neck-fatigue claims, availability assumptions from typing silence, and unsupported health/productivity claims.

### Physical Hardware Verification Criteria (Manual Sign-off)
- [ ] Physical webcam starts, streams in-memory metrics to the controller, and fully releases the hardware device upon Pause/Stop.
- [ ] Real blink events and head movements produce consistent, plausible updates on the live Streamlit dashboard across UI reruns.
- [ ] Opt-in keyboard consent toggle enables/disables live `pynput` timing capture cleanly without affecting system typing responsiveness.
- [ ] End-to-end live session persists numerical summaries to `data/` SQLite and renders historical Plotly charts accurately.

---

## 5. Reporting Rule

Per [AGENTS.md](../AGENTS.md), whenever tests are executed during development, engineers and AI agents must report:
1. The exact `pytest` command executed (and any filter/scope flags).
2. The exact observed counts (passed, failed, skipped, errors) after the final edit.
3. Explicit separation between automated `pytest` results and any manual physical hardware checks performed.
