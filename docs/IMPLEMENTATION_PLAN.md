# BlinkFlow Implementation Plan

This document defines the phased implementation roadmap, team division, dependencies, deliverables, testing gates, and integration workflow for **BlinkFlow**, aligned with [AGENTS.md](../AGENTS.md), [ARCHITECTURE.md](./ARCHITECTURE.md), and [TEST_PLAN.md](./TEST_PLAN.md).

---

## 1. Eight-Phase Delivery Sequence

All three engineers follow a strict eight-stage progression so parallel work proceeds safely without breaking shared contracts or file ownership boundaries:

```mermaid
flowchart LR
    P1["1. Architecture"] --> P2["2. Shared Data Contracts"]
    P2 --> P3["3. Parallel Development"]
    P3 --> P4["4. Independent Testing"]
    P4 --> P5["5. Git Submissions"]
    P5 --> P6["6. Integration"]
    P6 --> P7["7. Full Testing"]
    P7 --> P8["8. Experimental Validation"]
```

### Phase Breakdown

1. **Architecture:** Finalize subsystem boundaries, thread separation between sensors and Streamlit UI, privacy guarantees, SQLite schema design, and test architecture (`docs/ARCHITECTURE.md`, `docs/TEST_PLAN.md`, `docs/IMPLEMENTATION_PLAN.md`).
2. **Shared Data Contracts:** Specify and freeze initial contracts in `docs/INTERFACES.md` and implement `src/blinkflow/models.py` and `src/blinkflow/config.py` (plus `requirements.txt` dependency pins). All three engineers review and agree on contracts before subsystem coding.
3. **Parallel Development:** Person 1, Person 2, and Person 3 build their assigned modules simultaneously in isolated ownership directories against `src/blinkflow/models.py` and `docs/INTERFACES.md`.
4. **Independent Testing:** Each engineer writes and runs mocked/hardware-independent `pytest` suites within their own `tests/` directory (`tests/vision/`, `tests/behaviour/`, `tests/intelligence/`, `tests/integration/` component tests).
5. **Git Submissions:** Each engineer verifies ownership boundaries, runs their test suite, commits clean incremental PRs/branches with exact test output, and merges reviewed subsystem work to the integration branch.
6. **Integration:** Person 3 wires `vision/adapter.py`, `behaviour/typing_monitor.py`, and `intelligence/` into `application/controller.py`, connects `storage/repository.py`, and mounts `dashboard/interface.py` + `dashboard/charts.py` in `app.py`.
7. **Full Testing:** Execute the full `pytest` suite (unit, integration, privacy, and failure suites) plus manual physical hardware verification (live camera, live `pynput` consent, live Streamlit UI) per `docs/TEST_PLAN.md`.
8. **Experimental Validation:** Run controlled, privacy-compliant local observational sessions to verify blink-rate tracking stability, head-pose responsiveness, personal baseline calibration convergence, break-prompt cadence, and system resource footprint—strictly adhering to [AGENTS.md](../AGENTS.md) scientific accuracy rules (no clinical diagnosis, no neck-fatigue claims, no availability assumptions from typing silence).

---

## 2. Independent vs. Dependent Work Matrix

### Tasks That Can Be Completed Independently

Once Phase 2 (`docs/INTERFACES.md` and `src/blinkflow/models.py`) is locked, the following work streams run **completely in parallel** with zero cross-team blocking:

| Engineer | Independent Tasks (No Cross-Team Waiting) |
| :--- | :--- |
| **Person 1 (Vision)** | • Implement `webcam.py` capture, status codes, and cleanup.<br>• Implement `face_tracker.py` MediaPipe `FaceLandmarker` wrapper and approximate head pose estimation.<br>• Implement `eye_analyzer.py` EAR/eye-aperture math, blink detection, and rolling blink rates.<br>• Implement `adapter.py` conversion to `models.py` vision snapshots.<br>• Write & run all `tests/vision/` unit tests using synthetic frames and mock MediaPipe outputs. |
| **Person 2 (Behaviour & Intelligence)** | • Implement `typing_monitor.py` opt-in `pynput` timing-only listener and consent gates.<br>• Implement `baseline.py` cold-start defaults and incremental personal baseline updates.<br>• Implement `behavioural_analyzer.py` multi-signal wellness assessment (and optional River adaptation).<br>• Implement `break_scheduler.py` cooldown, snooze, and adaptive break logic.<br>• Write & run all `tests/behaviour/` and `tests/intelligence/` unit tests using synthetic signal sequences. |
| **Person 3 (Application & Storage)** | • Implement `storage/repository.py` SQLite schema, migrations, and CRUD queries.<br>• Implement `dashboard/charts.py` Plotly figure builders using synthetic DataFrames.<br>• Implement `application/controller.py` thread orchestration, command queue, and state snapshots using mocked sensor providers.<br>• Implement `dashboard/interface.py` Streamlit layout and `app.py` entry point.<br>• Write & run component/mocked integration tests in `tests/integration/`. |

### Cross-Team Coordination Gates

- **Gate A (Phase 2 → Phase 3):** Person 1 and Person 2 review `docs/INTERFACES.md` and `src/blinkflow/models.py` authored by Person 3 before starting Phase 3.
- **Gate B (Phase 5 → Phase 6):** Person 1 and Person 2 complete Git submissions with passing independent `pytest` suites before Person 3 executes full subsystem wiring in `application/controller.py`.

---

## 3. Role-by-Role Implementation Plans

### 3.1 Person 1 — Computer Vision Engineer

#### Exact Files Owned
- `src/blinkflow/vision/__init__.py`
- `src/blinkflow/vision/webcam.py`
- `src/blinkflow/vision/face_tracker.py`
- `src/blinkflow/vision/eye_analyzer.py`
- `src/blinkflow/vision/adapter.py`
- `tests/vision/`

#### Implementation Sequence
1. Review `AGENTS.md`, `docs/ARCHITECTURE.md`, `docs/INTERFACES.md`, `src/blinkflow/models.py`, and `src/blinkflow/config.py`.
2. Implement `webcam.py`: safe `cv2.VideoCapture` lifecycle, frame read, hardware availability/permission error statuses, in-memory-only frame handling.
3. Implement `face_tracker.py`: MediaPipe Tasks `FaceLandmarker` setup from local `assets/` model path, landmark extraction, and approximate head orientation angles (pitch, yaw, roll).
4. Implement `eye_analyzer.py`: eye aperture / EAR calculation, blink state machine (closure duration filtering), rolling blink-rate computation, and `None`/`NaN` handling.
5. Implement `adapter.py`: map raw outputs into shared `models.py` vision snapshot contract and discard raw frame buffers.
6. Export clean package symbols in `src/blinkflow/vision/__init__.py`.
7. Author and run `tests/vision/` unit tests; perform manual physical webcam sanity checks.

#### Dependencies
- **Requires before Phase 3:** `docs/INTERFACES.md`, `src/blinkflow/models.py`, `src/blinkflow/config.py`, and pinned OpenCV/MediaPipe/NumPy versions in `requirements.txt` (from Person 3).
- **Local asset dependency:** MediaPipe `FaceLandmarker` `.task` model file placed in `assets/` (documented in `README.md` / `config.py`).

#### Deliverables
- Complete, type-annotated, docstring-documented `src/blinkflow/vision/` package.
- Hardware-independent `pytest` suite in `tests/vision/`.
- Physical webcam verification notes (blink detection, head-pose directionality, clean device release).

#### Testing Requirements
- Mocked unit tests for `webcam.py`, `face_tracker.py`, `eye_analyzer.py`, and `adapter.py`.
- Edge-case tests: no camera, busy camera, missing `.task` file, zero faces detected, occluded eyes, `NaN` landmarks.
- Privacy check: zero image files created on disk during vision pipeline execution.

#### Completion Criteria
- All `tests/vision/` tests pass without physical hardware.
- No files modified outside `src/blinkflow/vision/` and `tests/vision/`.
- Vision adapter produces valid `models.py` instances for active, occluded, and unavailable camera states.

#### Integration Requirements
- `vision/adapter.py` exposes a stable, non-blocking poll/step interface matching `docs/INTERFACES.md` so `application/controller.py` can run it inside a background worker thread without knowing MediaPipe or OpenCV internals.

---

### 3.2 Person 2 — Behaviour and Intelligence Engineer

#### Exact Files Owned
- `src/blinkflow/behaviour/__init__.py`
- `src/blinkflow/behaviour/typing_monitor.py`
- `src/blinkflow/intelligence/__init__.py`
- `src/blinkflow/intelligence/baseline.py`
- `src/blinkflow/intelligence/behavioural_analyzer.py`
- `src/blinkflow/intelligence/break_scheduler.py`
- `tests/behaviour/`
- `tests/intelligence/`

#### Implementation Sequence
1. Review `AGENTS.md`, `docs/ARCHITECTURE.md`, `docs/INTERFACES.md`, `src/blinkflow/models.py`, and `src/blinkflow/config.py`.
2. Implement `behaviour/typing_monitor.py`: explicit opt-in consent gate (`consent_granted` default `False`), `pynput` listener wrapper recording timestamps only, rolling IKI and active-second calculations, immediate stop/detach on consent revocation.
3. Implement `intelligence/baseline.py`: cold-start defaults, incremental updates from valid vision + typing measurements, `None`/`NaN` skipping, and serialization/restoration with `models.py` baseline structures.
4. Implement `intelligence/behavioural_analyzer.py`: baseline comparison across blink rate, eye closure, approximate head orientation drift, and typing cadence (plus optional River online model), supporting partial-sensor operation (vision-only or typing-only).
5. Implement `intelligence/break_scheduler.py`: adaptive break trigger rules, cooldown/snooze/dismissal handling, and neutral wellness messaging.
6. Export clean package symbols in `behaviour/__init__.py` and `intelligence/__init__.py`.
7. Author and run `tests/behaviour/` and `tests/intelligence/` unit tests.

#### Dependencies
- **Requires before Phase 3:** `docs/INTERFACES.md`, `src/blinkflow/models.py`, `src/blinkflow/config.py`, and pinned `pynput`/NumPy/Pandas/(optional River) entries in `requirements.txt` (from Person 3).
- **Independent of Person 1 code:** Uses shared `models.py` vision snapshot structures directly; does not import `src/blinkflow/vision/`.

#### Deliverables
- Complete, type-annotated, docstring-documented `src/blinkflow/behaviour/` and `src/blinkflow/intelligence/` packages.
- Hardware-independent `pytest` suites in `tests/behaviour/` and `tests/intelligence/`.

#### Testing Requirements
- Privacy tests verifying `typing_monitor.py` never starts without explicit consent and never records or exposes key characters, key names, or text buffers.
- Unit tests for cold-start calibration, baseline convergence, missing/`None`/`NaN` measurements, partial-sensor fallback, and break cooldown/snooze state transitions.
- Scientific-claim checks ensuring outputs avoid medical diagnoses and never infer availability from typing silence.

#### Completion Criteria
- All `tests/behaviour/` and `tests/intelligence/` tests pass without OS accessibility hooks or live keyboard input.
- No files modified outside `src/blinkflow/behaviour/`, `src/blinkflow/intelligence/`, `tests/behaviour/`, and `tests/intelligence/`.
- All public classes/functions conform strictly to `docs/INTERFACES.md`.

#### Integration Requirements
- `typing_monitor.py` exposes deterministic `start()`, `stop()`, `set_consent(bool)`, and `get_summary()` methods per `docs/INTERFACES.md`.
- `baseline.py`, `behavioural_analyzer.py`, and `break_scheduler.py` accept `models.py` snapshots cleanly and support periodic persistence of baseline state via `controller.py` → `repository.py`.

---

### 3.3 Person 3 — Application and Integration Engineer

#### Exact Files Owned
- `src/blinkflow/application/` (`__init__.py`, `controller.py`)
- `src/blinkflow/dashboard/` (`__init__.py`, `interface.py`, `charts.py`)
- `src/blinkflow/storage/` (`__init__.py`, `repository.py`)
- `src/blinkflow/models.py`
- `src/blinkflow/config.py`
- `app.py`
- `requirements.txt`
- `README.md`
- `docs/` (`ARCHITECTURE.md`, `INTERFACES.md`, `IMPLEMENTATION_PLAN.md`, `TEST_PLAN.md`)
- `tests/integration/`

#### Implementation Sequence
1. **Phase 1–2 (Foundation):** Finalize `docs/` (`ARCHITECTURE.md`, `TEST_PLAN.md`, `IMPLEMENTATION_PLAN.md`, `INTERFACES.md`), populate `requirements.txt`, and implement `src/blinkflow/models.py` and `src/blinkflow/config.py`.
2. **Phase 3 (Parallel Core):**
   - Implement `storage/repository.py`: SQLite schema (`sessions`, `telemetry_intervals`, `personal_baselines`, `break_events`), thread-safe read/write methods, and retention cleanup.
   - Implement `dashboard/charts.py`: Plotly trend/baseline/break charts tolerant of empty or sparse DataFrames.
   - Implement `application/controller.py`: lifecycle state machine, command queue, worker threads, lock-protected `AppStateSnapshot`, and mocked sensor injection support for early testing.
   - Implement `dashboard/interface.py` and `app.py`: Streamlit UI, privacy/consent toggles, pause/stop controls, break banner, and chart rendering separated from sensor threads.
3. **Phase 4 (Component Testing):** Write and run `tests/integration/` tests using temporary SQLite DBs and mocked Vision/Intelligence providers.
4. **Phase 6–8 (Integration & Validation):** Integrate Person 1 and Person 2 implementations, update `README.md` setup/run instructions, execute full `pytest` + manual hardware verification, and coordinate Phase 8 experimental validation.

#### Dependencies
- **Unblocks everyone in Phase 2:** `docs/INTERFACES.md`, `src/blinkflow/models.py`, `src/blinkflow/config.py`, and `requirements.txt`.
- **Requires for Phase 6 (Integration):** Merged, tested deliverables from Person 1 (`vision/`) and Person 2 (`behaviour/`, `intelligence/`).

#### Deliverables
- Shared contract specification (`docs/INTERFACES.md`) and implementations (`models.py`, `config.py`).
- Persistence (`storage/repository.py`), orchestration (`application/controller.py`), dashboard (`dashboard/interface.py`, `dashboard/charts.py`), and `app.py`.
- Reproducible `requirements.txt` and complete `README.md`.
- Full integration test suite in `tests/integration/`.

#### Testing Requirements
- `tests/integration/` tests for schema idempotency, repository CRUD, controller thread lifecycle (`Idle`/`Starting`/`Running`/`Degraded`/`Paused`/`Stopping`), command queue determinism, sensor/UI separation, and end-to-end mocked data flow.
- Privacy regression tests confirming zero disk images and zero keystroke capture without consent across the integrated controller.

#### Completion Criteria
- All `tests/integration/` and full-repo `pytest` suites pass after integration.
- `streamlit run app.py` launches cleanly in `Idle` state with no background camera/keyboard activity until explicitly started/consented by the user.
- Sensor loops remain isolated from Streamlit script reruns.

#### Integration Requirements
- Coordinate any required contract adjustments through `docs/INTERFACES.md` review before modifying `models.py`.
- Verify zero ownership conflicts during Phase 5 Git merges.

---

## 4. Phase 5–8 Execution Protocol

### Phase 5: Git Submissions
1. Each developer works on a feature branch scoped strictly to their owned directories (e.g., `feat/vision-pipeline`, `feat/intelligence-engine`, `feat/app-integration`).
2. Before opening a PR, each engineer runs their subsystem `pytest` command and confirms all checks pass with zero changes to unowned files.
3. PRs are reviewed for contract conformance (`docs/INTERFACES.md`), privacy compliance, and scientific accuracy before merging.

### Phase 6: Integration
1. Person 3 wires real `vision/`, `behaviour/`, and `intelligence/` implementations into `application/controller.py` in `app.py`.
2. Resolve any startup/config wiring or package import paths while preserving clean subsystem boundaries.

### Phase 7: Full Testing
1. Run the complete automated `pytest` suite across `tests/vision/`, `tests/behaviour/`, `tests/intelligence/`, and `tests/integration/`.
2. Execute the manual physical hardware checklist from `docs/TEST_PLAN.md` (webcam start/stop/release, live `pynput` consent toggle, live Streamlit dashboard updates and SQLite persistence).

### Phase 8: Experimental Validation
1. Conduct structured local validation runs (with participant consent and in-memory-only vision processing) across representative desk scenarios: normal reading, active typing, low-blink focus periods, intentional posture shifts, and break acceptance/snooze cycles.
2. Evaluate observable numerical behavior:
   - Blink-rate stability and false-positive/false-negative rates vs. manual blink counts.
   - Calibration convergence time and baseline stability across sessions.
   - Break-scheduler timing reasonableness and cooldown compliance.
   - CPU/memory overhead and UI responsiveness during sustained sessions.
3. Document findings strictly as observational wellness-assistant behavior—never claiming clinical accuracy, medical diagnosis, physiological neck fatigue measurement, or productivity guarantees.
