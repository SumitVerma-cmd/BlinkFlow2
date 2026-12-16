# AGENTS.md — BlinkFlow Development Instructions

Permanent project-wide engineering, privacy, scientific, and collaboration rules for **BlinkFlow**, an adaptive screen-wellness assistant. Every developer and AI coding agent working in this repository must follow these instructions without exception.

---

## 1. Project Overview

**Project:** BlinkFlow — an adaptive screen-wellness assistant.

### Team Roles

| Role | Responsibility |
| :--- | :--- |
| **Person 1** | Computer Vision Engineer |
| **Person 2** | Behaviour and Intelligence Engineer |
| **Person 3** | Application and Integration Engineer |

### Technology Stack

- **Language:** Python
- **Computer Vision:** OpenCV, MediaPipe Tasks API
- **Data & Computation:** NumPy, Pandas
- **Input Monitoring:** `pynput`
- **Dashboard & Visualization:** Streamlit, Plotly
- **Persistence:** SQLite
- **Testing:** `pytest`
- **Online / Adaptive Learning (Optional):** River

---

## 2. File Ownership Boundaries

Strict file ownership prevents merge conflicts and accidental interface breakage. Never modify files outside your assigned scope unless explicitly authorized by the owning engineer.

### Person 1 — Computer Vision Engineer
- `src/blinkflow/vision/`
- `tests/vision/`

### Person 2 — Behaviour and Intelligence Engineer
- `src/blinkflow/behaviour/`
- `src/blinkflow/intelligence/`
- `tests/behaviour/`
- `tests/intelligence/`

### Person 3 — Application and Integration Engineer
- `src/blinkflow/application/`
- `src/blinkflow/dashboard/`
- `src/blinkflow/storage/`
- `src/blinkflow/models.py`
- `src/blinkflow/config.py`
- `app.py`
- `requirements.txt`
- `README.md`
- `docs/`
- `tests/integration/`

---

## 3. Shared Data Contracts & Scope Discipline

- **Shared Data Contracts:** All three developers must adhere to the same shared data contracts defined in `src/blinkflow/models.py` and documented in `docs/INTERFACES.md`. Any proposed contract change must be documented, reviewed, and agreed upon before implementation.
- **Incremental Delivery:** Do not implement the entire application in one operation. Work in focused, verifiable increments aligned with the implementation plan (`docs/IMPLEMENTATION_PLAN.md`).

---

## 4. General Engineering Rules

1. **Use modular Python code.** Keep responsibilities cleanly separated across subsystems (`vision`, `behaviour`, `intelligence`, `application`, `dashboard`, `storage`, `utils`).
2. **Use type hints.** Annotate all function signatures, method parameters, return types, and dataclass/model fields.
3. **Use clear docstrings.** Provide concise, accurate docstrings for modules, classes, and public functions/methods.
4. **Handle missing measurements.** Gracefully handle `None`, `NaN`, dropped frames, occluded faces, or absent input events without crashing downstream pipelines.
5. **Handle unavailable hardware.** Gracefully handle missing, busy, or permission-denied webcams and input devices with clear status reporting and safe fallbacks.
6. **Write unit tests.** Add focused `pytest` unit tests for every module and edge case within your ownership directory.
7. **Do not invent function names.** Verify exact symbol names in existing code and interface specifications before calling or referencing them.
8. **Do not silently change public interfaces.** Any change to public classes, function signatures, return types, or shared models must be explicitly coordinated and documented in `docs/INTERFACES.md`.
9. **Do not modify files outside assigned ownership.** Respect team boundaries at all times.
10. **Do not replace working implementations without reviewing them.** Inspect existing logic and tests before modifying or refactoring working code.
11. **Verify all external APIs against official documentation.** Confirm exact class names, method signatures, and parameters (e.g., MediaPipe Tasks API, OpenCV, `pynput`, Streamlit, Plotly, River) before writing code.
12. **Never claim a test passed unless it was executed.** Only report test results that you directly ran and observed after your final edit, stating the exact command and scope.

---

## 5. Privacy Rules

BlinkFlow processes sensitive local signals. Privacy guarantees are non-negotiable:

- **Webcam frames remain in memory.** Process frames ephemerally and release references promptly.
- **Never save facial recordings.** Do not write raw images, cropped faces, or video streams to disk.
- **Never transmit webcam data externally.** No frames, landmarks, or derived biometric streams may leave the local machine.
- **Keyboard monitoring requires explicit consent.** Typing monitoring must be opt-in and disabled until the user grants explicit consent.
- **Never store typed characters or keyboard content.** Key values, strings, buffers, or reconstructed text must never be logged, persisted, or inspected beyond aggregate timing/activity metrics.
- **Only necessary numerical measurements may be retained.** Store only minimal aggregate/numerical telemetry (e.g., timestamps, blink rates, typing cadence summaries, break states) required for wellness functionality.
- **Users must be able to stop monitoring.** Provide immediate, reliable controls to pause or stop camera and keyboard monitoring at any time.

---

## 6. Scientific Accuracy & Claims Policy

BlinkFlow is a wellness-support tool, not a clinical or diagnostic device. All code, documentation, UI labels, and alerts must respect these boundaries:

- **Blink frequency is not a medical diagnosis.** Never diagnose dry eye syndrome, ocular disease, or medical conditions from blink counts or EAR values.
- **Head orientation is not a direct measurement of neck fatigue.** Treat head pose / tilt metrics strictly as approximate posture or orientation indicators, not physiological muscle fatigue measurements.
- **Typing inactivity does not prove availability.** A pause in keystrokes may mean reading, thinking, meetings, or stepping away—never assume user availability or idleness solely from typing silence.
- **Do not make unsupported productivity or health claims.** Present neutral, supportive wellness prompts and observable metrics without exaggerated medical or productivity guarantees.

---

## 7. Standard Development Workflow

Follow these nine steps for every task:

1. **Read `AGENTS.md`.** Confirm project rules, privacy constraints, and scientific boundaries.
2. **Read relevant architecture documents.** Check `docs/ARCHITECTURE.md`, `docs/INTERFACES.md`, `docs/IMPLEMENTATION_PLAN.md`, and `docs/TEST_PLAN.md`.
3. **Inspect existing code.** Review existing modules, models, and tests before making changes.
4. **Confirm file ownership.** Verify every file you plan to touch belongs to your assigned role.
5. **Implement only assigned functionality.** Keep changes tightly scoped to the current task and shared contracts.
6. **Write tests.** Add or update tests in your assigned `tests/` subdirectory.
7. **Run tests.** Execute `pytest` on the relevant test suite and verify behavior.
8. **Fix errors.** Resolve any failures, type issues, or edge-case bugs uncovered during testing.
9. **Report changed files and results.** Summarize modified files, exact test commands run, and observed outcomes.
