# VaidyaAI Backend — Roadmap

## Overview

**5 phases** | **22 requirements mapped** | All v1 requirements covered ✓

| # | Phase | Goal | Requirements | Success Criteria |
|---|-------|------|--------------|-----------------|
| 1 | Project Scaffold | Create folder structure, config, and pinned deps | INFRA-01, INFRA-02, INFRA-03 | 3 |
| 2 | Models & Session Layer | Gemma client, Silero VAD, session store, schemas | MODEL-01, MODEL-02, SESSION-01, SESSION-02, SCHEMA-01 | 3 |
| 3 | Pipeline Core | Audio→VAD→Gemma→Extraction→Hindi pipeline | PIPE-01, PIPE-02, PIPE-03, PIPE-04 | 4 |
| 4 | API Server | FastAPI app, 3 endpoints, error handling | API-01, API-02, API-03, ERR-01, ERR-02, ERR-03 | 4 |
| 5 | Integration Tests | Test with real and silent audio, verify DoD | TEST-01, TEST-02, TEST-03, TEST-04 | 4 |

---

## Phase Details

### Phase 1: Project Scaffold
**Goal:** Create the exact project structure specified in Doc2 with all dependencies pinned and constants configured. After this phase the repo skeleton exists and can be imported.

**Requirements:** INFRA-01, INFRA-02, INFRA-03

**Success Criteria:**
1. `vaidya_backend/` directory exists with all specified subdirectories
2. `.venv\Scripts\pip install -r vaidya_backend/requirements.txt` completes without errors
3. `python -c "from config import BACKEND_HOST, BACKEND_PORT; print(BACKEND_PORT)"` prints `8765`

---

### Phase 2: Models & Session Layer
**Goal:** Implement the Gemma client (Ollama wrapper), Silero VAD (ONNX), in-memory session store, and Pydantic schemas — all the building blocks the pipeline depends on.

**Requirements:** MODEL-01, MODEL-02, SESSION-01, SESSION-02, SCHEMA-01

**Success Criteria:**
1. `GemmaClient().is_loaded()` returns True when Ollama is running with the model pulled
2. `SileroVAD().predict(silent_audio)` returns probability < 0.5
3. `get_or_create("abc")` creates a new `SessionState`; calling again returns same object

---

### Phase 3: Pipeline Core
**Goal:** Wire the full audio processing pipeline: base64 decode → WAV → VAD → Gemma transcript+extract → session state update → Hindi generation → end-of-session compiler.

**Requirements:** PIPE-01, PIPE-02, PIPE-03, PIPE-04

**Success Criteria:**
1. `process_chunk(session_id, 0, base64_hindi_audio)` returns `vad_passed: true` + non-empty transcript
2. `process_chunk(session_id, 0, base64_silent_audio)` returns `vad_passed: false`
3. After 3 chunks, `compile_session(session_id)` returns dict with `medications` array populated
4. `generate_hindi_summary(prescription)` returns a string containing Devanagari characters

---

### Phase 4: API Server
**Goal:** Wrap the pipeline in a FastAPI server exposing all 3 Integration Contract endpoints with correct error handling. Server must be reachable from the Android app on the local network.

**Requirements:** API-01, API-02, API-03, ERR-01, ERR-02, ERR-03

**Success Criteria:**
1. `GET /health` returns `{"status":"ok","gemma_loaded":true,"model":"gemma4:e4b-instruct-q4_K_M"}`
2. `POST /process-chunk` with silent audio → HTTP 200, `vad_passed: false`
3. `POST /process-chunk` with Hindi audio → HTTP 200, `vad_passed: true`, non-empty transcript
4. `POST /end-session` → HTTP 200, prescription object with `patient_summary_hindi` containing Hindi text

---

### Phase 5: Integration Tests
**Goal:** Write and run the test suite validating the Definition of Done from the spec. All 6 DoD checks must pass.

**Requirements:** TEST-01, TEST-02, TEST-03, TEST-04

**Success Criteria:**
1. `pytest tests/ -v` passes all test cases
2. Silent WAV → `vad_passed: false` confirmed in test
3. Hindi speech WAV → non-empty transcript + medications extracted
4. Full pipeline: 30s audio in → JSON out in under 20 seconds

---

## Build Order Rationale

1. **Scaffold first** — ensures everything can be imported cleanly
2. **Models + Session** — foundation everything else calls into  
3. **Pipeline** — the core value; tests model+session integration
4. **API** — thin wrapper over the pipeline; easy once pipeline works
5. **Tests** — validate the full stack end-to-end before handoff
