# VaidyaAI Backend — v1 Requirements

## v1 Requirements

### Infrastructure & Scaffold (INFRA)
- [ ] **INFRA-01**: Project directory `vaidya_backend/` scaffolded with exact structure per Backend Brief
- [ ] **INFRA-02**: `requirements.txt` with exact pinned versions (fastapi==0.111.0, uvicorn==0.29.0, pydantic==2.7.0, etc.)
- [ ] **INFRA-03**: `config.py` with all constants: `BACKEND_HOST`, `BACKEND_PORT=8765`, `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `OLLAMA_TIMEOUT=60`, `SAMPLE_RATE=16000`, `CHUNK_DURATION=30`, `VAD_THRESHOLD=0.5`

### Models Layer (MODEL)
- [ ] **MODEL-01**: `models/gemma_client.py` — wraps Ollama REST `/api/generate` with timeout, `is_loaded()` health check
- [ ] **MODEL-02**: `models/vad.py` — loads `silero_vad.onnx`, accepts raw PCM numpy array, returns speech probability float

### Session Storage (SESSION)
- [ ] **SESSION-01**: `storage/session_store.py` — in-memory dict `{session_id: SessionState}`, `get_or_create(session_id)` helper
- [ ] **SESSION-02**: `SessionState` holds: `transcripts[]`, `all_extractions[]`, `context_summary str`, `entity_registry[]`

### Pipeline (PIPE)
- [ ] **PIPE-01**: `pipeline/chunker.py` — decode base64 → WAV bytes → numpy → VAD → if passed: Gemma transcribe+extract → update session state → return result dict
- [ ] **PIPE-02**: `pipeline/extractor.py` — Gemma prompt that returns JSON with `transcript`, `medications[]`, `instructions[]`, `vitals[]`, `followups[]`, `context_update`, `new_entities[]`; includes `safe_parse_json()` fallback
- [ ] **PIPE-03**: `pipeline/compiler.py` — merges all extractions across session, deduplicates medications by name, generates `hindi_instruction` per med, `hindi_text` per instruction, extracts chief complaint, returns full prescription dict
- [ ] **PIPE-04**: `pipeline/hindi.py` — `generate_hindi_summary(prescription)` using `HINDI_PROMPT_TEMPLATE`; outputs plain Devanagari Hindi only

### API Schemas (SCHEMA)
- [ ] **SCHEMA-01**: `schemas/api_schemas.py` — Pydantic v2 models: `ChunkRequest`, `EndSessionRequest`, `MedicationObject`, `InstructionObject`, `VitalObject`, `FollowupObject`, `ChunkResponse`, `EndSessionResponse`, `HealthResponse`

### API Endpoints (API)
- [ ] **API-01**: `GET /health` → `{"status":"ok","gemma_loaded":bool,"model":"gemma4:e4b-instruct-q4_K_M"}`
- [ ] **API-02**: `POST /process-chunk` → accepts `{session_id, chunk_index, audio_base64, duration_ms}` → returns transcript + extractions + context_summary + processing_ms (or `vad_passed:false` for silence)
- [ ] **API-03**: `POST /end-session` → accepts `{session_id}` → returns `{session_id, prescription, patient_summary_hindi, full_transcript}`

### Error Handling (ERR)
- [ ] **ERR-01**: Silent/bad audio → always HTTP 200, `vad_passed: false`, never crash
- [ ] **ERR-02**: Gemma errors → HTTP 500 with `{error, code: "GEMMA_TIMEOUT|VAD_FAILED|DECODE_ERROR", chunk_index}`
- [ ] **ERR-03**: `process_chunk` exceptions → caught, formatted, raised as HTTP 500

### Tests (TEST)
- [ ] **TEST-01**: `tests/test_pipeline.py` — test `process_chunk` with real Hindi WAV → non-empty transcript
- [ ] **TEST-02**: Test with 30s silent WAV → `vad_passed: false`
- [ ] **TEST-03**: Test `compile_session` after 3 chunks → prescription with Hindi text (Devanagari)
- [ ] **TEST-04**: `GET /health` when Ollama up → `gemma_loaded: true`

## v2 Requirements (Deferred)

- Persistent session storage (SQLite or Redis)
- Authentication/API key protection
- Multi-language support (Marathi, Tamil, etc.)
- Streaming response for real-time chunk updates
- Docker containerization for easier deployment
- Structured logging with request IDs

## Out of Scope

- Android/Kotlin code — Frontend Agent's responsibility
- Cloud deployment / production infra
- User management / doctor accounts
- Multiple concurrent clients at scale

## Traceability

| REQ-ID | Phase |
|--------|-------|
| INFRA-01 to INFRA-03 | Phase 1 |
| MODEL-01 to MODEL-02 | Phase 2 |
| SESSION-01 to SESSION-02 | Phase 2 |
| SCHEMA-01 | Phase 2 |
| PIPE-01 to PIPE-04 | Phase 3 |
| API-01 to API-03 | Phase 4 |
| ERR-01 to ERR-03 | Phase 4 |
| TEST-01 to TEST-04 | Phase 5 |
