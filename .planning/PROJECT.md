# VaidyaAI Backend

## What This Is

A Python FastAPI backend server that powers a real-time doctor-patient conversation AI for rural India. A doctor speaks; every 30 seconds of audio is sent from an Android app to this laptop-hosted server, which transcribes the Hindi speech, extracts medical entities (medications, vitals, instructions, follow-ups) using Gemma 4 via Ollama, and at session end generates a structured prescription + patient-friendly plain Hindi summary. Built for the Kaggle Gemma 4 Hackathon 2026.

## Core Value

**The ONE thing that must work:** A 30-second audio chunk of a doctor speaking in Hindi goes in → structured medication list + plain Hindi patient instructions come out, in under 20 seconds.

## Context

- **Project:** VaidyaAI — Doc 2 of 3 (Backend Agent)
- **Hackathon:** Kaggle Gemma 4 Hackathon 2026
- **Stack:** Python · FastAPI · Gemma 4 (via Ollama) · Silero VAD · ONNX Runtime
- **Server:** Runs on a laptop at 0.0.0.0:8765
- **Client:** Android app (separate team — we never touch Kotlin)
- **Integration:** Defined strictly by `Doc1_Integration_Contract.pdf` — every endpoint must match exactly
- **Model:** `gemma4:e4b-instruct-q4_K_M` via `http://localhost:11434`

## Constraints

- Must match the Integration Contract exactly — no deviations in request/response schemas
- VAD runs on backend (Silero, ONNX), never on the phone
- Audio: WAV PCM-16, 16kHz, mono, 30s chunks, base64-encoded
- All state is in-memory (no DB for MVP)
- Must process 30s audio → JSON in < 20 seconds end-to-end
- No Android/Kotlin code — pure Python backend only

## Requirements

### Validated

(None yet — ship to validate)

### Active

- [ ] **INFRA-01**: Project scaffolded with exact folder structure from spec
- [ ] **INFRA-02**: All dependencies pinned to exact versions in requirements.txt
- [ ] **INFRA-03**: `config.py` with all constants (host, port, Ollama URL, model, thresholds)
- [ ] **MODEL-01**: `GemmaClient` wrapper hitting Ollama REST API with timeout handling
- [ ] **MODEL-02**: `SileroVAD` wrapper using ONNX runtime, returns speech probability
- [ ] **SESSION-01**: In-memory session store keyed by UUID, holds transcripts + extractions + context
- [ ] **PIPE-01**: `chunker.py` — orchestrates decode → VAD → Gemma inference → extraction per chunk
- [ ] **PIPE-02**: `extractor.py` — prompt-engineered structured extraction (meds, vitals, instructions, followups)
- [ ] **PIPE-03**: `compiler.py` — end-of-session merge, dedup medications, compile prescription
- [ ] **PIPE-04**: `hindi.py` — generate plain Hindi (Devanagari) explanations via Gemma
- [ ] **API-01**: `GET /health` returns `{status, gemma_loaded, model}`
- [ ] **API-02**: `POST /process-chunk` — accepts base64 WAV, returns transcript + extractions
- [ ] **API-03**: `POST /end-session` — compiles and returns full prescription + Hindi summary
- [ ] **SCHEMA-01**: Pydantic schemas matching Integration Contract exactly (MedicationObject, InstructionObject, VitalObject, FollowupObject)
- [ ] **ERR-01**: Backend never crashes on bad audio — always return HTTP 200 with `vad_passed: false`
- [ ] **ERR-02**: All 500 errors return structured JSON with `error`, `code`, `chunk_index`
- [ ] **TEST-01**: Test pipeline with real WAV file of Hindi speech
- [ ] **TEST-02**: Test with silent WAV — must return `vad_passed: false`
- [ ] **TEST-03**: POST /end-session after 3 chunks returns full prescription with Hindi text

### Out of Scope

- Android/Kotlin code — that is the Frontend Agent's responsibility
- Database persistence — in-memory only for MVP
- Authentication/API keys — open API for hackathon
- Multi-language support beyond Hindi
- Production deployment / Docker / cloud hosting

## Key Decisions

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| VAD on backend | Keeps Android app simple; Silero Python libs mature; reduces APK size | Implemented in `models/vad.py` |
| Ollama for Gemma | Local inference, no API cost, matches hackathon constraints | `models/gemma_client.py` |
| In-memory session state | No DB needed for MVP hackathon demo | `storage/session_store.py` |
| Silero VAD via ONNX | Lightweight, no PyTorch audio dep on inference path | `onnxruntime==1.17.3` |

## Evolution

This document evolves at phase transitions and milestone boundaries.

**After each phase transition:**
1. Requirements invalidated? → Move to Out of Scope with reason
2. Requirements validated? → Move to Validated with phase reference
3. New requirements emerged? → Add to Active
4. Decisions to log? → Add to Key Decisions

---
*Last updated: 2026-04-21 after initialization*
