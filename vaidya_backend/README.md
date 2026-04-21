# VaidyaAI Backend

Real-time doctor-patient Hindi speech → structured prescription AI.
Built for the **Kaggle Gemma 4 Hackathon 2026**.

## What it does

A doctor speaks Hindi with a patient. Every 30 seconds, the Android app sends audio to this server. The server:
1. Runs **Silero VAD** — checks if there's real speech (skips silence)
2. Calls **Gemma 4** (via Ollama) — transcribes Hindi + extracts medications, vitals, instructions
3. At session end — compiles a full prescription + generates **plain Hindi patient summary**

## Setup

### 1. Install Ollama
```bash
# Linux/Mac
curl -fsSL https://ollama.ai/install.sh | sh

# Windows — download from https://ollama.ai
```

### 2. Pull the Gemma model (~2.5GB, takes ~15 mins)
```bash
ollama pull gemma4:e4b-instruct-q4_K_M
```

### 3. Download Silero VAD model
```bash
# Linux/Mac
wget https://github.com/snakers4/silero-vad/raw/master/files/silero_vad.onnx -O models/silero_vad.onnx

# Windows (PowerShell)
Invoke-WebRequest -Uri "https://github.com/snakers4/silero-vad/raw/master/files/silero_vad.onnx" -OutFile "models\silero_vad.onnx"
```

### 4. Install Python dependencies
```bash
# CPU-only PyTorch (required separately)
pip install torch==2.2.2 torchaudio==2.2.2 --index-url https://download.pytorch.org/whl/cpu

# All other deps
pip install -r requirements.txt
```

### 5. Run the server
```bash
python main.py
```
Server starts on `0.0.0.0:8765`.

### 6. Find your laptop IP (for Android app)
```bash
# Windows
ipconfig | findstr IPv4

# Mac/Linux
ifconfig | grep "inet "
```
Hardcode the `192.168.x.x` IP in the Android app.

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Check if backend + Gemma are ready |
| POST | `/process-chunk` | Send 30s audio chunk, get transcript + extractions |
| POST | `/end-session` | Compile full prescription + Hindi summary |

Full schema: see `schemas/api_schemas.py` and `Doc1_Integration_Contract.pdf`.

---

## Audio Format (non-negotiable)

| Property | Value |
|----------|-------|
| Format | WAV (PCM-16) |
| Sample rate | 16000 Hz |
| Channels | Mono |
| Chunk duration | 30 seconds |
| Encoding | base64 |

---

## Running Tests

```bash
# Unit tests (no Ollama needed)
pytest tests/ -v

# With Ollama running — full integration tests
pytest tests/ -v --integration
```

---

## Definition of Done

- [ ] `GET /health` → `gemma_loaded: true`
- [ ] `POST /process-chunk` with silent WAV → `vad_passed: false`
- [ ] `POST /process-chunk` with Hindi WAV → non-empty transcript
- [ ] `POST /end-session` after 3 chunks → prescription with `medications` array
- [ ] `patient_summary_hindi` contains Devanagari characters (Hindi text)
- [ ] Full pipeline: 30s audio in → JSON out in **under 20 seconds**

---

## Project Structure

```
vaidya_backend/
├── main.py                  # FastAPI server (port 8765)
├── config.py                # All constants
├── requirements.txt         # Pinned dependencies
├── models/
│   ├── gemma_client.py      # Ollama API wrapper
│   └── vad.py               # Silero VAD (ONNX)
├── pipeline/
│   ├── chunker.py           # Per-chunk orchestrator
│   ├── extractor.py         # Gemma extraction prompt
│   ├── compiler.py          # End-of-session compiler
│   └── hindi.py             # Hindi text generation
├── storage/
│   └── session_store.py     # In-memory session state
├── schemas/
│   └── api_schemas.py       # Pydantic models
└── tests/
    └── test_pipeline.py     # Test suite
```
