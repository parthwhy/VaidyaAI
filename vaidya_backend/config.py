# config.py — All constants for VaidyaAI Backend
# Do NOT modify these without updating the Integration Contract.

# Server
BACKEND_HOST = "0.0.0.0"
BACKEND_PORT = 8765

# Ollama
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL    = "gemma4:e4b-it-q4_K_M"
OLLAMA_TIMEOUT  = 60   # seconds — Gemma inference budget per chunk

# Audio (must match Android app's AudioRecord config exactly)
SAMPLE_RATE    = 16000  # Hz
CHUNK_DURATION = 30     # seconds
VAD_THRESHOLD  = 0.5   # speech probability — below this = silence, skip Gemma

# VAD model path (download before running)
# python -c "import requests; open('vaidya_backend/models/silero_vad.onnx','wb').write(requests.get('https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx').content)"
VAD_MODEL_PATH = "vaidya_backend/models/silero_vad.onnx"

# Session state limits
MAX_CONTEXT_CHARS = 2000   # rolling context summary cap
