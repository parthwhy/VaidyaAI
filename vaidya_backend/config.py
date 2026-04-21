# config.py — All constants for VaidyaAI Backend
# Do NOT modify these without updating the Integration Contract.
import os

# Directory this file lives in (vaidya_backend/)
_HERE = os.path.dirname(os.path.abspath(__file__))

# Server
BACKEND_HOST = "0.0.0.0"
BACKEND_PORT = 8765

# Ollama
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL    = "gemma4:e2b"
OLLAMA_TIMEOUT  = 180  # seconds — CPU inference budget (thinking disabled = 3-5x faster)

# Audio (must match Android app's AudioRecord config exactly)
SAMPLE_RATE    = 16000  # Hz
CHUNK_DURATION = 30     # seconds
VAD_THRESHOLD  = 0.5   # speech probability — below this = silence, skip Gemma

# VAD model path — absolute so it works regardless of launch directory
# Download: see README.md
VAD_MODEL_PATH = os.path.join(_HERE, "models", "silero_vad.onnx")

# Session state limits
MAX_CONTEXT_CHARS = 2000   # rolling context summary cap
