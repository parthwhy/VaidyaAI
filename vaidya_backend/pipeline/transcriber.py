# pipeline/transcriber.py — Hindi speech-to-text using faster-whisper
# faster-whisper uses CTranslate2 — ~4x faster than original whisper on CPU
#
# Model download happens automatically on first run:
#   tiny   → ~75 MB  | ~5-8s  per 30s chunk  | decent Hindi
#   base   → ~145 MB | ~8-12s per 30s chunk  | good Hindi  ← DEFAULT
#   small  → ~460 MB | ~15-20s per 30s chunk | best Hindi accuracy
#
# Total budget with `base`: ~12s transcription + ~30s Gemma = ~42s (close to target)
# For production with GPU: switch to `small` for much better accuracy
import os
import numpy as np
import sys

# Get the root path of the project (VaidyaAi -Backend)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VAANI_MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "vaani-hindi-ct2")

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import SAMPLE_RATE

# Lazy-loaded singleton
_model = None


def _get_model():
    global _model
    if _model is None:
        from faster_whisper import WhisperModel
        print(f"[Whisper] Loading Vaani model from {VAANI_MODEL_PATH}...")
        
        # Ensure the model exists before trying to load it
        if not os.path.exists(VAANI_MODEL_PATH):
            raise FileNotFoundError(
                f"Vaani model not found at {VAANI_MODEL_PATH}. "
                "Please run the ct2-transformers-converter command first."
            )
            
        _model = WhisperModel(
            VAANI_MODEL_PATH,
            device="cpu",
            compute_type="int8",   # int8 = 2x faster on CPU, minimal accuracy loss
        )
        print(f"[Whisper] Model loaded.")
    return _model


def transcribe(audio: np.ndarray) -> str:
    """
    Transcribe a Hindi audio chunk to text.

    Args:
        audio: float32 numpy array, 16kHz mono, shape (N,)

    Returns:
        str: Transcribed Hindi text (Devanagari + Romanised Hindi mix — normal)
             Empty string if nothing was detected.
    """
    model = _get_model()

    # Preprocessing 1: Convert to float32
    if audio.dtype != np.float32:
        audio = audio.astype(np.float32)
    
    # Preprocessing 2: Normalize to [-1.0, 1.0] max amplitude
    # (If it was int16, this inherently scales it down too)
    max_amp = np.abs(audio).max()
    if max_amp > 0:
        audio = audio / max_amp
        
    # Preprocessing 3: Simple Noise Gate
    # Zero out background static that is less than 5% of the max volume
    # This prevents Whisper from trying to transcribe air conditioners/hissing
    audio[np.abs(audio) < 0.05] = 0.0

    segments, info = model.transcribe(
        audio,
        language="hi",              # Force Hindi — avoids mis-detection
        task="transcribe",
        beam_size=1,                # fastest, good enough for Vaani
        best_of=1,                  # match beam_size
        temperature=0.0,            # Greedy decoding — deterministic, faster
        vad_filter=True,            # Built-in VAD — extra safety on silent sections
        vad_parameters={
            "min_silence_duration_ms": 500,
        },
        word_timestamps=False,      # Not needed for our use case
        condition_on_previous_text=True,  # Re-enabled: Vaani uses initial_prompt to prevent loops
        initial_prompt="यह एक डॉक्टर और मरीज़ की बातचीत है। दवाइयाँ, बीमारी, इलाज।" # Vaani optimized prompt
    )

    transcript = " ".join(seg.text.strip() for seg in segments).strip()
    return transcript


def transcribe_with_stats(audio: np.ndarray) -> tuple[str, float]:
    """Returns (transcript, detected_language_probability)."""
    import time
    start = time.time()
    text = transcribe(audio)
    elapsed = time.time() - start
    return text, elapsed
