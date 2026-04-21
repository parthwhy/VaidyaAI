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

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import SAMPLE_RATE

# Model is cached at: ~/.cache/huggingface/hub/ after first download
WHISPER_MODEL_SIZE = os.environ.get("WHISPER_MODEL", "base")

# Lazy-loaded singleton
_model = None


def _get_model():
    global _model
    if _model is None:
        from faster_whisper import WhisperModel
        print(f"[Whisper] Loading '{WHISPER_MODEL_SIZE}' model (first run = auto-download)...")
        _model = WhisperModel(
            WHISPER_MODEL_SIZE,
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

    # faster-whisper needs float32 in [-1.0, 1.0]
    if audio.dtype != np.float32:
        audio = audio.astype(np.float32)
    if np.abs(audio).max() > 1.0:
        audio = audio / 32768.0

    segments, info = model.transcribe(
        audio,
        language="hi",              # Force Hindi — avoids mis-detection
        beam_size=3,                # Reduced from 5 → faster, still accurate
        best_of=3,
        temperature=0.0,            # Greedy decoding — deterministic, faster
        vad_filter=True,            # Built-in VAD — extra safety on silent sections
        vad_parameters={
            "min_silence_duration_ms": 500,
        },
        word_timestamps=False,      # Not needed for our use case
        condition_on_previous_text=True,  # Better continuity across chunks
        initial_prompt=(
            "यह एक डॉक्टर और मरीज़ की बातचीत है। "
            "डॉक्टर दवाइयाँ, खुराक और सेहत की सलाह दे रहे हैं। "
            "Doctor is prescribing medicines. Medical consultation in Hindi."
        ),  # Primes Whisper with medical context → better accuracy on drug names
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
