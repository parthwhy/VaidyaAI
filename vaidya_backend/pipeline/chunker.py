# pipeline/chunker.py — Orchestrates the full 30-second audio chunk pipeline
# Flow: base64 decode → WAV bytes → numpy PCM → VAD → Whisper (transcription) → Gemma (extraction)
import base64
import io
import time
import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import SAMPLE_RATE, MAX_CONTEXT_CHARS, VAD_THRESHOLD
from models.vad import SileroVAD
from pipeline.extractor import extract_from_chunk, empty_extractions
from pipeline.transcriber import transcribe_with_stats
from storage.session_store import get_or_create

# Single shared VAD instance (loads ONNX model once)
_vad: SileroVAD | None = None


def _get_vad() -> SileroVAD:
    global _vad
    if _vad is None:
        _vad = SileroVAD()
    return _vad


def process_chunk(session_id: str, chunk_index: int, audio_base64: str) -> dict:
    """
    Full pipeline for a single 30-second audio chunk.

    Args:
        session_id:   UUID from Android app
        chunk_index:  0-based sequence number
        audio_base64: base64-encoded WAV PCM-16 16kHz mono

    Returns:
        dict matching ChunkResponse schema (without session_id/chunk_index/processing_ms —
        those are added by the API layer)
    """
    # ── Step 1: Decode base64 → WAV bytes ─────────────────────────────────────
    try:
        wav_bytes = base64.b64decode(audio_base64)
    except Exception as e:
        raise ValueError(f"DECODE_ERROR: Failed to decode base64 audio: {e}")

    # ── Step 2: Parse WAV → numpy PCM float32 ────────────────────────────────
    try:
        audio_np = _wav_bytes_to_numpy(wav_bytes)
    except Exception as e:
        raise ValueError(f"DECODE_ERROR: Failed to parse WAV: {e}")

    # ── Step 3: VAD — check if there's speech ────────────────────────────────
    try:
        vad = _get_vad()
        speech_prob = vad.predict(audio_np)
    except FileNotFoundError:
        # VAD model not downloaded — let chunk through (fail open for demos)
        speech_prob = 1.0
    except Exception as e:
        raise RuntimeError(f"VAD_FAILED: {e}")

    if speech_prob < VAD_THRESHOLD:
        return {
            "vad_passed": False,
            "transcript": "",
            "extractions": empty_extractions(),
            "context_summary": "",
        }

    # ── Step 4: Whisper — transcribe Hindi speech to text ───────────────────
    transcript, whisper_secs = transcribe_with_stats(audio_np)
    print(f"[Whisper] Transcribed chunk {chunk_index} in {whisper_secs:.1f}s: {transcript[:80]}")

    if not transcript.strip():
        # Whisper found nothing despite VAD passing — treat as silent
        return {
            "vad_passed": False,
            "transcript": "",
            "extractions": empty_extractions(),
            "context_summary": "",
        }

    # ── Step 5: Gemma entity extraction from real transcript ─────────────────
    state = get_or_create(session_id)
    state.chunk_count = chunk_index + 1

    context = state.context_summary[-500:] if state.context_summary else ""
    entities = state.entity_registry[-20:]

    result = extract_from_chunk(
        text=transcript,
        context=context,
        entities=entities,
    )

    # ── Step 5: Update session state ─────────────────────────────────────────
    transcript = result.get("transcript", "")
    if transcript:
        state.transcripts.append(transcript)

    chunk_extractions = {
        "medications": result.get("medications", []),
        "instructions": result.get("instructions", []),
        "vitals": result.get("vitals", []),
        "followups": result.get("followups", []),
    }
    state.all_extractions.append(chunk_extractions)

    context_update = result.get("context_update", "")
    if context_update:
        state.context_summary = (state.context_summary + " " + context_update)[-MAX_CONTEXT_CHARS:]

    new_entities = result.get("new_entities", [])
    state.entity_registry.extend(new_entities)

    return {
        "vad_passed": True,
        "transcript": transcript,
        "extractions": chunk_extractions,
        "context_summary": state.context_summary[-200:],
    }


def _wav_bytes_to_numpy(wav_bytes: bytes) -> np.ndarray:
    """
    Parse raw WAV bytes into a float32 numpy array.
    Expects: PCM-16, 16kHz, mono (as specified in Integration Contract §5).
    """
    import soundfile as sf

    with io.BytesIO(wav_bytes) as buf:
        data, samplerate = sf.read(buf, dtype="float32")

    if samplerate != SAMPLE_RATE:
        raise ValueError(
            f"Expected {SAMPLE_RATE}Hz audio, got {samplerate}Hz. "
            "Android app must record at 16kHz."
        )

    # Ensure mono
    if data.ndim > 1:
        data = data.mean(axis=1)

    return data
