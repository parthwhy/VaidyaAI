import sys
import os
import uuid
import io
import time

# Fix Windows terminal UnicodeEncodeError for Hindi characters
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

sys.path.insert(0, os.path.join(os.getcwd(), "vaidya_backend"))

from pipeline.transcriber import transcribe_with_stats
from pipeline.extractor import extract_from_chunk
from pipeline.compiler import _batch_end_session
from config import SAMPLE_RATE
from faster_whisper.audio import decode_audio

def test_mp3():
    audio_path = "vaidya_backend/audio.mp3"
    print(f"Loading {audio_path}...")
    
    # Load and resample to 16kHz Mono using faster-whisper's built-in decoder
    audio_data = decode_audio(audio_path, sampling_rate=SAMPLE_RATE)
    print(f"Decoded to {SAMPLE_RATE}Hz Mono: {audio_data.shape}")
    
    print("\n--- Bypassing VAD: Running Whisper directly ---")
    start = time.time()
    transcript, whisper_secs = transcribe_with_stats(audio_data)
    print(f"Time taken (Whisper): {whisper_secs:.2f}s")
    print(f"Transcript:\n{transcript}\n")
    
    if not transcript.strip():
        print("Whisper could not detect any words either. The audio might be too quiet or not speech.")
        return

    print("--- Running Gemma Extraction ---")
    start = time.time()
    extracted = extract_from_chunk(transcript)
    elapsed = time.time() - start
    print(f"Time taken (Gemma): {elapsed:.2f}s")
    print(f"Extracted Data:\n{extracted}\n")

    print("--- Running Compiler (Final Hindi Summary) ---")
    start = time.time()
    final = _batch_end_session(
        transcript=transcript,
        medications=extracted.get("medications", []),
        instructions=extracted.get("instructions", []),
        vitals=extracted.get("vitals", []),
        followups=extracted.get("followups", [])
    )
    elapsed = time.time() - start
    print(f"Time taken (Compiler): {elapsed:.2f}s")
    print(f"Final Patient Summary:\n{final.get('patient_summary_hindi')}")

if __name__ == "__main__":
    test_mp3()

