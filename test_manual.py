"""
VaidyaAI Manual Tester — test the full backend without the Android app.

Usage:
    python test_manual.py health          # check if server is up
    python test_manual.py text            # skip audio, send text directly to Gemma
    python test_manual.py silent          # send silent WAV → should get vad_passed: false
    python test_manual.py tone            # send sine tone WAV → VAD decision
    python test_manual.py wavfile <path>  # send a real WAV file you recorded yourself
    python test_manual.py session         # run a full 3-chunk fake session + end-session
    python test_manual.py demo            # full demo with sample Hindi doctor dialogue

Server must be running: python vaidya_backend/main.py
"""
import sys
import os
import base64
import json
import io
import time
import uuid
import numpy as np
import requests

# ── Config ────────────────────────────────────────────────────────────────────
SERVER = "http://localhost:8765"
SAMPLE_RATE = 16000

# ── Colours ───────────────────────────────────────────────────────────────────
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"


def header(title):
    print(f"\n{BOLD}{CYAN}{'━'*55}{RESET}")
    print(f"{BOLD}{CYAN}  {title}{RESET}")
    print(f"{BOLD}{CYAN}{'━'*55}{RESET}")


def ok(msg):   print(f"{GREEN}✓ {msg}{RESET}")
def warn(msg): print(f"{YELLOW}⚠ {msg}{RESET}")
def err(msg):  print(f"{RED}✗ {msg}{RESET}")
def info(msg): print(f"  {msg}")


# ── WAV helpers ───────────────────────────────────────────────────────────────

def make_silent_wav_b64(duration_s=30.0):
    """30 seconds of pure silence."""
    import soundfile as sf
    data = np.zeros(int(duration_s * SAMPLE_RATE), dtype=np.float32)
    buf = io.BytesIO()
    sf.write(buf, data, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode()


def make_tone_wav_b64(duration_s=30.0, freq=440.0):
    """30 seconds of a sine tone — loud enough to trigger VAD."""
    import soundfile as sf
    t = np.linspace(0, duration_s, int(duration_s * SAMPLE_RATE), endpoint=False)
    data = (0.7 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, data, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode()


def wav_file_to_b64(path):
    """Load a real WAV file and encode it."""
    import soundfile as sf
    data, sr = sf.read(path, dtype="float32")
    if sr != SAMPLE_RATE:
        warn(f"File is {sr}Hz, need 16000Hz. VAD/Gemma may reject it.")
    if data.ndim > 1:
        data = data.mean(axis=1)
    buf = io.BytesIO()
    sf.write(buf, data, sr, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode()


# ── API calls ─────────────────────────────────────────────────────────────────

def call_health():
    header("GET /health")
    try:
        r = requests.get(f"{SERVER}/health", timeout=5)
        data = r.json()
        ok(f"Status: {data['status']}")
        if data["gemma_loaded"]:
            ok(f"Gemma loaded: {data['model']}")
        else:
            warn("Gemma NOT loaded — run: ollama pull gemma4:e4b-it-q4_K_M")
        return True
    except Exception as e:
        err(f"Cannot reach server: {e}")
        print("  → Make sure server is running: python vaidya_backend/main.py")
        return False


def call_process_chunk(session_id, chunk_index, audio_b64, label="chunk"):
    """Send a chunk and pretty-print the result."""
    start = time.time()
    payload = {
        "session_id": session_id,
        "chunk_index": chunk_index,
        "audio_base64": audio_b64,
        "duration_ms": 30000,
    }
    r = requests.post(f"{SERVER}/process-chunk", json=payload, timeout=90)
    elapsed = time.time() - start

    print(f"\n  [{label}] HTTP {r.status_code} | {elapsed:.1f}s")

    if r.status_code != 200:
        err(f"Error: {r.json()}")
        return None

    data = r.json()
    if data["vad_passed"]:
        ok(f"VAD passed — speech detected")
        info(f"Transcript: {data['transcript'][:200]}")
        meds = data["extractions"]["medications"]
        if meds:
            ok(f"Medications found: {len(meds)}")
            for m in meds:
                info(f"  → {m['name']} {m.get('dosage','')} {m.get('frequency','')}")
        else:
            info("No medications extracted (try with real Hindi audio)")
        info(f"Context: {data['context_summary'][:100]}")
    else:
        warn("VAD passed=false — silence detected (no Gemma call made)")
        ok("Correct behaviour for silent audio ✓")

    if elapsed > 20:
        warn(f"Processing took {elapsed:.1f}s — over the 20s target!")
    else:
        ok(f"Processing time: {elapsed:.1f}s (under 20s target)")

    return data


def call_end_session(session_id):
    """Compile the full session and show prescription."""
    header("POST /end-session")
    start = time.time()
    r = requests.post(f"{SERVER}/end-session", json={"session_id": session_id}, timeout=120)
    elapsed = time.time() - start

    print(f"  HTTP {r.status_code} | {elapsed:.1f}s")
    if r.status_code != 200:
        err(f"Error: {r.json()}")
        return

    data = r.json()
    rx = data["prescription"]

    ok("Prescription compiled!")
    info(f"Complaint:  {rx.get('patient_complaint','(none)')}")
    info(f"Transcript: {data['full_transcript'][:200]}")

    meds = rx.get("medications", [])
    if meds:
        ok(f"Medications ({len(meds)}):")
        for m in meds:
            info(f"  • {m['name']} {m.get('dosage','')} — {m.get('frequency','')} {m.get('timing','')}")
            if m.get("hindi_instruction"):
                info(f"    Hindi: {m['hindi_instruction'][:80]}")
    else:
        warn("No medications in prescription (need real Hindi speech for this)")

    hindi = data.get("patient_summary_hindi", "")
    if hindi:
        ok("Hindi patient summary:")
        print(f"\n  {YELLOW}{hindi[:500]}{RESET}\n")
    else:
        warn("No Hindi summary generated")


# ── Test direct Gemma text extraction (skip audio entirely) ───────────────────

def test_text_direct():
    """
    Bypass audio — directly call the extractor with a Hindi doctor dialogue.
    This lets you test Gemma's extraction WITHOUT needing a microphone or WAV file.
    """
    header("Direct Gemma Text Extraction (no audio needed)")

    sys.path.insert(0, "vaidya_backend")
    from pipeline.extractor import extract_from_chunk

    # Sample Hindi doctor dialogues — paste your own here!
    sample_texts = [
        """
        Aapko 3 din se bukhaar hai. Temperature 101 degree hai.
        Main deta hoon Paracetamol 500mg, subah shaam khana khane ke baad lena.
        Ek aur dawa hai Azithromycin 500mg, ek tablet roz subah 5 din tak.
        Paani zyada peena, aaram karna. Teen din baad wapas aana.
        """,
        """
        BP 150/90 hai aaj. Thoda zyada hai.
        Amlodipine 5mg lena hoga, raat ko sote waqt.
        Namak kam khana, tel-masala band karna.
        Ek hafte baad BP check karne aana.
        Cigarette bilkul band karna.
        """,
    ]

    for i, text in enumerate(sample_texts, 1):
        print(f"\n{BOLD}--- Sample {i} ---{RESET}")
        print(f"  Input: {text.strip()[:100]}...")
        print("  Calling Gemma...")

        try:
            start = time.time()
            result = extract_from_chunk(text.strip())
            elapsed = time.time() - start

            ok(f"Gemma responded in {elapsed:.1f}s")
            info(f"Transcript: {result.get('transcript','')[:150]}")

            meds = result.get("medications", [])
            if meds:
                ok(f"Medications ({len(meds)}):")
                for m in meds:
                    info(f"  • {m.get('name')} {m.get('dosage','')} — {m.get('frequency','')} {m.get('timing','')}")
            else:
                warn("No medications extracted")

            vitals = result.get("vitals", [])
            if vitals:
                ok(f"Vitals: {vitals}")

            followups = result.get("followups", [])
            if followups:
                ok(f"Follow-ups: {followups}")

        except Exception as e:
            err(f"Gemma error: {e}")
            info("Is Ollama running? → ollama serve")


# ── Main router ───────────────────────────────────────────────────────────────

def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "help"

    if cmd == "health":
        call_health()

    elif cmd == "text":
        # Test Gemma extraction directly with text — NO audio, NO server needed
        test_text_direct()

    elif cmd == "silent":
        header("POST /process-chunk — Silent WAV")
        if not call_health(): return
        info("Generating 30s silence WAV...")
        b64 = make_silent_wav_b64()
        session = str(uuid.uuid4())
        call_process_chunk(session, 0, b64, "silent")

    elif cmd == "tone":
        header("POST /process-chunk — 440Hz Tone WAV")
        if not call_health(): return
        info("Generating 30s tone WAV...")
        b64 = make_tone_wav_b64()
        session = str(uuid.uuid4())
        call_process_chunk(session, 0, b64, "tone")

    elif cmd == "wavfile":
        if len(sys.argv) < 3:
            err("Usage: python test_manual.py wavfile <path_to_wav>")
            return
        path = sys.argv[2]
        if not os.path.exists(path):
            err(f"File not found: {path}")
            return
        header(f"POST /process-chunk — WAV File: {os.path.basename(path)}")
        if not call_health(): return
        info(f"Loading {path}...")
        b64 = wav_file_to_b64(path)
        session = str(uuid.uuid4())
        call_process_chunk(session, 0, b64, "real-audio")

    elif cmd == "session":
        header("Full Session Test — 3 Silent Chunks + end-session")
        if not call_health(): return
        session = str(uuid.uuid4())
        info(f"Session ID: {session}")
        b64 = make_silent_wav_b64()
        for i in range(3):
            header(f"Chunk {i}")
            call_process_chunk(session, i, b64, f"chunk-{i}")
        call_end_session(session)

    elif cmd == "demo":
        header("DEMO — Simulated Hindi Doctor Session")
        warn("This sends TONE audio (not real Hindi speech).")
        warn("Gemma will still respond but extraction may be empty.")
        warn("For real results, record yourself speaking Hindi and use: wavfile <path>")
        if not call_health(): return
        session = str(uuid.uuid4())
        info(f"Session ID: {session}")

        # Chunk 0: tone (simulates speech)
        header("Chunk 0 — Doctor speaking")
        b64 = make_tone_wav_b64(duration_s=30)
        call_process_chunk(session, 0, b64, "chunk-0")

        # Chunk 1: silence (pause in consultation)
        header("Chunk 1 — Silence (patient responding)")
        b64 = make_silent_wav_b64(duration_s=30)
        call_process_chunk(session, 1, b64, "chunk-1")

        # Chunk 2: tone again
        header("Chunk 2 — Doctor prescribing")
        b64 = make_tone_wav_b64(duration_s=30)
        call_process_chunk(session, 2, b64, "chunk-2")

        # End session
        call_end_session(session)

    else:
        print(__doc__)


if __name__ == "__main__":
    main()
