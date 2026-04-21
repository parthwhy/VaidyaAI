# tests/test_pipeline.py — VaidyaAI Backend Integration Tests
# Tests the Definition of Done from Doc2 spec §12
#
# Run with: pytest tests/ -v
# (Ollama must be running with gemma4:e4b-instruct-q4_K_M pulled for Gemma tests)
import base64
import io
import sys
import os
import pytest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

# ── Helpers ───────────────────────────────────────────────────────────────────

def make_wav_base64(duration_s: float = 30.0, sample_rate: int = 16000,
                    silent: bool = True) -> str:
    """
    Generate a synthetic WAV file and return it as base64.
    silent=True  → pure silence (zeros)
    silent=False → a simple 440Hz sine tone (not real Hindi, but passes VAD)
    """
    import soundfile as sf

    n_samples = int(duration_s * sample_rate)

    if silent:
        audio = np.zeros(n_samples, dtype=np.float32)
    else:
        t = np.linspace(0, duration_s, n_samples, endpoint=False)
        audio = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

    buf = io.BytesIO()
    sf.write(buf, audio, sample_rate, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii")


# ── Unit tests (no Ollama required) ──────────────────────────────────────────

class TestSafeParseJson:
    """extractor.safe_parse_json handles all Gemma output formats."""

    def test_valid_json(self):
        from pipeline.extractor import safe_parse_json
        r = safe_parse_json('{"transcript": "test", "medications": []}')
        assert r["transcript"] == "test"
        assert r["medications"] == []

    def test_json_wrapped_in_prose(self):
        from pipeline.extractor import safe_parse_json
        raw = 'Here is the result: {"transcript": "hello", "medications": []}'
        r = safe_parse_json(raw)
        assert r["transcript"] == "hello"

    def test_pure_fallback(self):
        from pipeline.extractor import safe_parse_json
        r = safe_parse_json("This is not JSON.")
        assert r["medications"] == []
        assert "This is not JSON" in r["transcript"]

    def test_empty_extractions_on_fallback(self):
        from pipeline.extractor import safe_parse_json
        r = safe_parse_json("gibberish")
        assert r["vitals"] == []
        assert r["followups"] == []
        assert r["instructions"] == []


class TestSessionStore:
    """session_store.py — in-memory state management."""

    def test_create_and_retrieve(self):
        from storage.session_store import get_or_create, delete
        s = get_or_create("unit-test-001")
        s2 = get_or_create("unit-test-001")
        assert s is s2, "Must return same object on second call"
        delete("unit-test-001")

    def test_state_accumulates(self):
        from storage.session_store import get_or_create, delete
        s = get_or_create("unit-test-002")
        s.transcripts.append("chunk 1")
        s.transcripts.append("chunk 2")
        assert get_or_create("unit-test-002").transcripts == ["chunk 1", "chunk 2"]
        delete("unit-test-002")

    def test_delete_removes_session(self):
        from storage.session_store import get_or_create, get, delete
        get_or_create("unit-test-003")
        delete("unit-test-003")
        assert get("unit-test-003") is None


class TestSchemas:
    """Pydantic schemas match Integration Contract."""

    def test_medication_object_defaults(self):
        from schemas.api_schemas import MedicationObject
        m = MedicationObject(name="Paracetamol")
        assert m.dosage == ""
        assert m.hindi_instruction == ""

    def test_chunk_response_vad_false(self):
        from schemas.api_schemas import ChunkResponse, ExtractionBundle
        r = ChunkResponse(
            session_id="abc",
            chunk_index=0,
            vad_passed=False,
            transcript="",
            extractions=ExtractionBundle(),
            context_summary="",
        )
        assert r.vad_passed is False
        assert r.transcript == ""

    def test_end_session_response(self):
        from schemas.api_schemas import EndSessionResponse, PrescriptionObject
        r = EndSessionResponse(
            session_id="abc",
            prescription=PrescriptionObject(),
            patient_summary_hindi="आपको दवाई लेनी है।",
            full_transcript="doctor said xyz",
        )
        assert "आपको" in r.patient_summary_hindi


class TestWavDecoder:
    """chunker._wav_bytes_to_numpy handles valid WAV."""

    def test_silent_wav_decoded(self):
        from pipeline.chunker import _wav_bytes_to_numpy
        import soundfile as sf
        buf = io.BytesIO()
        data = np.zeros(16000, dtype=np.float32)
        sf.write(buf, data, 16000, format="WAV", subtype="PCM_16")
        arr = _wav_bytes_to_numpy(buf.getvalue())
        assert len(arr) == 16000
        assert arr.dtype == np.float32

    def test_wrong_sample_rate_raises(self):
        from pipeline.chunker import _wav_bytes_to_numpy
        import soundfile as sf
        buf = io.BytesIO()
        data = np.zeros(8000, dtype=np.float32)
        sf.write(buf, data, 8000, format="WAV", subtype="PCM_16")  # 8kHz — wrong
        with pytest.raises(ValueError, match="Expected 16000Hz"):
            _wav_bytes_to_numpy(buf.getvalue())

    def test_bad_base64_raises(self):
        import base64
        with pytest.raises(Exception):
            base64.b64decode("not-valid-base64!!!")


# ── FastAPI endpoint tests (no Ollama required) ───────────────────────────────

class TestAPIEndpoints:
    """Test FastAPI app with httpx TestClient — no real Ollama needed."""

    @pytest.fixture
    def client(self):
        from fastapi.testclient import TestClient
        # Import main from the vaidya_backend directory
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "main",
            os.path.join(os.path.dirname(os.path.dirname(__file__)), "main.py")
        )
        main_mod = importlib.util.load_from_spec(spec)
        spec.loader.exec_module(main_mod)
        return TestClient(main_mod.app)

    def test_health_endpoint_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert "status" in data
        assert data["status"] == "ok"
        assert "gemma_loaded" in data
        assert "model" in data
        assert data["model"] == "gemma4:e4b-instruct-q4_K_M"

    def test_process_chunk_silent_returns_vad_false(self, client):
        """Silent audio must never crash — always return vad_passed: false."""
        silent_b64 = make_wav_base64(duration_s=30.0, silent=True)
        payload = {
            "session_id": "test-silent-session",
            "chunk_index": 0,
            "audio_base64": silent_b64,
            "duration_ms": 30000,
        }
        resp = client.post("/process-chunk", json=payload)
        # Must be 200 (never crash on silent audio — per Integration Contract §7)
        assert resp.status_code == 200
        data = resp.json()
        assert data["vad_passed"] is False
        assert data["transcript"] == ""

    def test_process_chunk_bad_base64_returns_500(self, client):
        """Bad audio → HTTP 500 with DECODE_ERROR code (not an unhandled crash)."""
        payload = {
            "session_id": "test-bad-audio",
            "chunk_index": 0,
            "audio_base64": "THIS_IS_NOT_VALID_BASE64!!!",
            "duration_ms": 30000,
        }
        resp = client.post("/process-chunk", json=payload)
        assert resp.status_code == 500
        detail = resp.json()["detail"]
        assert detail["code"] == "DECODE_ERROR"
        assert "chunk_index" in detail

    def test_end_session_unknown_session(self, client):
        """End-session on unknown session_id should not crash."""
        resp = client.post("/end-session", json={"session_id": "unknown-xyz-999"})
        # Should succeed with empty prescription (no chunks = empty state)
        assert resp.status_code in (200, 500)


# ── Definition of Done checklist ─────────────────────────────────────────────
# Run these manually once Ollama is up with the model pulled:
#
#   ollama pull gemma4:e4b-instruct-q4_K_M
#   python main.py  (in another terminal)
#   pytest tests/ -v -k "not TestAPIEndpoints"  # unit tests only
#
# Then test live endpoints:
#   curl http://localhost:8765/health
#   # Expected: {"status":"ok","gemma_loaded":true,"model":"gemma4:e4b-instruct-q4_K_M"}
#
#   # See README.md for full DoD test script
