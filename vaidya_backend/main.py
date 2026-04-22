# main.py — VaidyaAI FastAPI Server
# Runs on 0.0.0.0:8765 — accessible from Android app on the same Wi-Fi network
import time
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from config import BACKEND_HOST, BACKEND_PORT
from models.gemma_client import GemmaClient
from pipeline.chunker import process_chunk
from pipeline.compiler import compile_session
from schemas.api_schemas import (
    ChunkRequest,
    ChunkResponse,
    EndSessionRequest,
    EndSessionResponse,
    HealthResponse,
    ExtractionBundle,
    PrescriptionObject,
)

# ── App setup ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="VaidyaAI Backend",
    description="Real-time doctor-patient Hindi speech → structured prescription",
    version="1.0.0",
)

# Allow Android app to connect from local network (no CORS issues)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Single Gemma client instance (lazy-loaded on first request)
gemma = GemmaClient()


# ── GET /health ───────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, summary="Backend health check")
def health():
    """
    Frontend polls this on app start to confirm backend and Gemma are ready.
    Returns gemma_loaded: true only if Ollama is running with the model pulled.
    """
    loaded = gemma.is_loaded()
    if loaded:
        gpu = gemma.gpu_info()
        vram = gpu.get("size_vram", 0)
        if vram and vram > 0:
            print(f"[Health] GPU offload active — {vram / 1024**3:.1f} GB in VRAM")
        else:
            print("[Health] Running on CPU only (no GPU offload detected)")
    return HealthResponse(
        status="ok",
        gemma_loaded=loaded,
        model=gemma.model,
    )


# ── POST /process-chunk ───────────────────────────────────────────────────────
@app.post("/process-chunk", response_model=ChunkResponse, summary="Process a 30s audio chunk")
def process_chunk_endpoint(req: ChunkRequest):
    """
    Receives a 30-second audio chunk (base64 WAV PCM-16 16kHz mono).
    Runs VAD → if speech: Gemma transcription + entity extraction.
    Returns transcript + extracted medications, vitals, instructions, followups.

    Error codes in HTTP 500:
      GEMMA_TIMEOUT  — Inference exceeded 60s
      VAD_FAILED     — VAD model error
      DECODE_ERROR   — Could not decode base64 or parse WAV
    """
    start = time.time()

    try:
        result = process_chunk(
            session_id=req.session_id,
            chunk_index=req.chunk_index,
            audio_base64=req.audio_base64,
        )
    except ValueError as e:
        # DECODE_ERROR — bad base64 or wrong WAV format
        # Per spec: backend never crashes on bad audio → return structured 500
        raise HTTPException(
            status_code=500,
            detail={
                "error": str(e),
                "code": "DECODE_ERROR",
                "chunk_index": req.chunk_index,
            },
        )
    except RuntimeError as e:
        err_str = str(e)
        code = "GEMMA_TIMEOUT" if "timed out" in err_str else \
               "VAD_FAILED"    if "VAD_FAILED" in err_str else "GEMMA_TIMEOUT"
        raise HTTPException(
            status_code=500,
            detail={
                "error": err_str,
                "code": code,
                "chunk_index": req.chunk_index,
            },
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail={
                "error": str(e),
                "code": "GEMMA_TIMEOUT",
                "chunk_index": req.chunk_index,
            },
        )

    processing_ms = int((time.time() - start) * 1000)

    # Build typed extractions from raw dict
    raw_ext = result.get("extractions", {})
    extractions = ExtractionBundle(
        medications=raw_ext.get("medications", []),
        instructions=raw_ext.get("instructions", []),
        vitals=raw_ext.get("vitals", []),
        followups=raw_ext.get("followups", []),
    )

    return ChunkResponse(
        session_id=req.session_id,
        chunk_index=req.chunk_index,
        vad_passed=result.get("vad_passed", False),
        transcript=result.get("transcript", ""),
        extractions=extractions,
        context_summary=result.get("context_summary", ""),
        processing_ms=processing_ms,
    )


# ── POST /end-session ─────────────────────────────────────────────────────────
@app.post("/end-session", response_model=EndSessionResponse, summary="Compile full prescription")
def end_session_endpoint(req: EndSessionRequest):
    """
    Called when doctor taps Stop. Compiles all chunks into a structured prescription
    with Hindi patient summary.

    If /end-session fails, frontend retries once after 3 seconds (per spec).
    """
    try:
        result = compile_session(req.session_id)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail={"error": str(e)},
        )

    raw_prescription = result.get("prescription", {})
    prescription = PrescriptionObject(
        patient_complaint=raw_prescription.get("patient_complaint", ""),
        diagnosis_notes=raw_prescription.get("diagnosis_notes", ""),
        medications=raw_prescription.get("medications", []),
        instructions=raw_prescription.get("instructions", []),
        vitals=raw_prescription.get("vitals", []),
        followups=raw_prescription.get("followups", []),
    )

    return EndSessionResponse(
        session_id=req.session_id,
        prescription=prescription,
        patient_summary_hindi=result.get("patient_summary_hindi", ""),
        full_transcript=result.get("full_transcript", ""),
    )


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    import socket

    # Get local IP for Android app config
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        local_ip = s.getsockname()[0]
        s.close()
    except Exception:
        local_ip = "<your laptop IP>"

    loaded = gemma.is_loaded()
    gpu = gemma.gpu_info() if loaded else {}
    vram_gb = gpu.get("size_vram", 0) / 1024**3 if gpu.get("size_vram") else 0

    print()
    print("=" * 55)
    print("  VaidyaAI Backend v1.0")
    print("=" * 55)
    print(f"  Server:     http://{local_ip}:{BACKEND_PORT}")
    print(f"  Model:      {gemma.model}  (Q4_K_M, 5.1B)")
    print(f"  Gemma:      {'\u2713 loaded' if loaded else '\u2717 NOT loaded — run: ollama pull ' + gemma.model}")
    if vram_gb > 0:
        print(f"  GPU:        ✓ {vram_gb:.1f} GB in VRAM (fast inference ✓)")
    else:
        print("  GPU:        CPU only — set OLLAMA_GPU_LAYERS=99 env var for GPU")
    print(f"  Docs:       http://{local_ip}:{BACKEND_PORT}/docs")
    print("=" * 55)
    print("  Hardcode this IP in the Android app and start recording.")
    print()

    uvicorn.run(
        "main:app",
        host=BACKEND_HOST,
        port=BACKEND_PORT,
        reload=False,
    )
