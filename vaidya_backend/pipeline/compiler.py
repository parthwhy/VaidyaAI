# pipeline/compiler.py — End-of-session prescription compiler
# Merges all chunk extractions, deduplicates, adds Hindi, compiles final prescription
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from models.gemma_client import GemmaClient
from pipeline.hindi import generate_hindi_summary, medication_to_hindi, instruction_to_hindi
from storage.session_store import get_or_create

gemma = GemmaClient()

COMPLAINT_PROMPT = """From this doctor-patient Hindi conversation transcript, extract the chief complaint in one English sentence.
Transcript: {transcript}
Output ONLY the complaint sentence."""


def compile_session(session_id: str) -> dict:
    """
    Compile all chunks for a session into a final structured prescription.

    Returns dict matching EndSessionResponse schema.
    """
    state = get_or_create(session_id)
    full_transcript = " ".join(state.transcripts)

    # ── Merge extractions across all chunks ───────────────────────────────────
    all_meds   = []
    all_instrs = []
    all_vitals = []
    all_fups   = []

    for ex in state.all_extractions:
        all_meds.extend(ex.get("medications", []))
        all_instrs.extend(ex.get("instructions", []))
        all_vitals.extend(ex.get("vitals", []))
        all_fups.extend(ex.get("followups", []))

    # ── Deduplicate medications by name (keep last seen — doctor may update dose) ─
    seen_meds: dict = {}
    for m in all_meds:
        key = m.get("name", "").strip().lower()
        if key:
            seen_meds[key] = m
    deduped_meds = list(seen_meds.values())

    # ── Add Hindi instructions per medication ─────────────────────────────────
    for med in deduped_meds:
        try:
            med["hindi_instruction"] = medication_to_hindi(med)
        except Exception:
            med["hindi_instruction"] = ""

    # ── Add Hindi text per instruction ────────────────────────────────────────
    for instr in all_instrs:
        try:
            instr["hindi_text"] = instruction_to_hindi(instr)
        except Exception:
            instr["hindi_text"] = ""

    # ── Extract chief complaint ──────────────────────────────────────────────
    patient_complaint = _extract_complaint(full_transcript)

    # ── Build prescription dict ──────────────────────────────────────────────
    prescription = {
        "patient_complaint": patient_complaint,
        "diagnosis_notes":   state.context_summary,
        "medications":       deduped_meds,
        "instructions":      all_instrs,
        "vitals":            all_vitals,
        "followups":         all_fups,
    }

    # ── Generate full Hindi patient summary ──────────────────────────────────
    try:
        hindi_summary = generate_hindi_summary(prescription)
    except Exception:
        hindi_summary = "Prescription tayaar hai. Doctor ke instructions follow karein."

    return {
        "session_id":            session_id,
        "prescription":          prescription,
        "patient_summary_hindi": hindi_summary,
        "full_transcript":       full_transcript,
    }


def _extract_complaint(transcript: str) -> str:
    """Ask Gemma to extract the chief complaint from the full transcript."""
    if not transcript.strip():
        return ""
    try:
        prompt = COMPLAINT_PROMPT.format(transcript=transcript[:1500])
        return gemma.generate(prompt)
    except Exception:
        return ""
