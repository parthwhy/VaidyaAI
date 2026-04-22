# pipeline/compiler.py — End-of-session prescription compiler
# KEY FIX: Batches ALL end-of-session Gemma work into ONE call instead of N+2.
# Before: 1 complaint call + N med-Hindi calls + N instr-Hindi calls + 1 summary call = (2N+2) calls
# After:  1 batch call returns complaint + all Hindi + summary = 1 call ✅
import sys
import os
import json
import re

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from models.gemma_client import GemmaClient, NUM_PREDICT_END_SESSION
from storage.session_store import get_or_create

gemma = GemmaClient()

# ─────────────────────────────────────────────────────────────────────────────
# Single batch prompt — replaces all N+2 separate Gemma calls.
# Returns complaint + per-med Hindi + per-instruction Hindi + full summary.
# ─────────────────────────────────────────────────────────────────────────────
BATCH_END_PROMPT = """You are VaidyaAI — a medical AI assistant for rural India clinics.
Given the session data below, return ONE JSON object with all required fields.

RULES:
- patient_complaint: 1 English sentence summarising what the patient came for
- For each medication: write hindi_instruction as 1-2 simple Hindi sentences a farmer can understand
- For each instruction: write hindi_text as 1 simple Hindi sentence
- patient_summary_hindi: full plain Hindi explanation (Devanagari script) covering ALL medications + instructions + followups
  - Start with "Namaste," 
  - Use simple words a 60-year-old farmer with class 8 education understands
  - Use "aap" for patient
  - End with: "Koi sawaal ho to doctor se zaroor poochhen."
- Return ONLY valid JSON, no markdown, no explanation

Session transcript: {transcript}

Medications: {medications}

Instructions: {instructions}

Vitals: {vitals}

Followups: {followups}

Return this exact JSON structure:
{{
  "patient_complaint": "...",
  "medications_hindi": [
    {{"name": "...", "hindi_instruction": "..."}}
  ],
  "instructions_hindi": [
    {{"text": "...", "hindi_text": "..."}}
  ],
  "patient_summary_hindi": "..."
}}"""

FALLBACK_HINDI = (
    "Namaste. Doctor ne aapko dawaiyan di hain. "
    "Please apni dawaiyan samay par lein aur doctor ki salaah maanein. "
    "Koi sawaal ho to doctor se zaroor poochhen."
)


def compile_session(session_id: str) -> dict:
    """
    Compile all chunks for a session into a final structured prescription.
    Uses ONE batch Gemma call for all Hindi + complaint generation.

    Returns dict matching EndSessionResponse schema.
    """
    state = get_or_create(session_id)
    full_transcript = " ".join(state.transcripts)

    # ── Merge extractions across all chunks ────────────────────────────────────
    all_meds   = []
    all_instrs = []
    all_vitals = []
    all_fups   = []

    for ex in state.all_extractions:
        all_meds.extend(ex.get("medications", []))
        all_instrs.extend(ex.get("instructions", []))
        all_vitals.extend(ex.get("vitals", []))
        all_fups.extend(ex.get("followups", []))

    # ── Deduplicate medications by name (keep last — doctor may update dose) ───
    seen_meds: dict = {}
    for m in all_meds:
        key = m.get("name", "").strip().lower()
        if key:
            seen_meds[key] = m
    deduped_meds = list(seen_meds.values())

    # ── Deduplicate instructions by text ───────────────────────────────────────
    seen_instrs: dict = {}
    for i in all_instrs:
        key = i.get("text", "").strip().lower()[:60]
        if key:
            seen_instrs[key] = i
    deduped_instrs = list(seen_instrs.values())

    # ── Single batch Gemma call for all Hindi + complaint ──────────────────────
    batch_result = _batch_end_session(
        transcript=full_transcript,
        medications=deduped_meds,
        instructions=deduped_instrs,
        vitals=all_vitals,
        followups=all_fups,
    )

    # ── Merge Hindi into medication objects ────────────────────────────────────
    med_hindi_map = {
        item["name"].strip().lower(): item.get("hindi_instruction", "")
        for item in batch_result.get("medications_hindi", [])
        if item.get("name")
    }
    for med in deduped_meds:
        med["hindi_instruction"] = med_hindi_map.get(
            med.get("name", "").strip().lower(), ""
        )

    # ── Merge Hindi into instruction objects ───────────────────────────────────
    instr_hindi_list = batch_result.get("instructions_hindi", [])
    for i, instr in enumerate(deduped_instrs):
        if i < len(instr_hindi_list):
            instr["hindi_text"] = instr_hindi_list[i].get("hindi_text", "")
        else:
            instr["hindi_text"] = ""

    # ── Build prescription dict ────────────────────────────────────────────────
    prescription = {
        "patient_complaint": batch_result.get("patient_complaint", ""),
        "diagnosis_notes":   state.context_summary,
        "medications":       deduped_meds,
        "instructions":      deduped_instrs,
        "vitals":            all_vitals,
        "followups":         all_fups,
    }

    hindi_summary = batch_result.get("patient_summary_hindi", "").strip()
    if not hindi_summary or len(hindi_summary) < 30:
        hindi_summary = FALLBACK_HINDI

    return {
        "session_id":            session_id,
        "prescription":          prescription,
        "patient_summary_hindi": hindi_summary,
        "full_transcript":       full_transcript,
    }


def _batch_end_session(
    transcript: str,
    medications: list,
    instructions: list,
    vitals: list,
    followups: list,
) -> dict:
    """
    Single Gemma call that returns: complaint + per-med Hindi + per-instr Hindi + full summary.
    Falls back gracefully if Gemma returns malformed JSON.
    """
    if not transcript.strip() and not medications:
        return {
            "patient_complaint": "",
            "medications_hindi": [],
            "instructions_hindi": [],
            "patient_summary_hindi": FALLBACK_HINDI,
        }

    prompt = BATCH_END_PROMPT.format(
        transcript=transcript[:2000] if transcript else "No speech recorded.",
        medications=json.dumps(medications, ensure_ascii=False),
        instructions=json.dumps(instructions, ensure_ascii=False),
        vitals=json.dumps(vitals, ensure_ascii=False),
        followups=json.dumps(followups, ensure_ascii=False),
    )

    try:
        raw = gemma.generate(prompt, num_predict=NUM_PREDICT_END_SESSION)
        return _safe_parse(raw)
    except Exception as e:
        print(f"[Compiler] Batch end-session failed: {e} — using fallback")
        return {
            "patient_complaint": "",
            "medications_hindi": [],
            "instructions_hindi": [],
            "patient_summary_hindi": FALLBACK_HINDI,
        }


def _safe_parse(raw: str) -> dict:
    """Robustly parse Gemma JSON, strip markdown fences if present."""
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
    return {}
