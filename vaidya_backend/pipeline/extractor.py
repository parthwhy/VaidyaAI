# pipeline/extractor.py — Gemma prompt for structured medical entity extraction
# Improvement: Few-shot examples + Indian drug brand names + Hindi medical vocab
import json
import re
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from models.gemma_client import GemmaClient

gemma = GemmaClient()

# ─────────────────────────────────────────────────────────────────────────────
# Few-shot extraction prompt — 2 examples teach Gemma exactly what we expect.
# This is the #1 improvement over zero-shot: Gemma learns the output format
# from examples rather than relying purely on instruction following.
# ─────────────────────────────────────────────────────────────────────────────
EXTRACTION_PROMPT = """You are a medical transcription AI for rural India clinics.
A licensed doctor is speaking Hindi. Extract ALL medical entities from their speech.

IMPORTANT RULES:
- Extract ONLY what the doctor actually said. Never invent information.
- For medications, always extract: name, dosage, frequency, timing, duration
- Common Indian brand names: Crocin=Paracetamol, Dolo=Paracetamol, Augmentin=Amoxicillin-Clavulanate, Azee=Azithromycin, Glycomet=Metformin, Amlip=Amlodipine, Ecosprin=Aspirin, Pan=Pantoprazole, Rantac=Ranitidine
- Vitals types: bp, temperature, weight, pulse, spo2, blood_sugar, other
- If duration not mentioned, use "ongoing" for chronic meds, "as needed" for others
- Return ONLY valid JSON, no markdown, no explanation

=== EXAMPLE 1 ===
Doctor speech: "Teenu ko bukhaar hai 102 degree. Main de raha hoon Paracetamol 500mg, din mein teen baar, khana khane ke baad, 3 din tak. Zyada paani peena. Kal wapas aana agar bukhaar na utre."

Output:
{
  "transcript": "Teenu ko bukhaar hai 102 degree. Main de raha hoon Paracetamol 500mg, din mein teen baar, khana khane ke baad, 3 din tak. Zyada paani peena. Kal wapas aana agar bukhaar na utre.",
  "medications": [
    {"name": "Paracetamol", "generic_name": "Paracetamol", "dosage": "500mg", "frequency": "three times daily", "timing": "after food", "duration": "3 days"}
  ],
  "vitals": [
    {"type": "temperature", "value": "102", "unit": "fahrenheit", "note": "fever"}
  ],
  "instructions": [
    {"text": "Drink more water", "urgency": "routine", "category": "diet"}
  ],
  "followups": [
    {"description": "Return if fever does not come down", "timeframe": "tomorrow", "type": "revisit"}
  ],
  "context_update": "Patient has 102 degree fever. Prescribed Paracetamol 500mg TDS for 3 days with instructions to hydrate and revisit if unresolved.",
  "new_entities": ["Paracetamol"]
}

=== EXAMPLE 2 ===
Doctor speech: "Aapka sugar aaj 280 hai. Glycomet 500 shuru karte hain, subah khane ke saath, ek mahina. Meetha bilkul band. Roz 30 minute walk. HbA1c test karwao agle hafte."

Output:
{
  "transcript": "Aapka sugar aaj 280 hai. Glycomet 500 shuru karte hain, subah khane ke saath, ek mahina. Meetha bilkul band. Roz 30 minute walk. HbA1c test karwao agle hafte.",
  "medications": [
    {"name": "Glycomet", "generic_name": "Metformin", "dosage": "500mg", "frequency": "once daily", "timing": "morning with food", "duration": "1 month"}
  ],
  "vitals": [
    {"type": "blood_sugar", "value": "280", "unit": "mg/dL", "note": "fasting or random not specified"}
  ],
  "instructions": [
    {"text": "Stop all sweets completely", "urgency": "immediate", "category": "diet"},
    {"text": "Walk 30 minutes daily", "urgency": "routine", "category": "activity"}
  ],
  "followups": [
    {"description": "HbA1c blood test", "timeframe": "next week", "type": "lab_test"}
  ],
  "context_update": "Patient blood sugar 280. Started Metformin 500mg once daily. Strict diet and exercise advised. HbA1c test next week.",
  "new_entities": ["Glycomet", "Metformin"]
}

=== NOW EXTRACT FROM THIS ===
Doctor speech: {text}

Session context (what was discussed earlier): {context}
Already known medications/entities: {entities}

Output (JSON only):"""


def extract_from_chunk(text: str, context: str = "", entities: list = None) -> dict:
    """
    Run Gemma extraction on a transcript chunk.
    Returns parsed dict with transcript, medications, instructions, vitals, followups.
    """
    if entities is None:
        entities = []

    # Don't call Gemma on empty/placeholder text
    if not text.strip() or text.strip().startswith("[Audio chunk"):
        return empty_extractions()

    prompt = EXTRACTION_PROMPT.replace(
        "{text}", text
    ).replace(
        "{context}", context or "This is the first chunk of the session."
    ).replace(
        "{entities}", ", ".join(entities) if entities else "None yet"
    )


    raw = gemma.generate(prompt)
    return safe_parse_json(raw)


def safe_parse_json(raw: str) -> dict:
    """
    Robustly parse Gemma's JSON output.
    Falls back to extracting embedded JSON if the model adds prose around it.
    """
    # Clean up common Gemma formatting artifacts
    raw = raw.strip()

    # Remove markdown code blocks if present
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)

    # First try direct parse
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # Try to extract JSON object from mixed text
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    # Final fallback — return raw text as transcript, empty extractions
    return {
        "transcript": raw[:500] if raw else "",
        "medications": [],
        "instructions": [],
        "vitals": [],
        "followups": [],
        "context_update": "",
        "new_entities": [],
    }


def empty_extractions() -> dict:
    """Return empty extraction bundle for silent/empty chunks."""
    return {
        "transcript": "",
        "medications": [],
        "instructions": [],
        "vitals": [],
        "followups": [],
        "context_update": "",
        "new_entities": [],
    }
