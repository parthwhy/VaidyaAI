# pipeline/extractor.py — Gemma prompt for structured medical entity extraction
import json
import re
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from models.gemma_client import GemmaClient

gemma = GemmaClient()

EXTRACTION_PROMPT = """You are a medical transcription AI assistant working in rural India.
A doctor is speaking Hindi during a patient consultation.

Listen to this transcribed speech and extract ALL medical information.

Transcribed speech:
{text}

Context from earlier in this session:
{context}

Known entities already mentioned: {entities}

Return ONLY valid JSON in this exact format (no markdown, no explanation):
{{
  "transcript": "cleaned transcription of what was said",
  "medications": [
    {{
      "name": "drug name as spoken",
      "generic_name": "generic name if known, else same as name",
      "dosage": "e.g. 500mg",
      "frequency": "e.g. twice daily",
      "timing": "e.g. after food",
      "duration": "e.g. 5 days"
    }}
  ],
  "instructions": [
    {{
      "text": "instruction in English",
      "urgency": "immediate|this_week|routine",
      "category": "diet|activity|monitoring|other"
    }}
  ],
  "vitals": [
    {{
      "type": "bp|temperature|weight|pulse|spo2|other",
      "value": "measured value",
      "unit": "unit of measurement",
      "note": "any context"
    }}
  ],
  "followups": [
    {{
      "description": "what the followup is for",
      "timeframe": "e.g. 2 weeks",
      "type": "revisit|lab_test|specialist|other"
    }}
  ],
  "context_update": "2-sentence summary of what was discussed in this chunk",
  "new_entities": ["list of new drug names or medical terms mentioned"]
}}

If a field has no data, use an empty array [].
Extract ALL medications, instructions, vitals, and follow-ups mentioned.
Do not invent information not present in the transcript."""


def extract_from_chunk(text: str, context: str = "", entities: list = None) -> dict:
    """
    Run Gemma extraction on a transcript chunk.
    Returns parsed dict with transcript, medications, instructions, vitals, followups.
    """
    if entities is None:
        entities = []

    prompt = EXTRACTION_PROMPT.format(
        text=text,
        context=context or "None yet",
        entities=", ".join(entities) if entities else "None yet",
    )

    raw = gemma.generate(prompt)
    return safe_parse_json(raw)


def safe_parse_json(raw: str) -> dict:
    """
    Robustly parse Gemma's JSON output.
    Falls back to extracting embedded JSON if the model adds prose around it.
    """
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
        "transcript": raw,
        "medications": [],
        "instructions": [],
        "vitals": [],
        "followups": [],
        "context_update": "",
        "new_entities": [],
    }


def empty_extractions() -> dict:
    """Return empty extraction bundle for silent chunks."""
    return {
        "medications": [],
        "instructions": [],
        "vitals": [],
        "followups": [],
    }
