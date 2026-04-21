# pipeline/hindi.py — Hindi simplification using Gemma
import sys
import os
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from models.gemma_client import GemmaClient

gemma = GemmaClient()

HINDI_SUMMARY_TEMPLATE = """You are a medical translator helping rural Indian patients understand their prescription.
Convert the following prescription into simple, spoken Hindi that a 60-year-old farmer with class 8 education can understand.

Rules:
- Use simple everyday Hindi words, not medical jargon
- Use "aap" for the patient
- For each medication: explain what it is for, when to take it, how many to take
- For instructions: explain simply why it matters
- End with: "Koi sawaal ho to doctor se zaroor poochhen."
- Do NOT use English medical terms in the output
- Output ONLY the Hindi text, nothing else

Prescription:
{prescription_json}
"""

MEDICATION_HINDI_TEMPLATE = """Convert to simple Hindi instruction for a rural Indian patient (1-2 sentences only):
Drug: {name} {dosage}
Take: {frequency} {timing} for {duration}
Output ONLY the Hindi instruction."""

INSTRUCTION_HINDI_TEMPLATE = """Translate to simple Hindi for a rural Indian patient (1 sentence only):
Instruction: {text}
Output ONLY Hindi."""


def generate_hindi_summary(prescription: dict) -> str:
    """
    Generate a complete plain-Hindi explanation of the full prescription.
    Used at end-of-session by compiler.py.
    """
    prompt = HINDI_SUMMARY_TEMPLATE.format(
        prescription_json=json.dumps(prescription, ensure_ascii=False, indent=2)
    )
    return gemma.generate(prompt)


def medication_to_hindi(med: dict) -> str:
    """Generate a short Hindi instruction for a single medication."""
    prompt = MEDICATION_HINDI_TEMPLATE.format(
        name=med.get("name", ""),
        dosage=med.get("dosage", ""),
        frequency=med.get("frequency", ""),
        timing=med.get("timing", ""),
        duration=med.get("duration", ""),
    )
    return gemma.generate(prompt)


def instruction_to_hindi(instr: dict) -> str:
    """Translate a single instruction to plain Hindi."""
    prompt = INSTRUCTION_HINDI_TEMPLATE.format(text=instr.get("text", ""))
    return gemma.generate(prompt)
