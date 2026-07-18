import json
import time
import os
import random
import hashlib
from difflib import SequenceMatcher
from openai import OpenAI
import nltk
from nltk.translate.bleu_score import sentence_bleu

# Download nltk resources if needed (quietly)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

import sys

# NOTE: Set your Cerebras API keys here
DOCTOR_API_KEY = "csk-kvv45fv86w8pv6kw2yrw5j3xx2f3j4wf22vddtmt348mfcr9"
PATIENT_API_KEY = "csk-jhr6rxfxvrwkwf83hvcvt6hfkr8f2wcmht2cnn2nhth363jk"

doctor_client = OpenAI(api_key=DOCTOR_API_KEY, base_url="https://api.cerebras.ai/v1")
patient_client = OpenAI(api_key=PATIENT_API_KEY, base_url="https://api.cerebras.ai/v1")

# Allow specifying output file via command line argument
OUTPUT_FILE = sys.argv[1] if len(sys.argv) > 1 else "advanced_training_data.json"
OLD_DATA_FILE = "old_data/vaidyaai_training_data.json"

print(f"📁 Output will be saved to: {OUTPUT_FILE}")

# Based on actual rural India disease burden (ICMR data)
RURAL_INDIA_CONDITIONS = [
    ("acute febrile illness", ["Paracetamol 500mg", "ORS"]),
    ("upper respiratory infection", ["Amoxicillin 500mg", "Cetirizine"]),
    ("diarrhea/gastroenteritis", ["ORS", "Zinc 20mg", "Metronidazole"]),
    ("malaria (P.vivax)", ["Chloroquine 500mg", "Primaquine 7.5mg"]),
    ("tuberculosis (DOTS)", ["Rifampicin", "INH", "Pyrazinamide", "Ethambutol"]),
    ("iron deficiency anemia", ["Ferrous sulfate 200mg", "Folic acid 5mg"]),
    ("hypertension", ["Amlodipine 5mg", "Telmisartan 40mg"]),
    ("type 2 diabetes", ["Metformin 500mg", "Glimepiride 1mg"]),
    ("skin infections/scabies", ["Permethrin cream", "Amoxicillin-clavulanate"]),
    ("worm infestation", ["Albendazole 400mg"]),
    ("typhoid fever", ["Ciprofloxacin 500mg", "Paracetamol 500mg"]),
    ("dengue fever", ["Paracetamol 500mg", "IV Fluids"]),
    ("asthma exacerbation", ["Salbutamol inhaler", "Prednisolone 10mg"]),
    ("COPD", ["Ipratropium inhaler", "Deriphyllin"]),
    ("osteoarthritis", ["Diclofenac gel", "Calcium with Vitamin D3"]),
    ("urinary tract infection", ["Nitrofurantoin 100mg", "Citalka syrup"]),
    ("conjunctivitis", ["Ciprofloxacin eye drops", "Cold compresses"]),
    ("peptic ulcer disease", ["Pantoprazole 40mg", "Antacid gel"]),
    ("migraine", ["Naproxen 500mg", "Domperidone 10mg"]),
    ("allergic rhinitis", ["Levocetirizine 5mg", "Fluticasone nasal spray"]),
    ("fungal infection (ringworm)", ["Clotrimazole cream", "Fluconazole 150mg"]),
    ("vitamin b12 deficiency", ["Methylcobalamin 1500mcg"]),
    ("hypothyroidism", ["Thyroxine 50mcg"]),
]

CONVERSATION_ARCHETYPES = [
    "Standard consultation — patient describes symptoms, doctor prescribes",
    "Follow-up visit — doctor asks if medicine worked, adjusts dose",
    "Prescription refill — patient wants same medicine, doctor confirms and refills",
    "Family member bringing patient — intermediary conversation explaining symptoms",
    "Emergency walk-in — patient in acute distress, short chaotic consultation",
    "Multiple complaints — patient brings up 3 different issues, doctor triages",
    "Doctor rejects self-diagnosis — patient convinced they have a severe disease, doctor redirects",
    "Non-compliance discussion — doctor discovers patient stopped taking medicine"
]

PATIENT_PERSONAS = [
    "The Rambler: Starts by telling an irrelevant backstory before mentioning the symptom.",
    "The Panicker: Highly anxious, repeats symptoms multiple times.",
    "The Silent Type: Gives short answers, forcing the doctor to ask follow-up questions.",
    "The Direct Patient: Walks in and immediately says exactly what they need.",
    "The Traditionalist: Prefers home remedies and is skeptical of allopathic medicine.",
    "The Exaggerator: Blows minor symptoms out of proportion."
]

def generate_with_retry(client, prompt, system_prompt, max_retries=10, base_delay=5, max_tokens=1000, temperature=0.85):
    last_error = ""
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="qwen-3-235b-a22b-instruct-2507",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ],
                max_completion_tokens=max_tokens,
                temperature=temperature
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            error_str = str(e)
            last_error = error_str
            if "429" in error_str or "queue" in error_str.lower() or "too_many_requests" in error_str.lower():
                wait_time = base_delay * (2 ** attempt)
                # Cap the maximum wait time to 120 seconds per attempt to avoid hanging forever
                wait_time = min(wait_time, 120)
                print(f"      [Rate Limited] Retrying in {wait_time}s... (Attempt {attempt+1}/{max_retries})")
                time.sleep(wait_time)
            else:
                print(f"      [Fatal Error] {error_str}")
                raise e
    raise Exception(f"Failed after max retries. Last error: {last_error}")

def interleave_dialogue(doctor_turns, patient_turns):
    import re
    d_lines = [l.strip() for l in re.split(r'\||\n', doctor_turns) if l.strip()]
    p_lines = [l.strip() for l in re.split(r'\||\n', patient_turns) if l.strip()]
    
    merged = []
    # Interleave starting with Doctor usually, or patient if it's an emergency
    max_len = max(len(d_lines), len(p_lines))
    for i in range(max_len):
        if i < len(d_lines):
            merged.append(d_lines[i])
        if i < len(p_lines):
            merged.append(p_lines[i])
            
    return "\\n".join(merged)

def generate_json_extraction(client, transcript, condition, medications):
    system_prompt = "You extract medical data strictly into the defined JSON schema. No markdown."
    user_prompt = f"""Given this transcript of a Hindi rural medical visit, extract the data into this EXACT JSON format:
Transcript: {transcript}

{{"transcript": "...", "medications": [{{"name":"","dosage":"","frequency":"","timing":"","duration":"","hindi_instruction":""}}], "vitals": [], "instructions": [{{"text":"","hindi_text":"","urgency":"","category":""}}], "followups": [], "patient_summary_hindi": "..."}}
ONLY output the JSON.
"""
    return generate_with_retry(client, user_prompt, system_prompt, max_tokens=2500, temperature=0.1)


def generate_two_agent_conversation(condition, medications, archetype, persona):
    meds_str = ", ".join(medications)
    
    # 1. Doctor Agent
    doc_system = "You are a rural Indian doctor speaking formal but simple Hinglish."
    doc_prompt = f"""You have diagnosed: {condition}. You will prescribe: {meds_str}.
Archetype: {archetype}
Generate ONLY the doctor's dialogue turns (3-4 turns).
Format: D1: ... | D2: ... | D3: ..."""
    
    doctor_turns = generate_with_retry(doctor_client, doc_prompt, doc_system)
    
    # 2. Patient Agent
    patient_system = f"You are a rural Indian patient. Persona: {persona}. You speak natural Hinglish/Hindi."
    patient_prompt = f"""You are visiting a doctor for: {condition}.
Archetype: {archetype}
Respond to these doctor questions: {doctor_turns}
Generate ONLY patient responses. Include filler words (arre, haan).
Format: P1: ... | P2: ... | P3: ..."""
    
    patient_turns = generate_with_retry(patient_client, patient_prompt, patient_system)
    
    # 3. Merge
    transcript = interleave_dialogue(doctor_turns, patient_turns)
    
    # 4. Extract JSON using Doctor Client (or Patient)
    json_output = generate_json_extraction(doctor_client, transcript, condition, medications)
    
    try:
        data = json.loads(json_output.replace("```json", "").replace("```", "").strip())
        data['transcript'] = transcript
        return data
    except Exception as e:
        print(f"Error parsing JSON: {e}")
        return None

def deduplicate_dataset(new_example, existing_dataset, similarity_threshold=0.85):
    transcript = new_example.get("transcript", "")
    for kept in existing_dataset:
        sim = SequenceMatcher(None, transcript, kept.get("transcript", "")).ratio()
        if sim > similarity_threshold:
            return True # Is a duplicate
    return False

def measure_self_bleu(transcripts, sample_size=100):
    if not transcripts or len(transcripts) < 2:
        return 1.0
    scores = []
    sample = random.sample(transcripts, min(sample_size, len(transcripts)))
    for i, hyp in enumerate(sample):
        references = [t.split() for j, t in enumerate(sample) if j != i]
        score = sentence_bleu(references, hyp.split(), weights=(1, 0, 0, 0)) # Using 1-gram for basic diversity check
        scores.append(score)
    return sum(scores) / len(scores)

def main():
    dataset = []
    used_configs = set()

    if os.path.exists(OUTPUT_FILE):
        try:
            with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
                content = f.read().strip()
                if content:
                    dataset = json.loads(content)
                    # Track already generated configs so we don't repeat them
                    for item in dataset:
                        config = (item.get('scenario'), item.get('archetype'), item.get('persona'))
                        if all(config):
                            used_configs.add(config)
            print(f"Loaded {len(dataset)} existing records from {OUTPUT_FILE}.")
        except Exception as e:
            print(f"Error loading existing data: {e}")

    # FORCE DISJOINT SET: If generating a test set, ignore everything already in the training set
    if OUTPUT_FILE != "advanced_training_data.json" and os.path.exists("advanced_training_data.json"):
        try:
            with open("advanced_training_data.json", "r", encoding="utf-8") as f:
                train_data = json.load(f)
                train_count = 0
                for item in train_data:
                    config = (item.get('scenario'), item.get('archetype'), item.get('persona'))
                    if all(config):
                        used_configs.add(config)
                        train_count += 1
            print(f"🛡️ Loaded {train_count} configs from training data to PREVENT overlap in the test set.")
        except Exception as e:
            print(f"Error loading training data to prevent overlap: {e}")

    # Generate all possible configurations
    all_configs = []
    for condition, meds in RURAL_INDIA_CONDITIONS:
        for archetype in CONVERSATION_ARCHETYPES:
            for persona in PATIENT_PERSONAS:
                all_configs.append((condition, meds, archetype, persona))

    print(f"Total possible unique combinations: {len(all_configs)}")
    print("🚀 Starting continuous generation! Press Ctrl+C to stop when tokens run out.")
    
    try:
        while True:
            # Filter to only unused configs
            available_configs = [c for c in all_configs if (c[0], c[2], c[3]) not in used_configs]
            
            if not available_configs:
                print("🎉 All unique configurations have been generated! Stopping.")
                break
                
            # Randomly select parameters for maximum diversity
            condition, meds, archetype, persona = random.choice(available_configs)
            
            print(f"\n🔄 Generating for: {condition} | Archetype: {archetype[:30]}... | Persona: {persona[:15]}...")
            data = generate_two_agent_conversation(condition, meds, archetype, persona)
            
            if data:
                data['scenario'] = condition
                data['archetype'] = archetype
                data['persona'] = persona
                
                # Mark as used even if it gets deduplicated, to avoid burning tokens trying it again
                used_configs.add((condition, archetype, persona))
                
                # Deduplicate
                if deduplicate_dataset(data, dataset):
                    print(f"⚠️ Skipped {condition} due to high similarity to an existing transcript. Combination marked as used.")
                    continue
                    
                dataset.append(data)
                with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
                    json.dump(dataset, f, ensure_ascii=False, indent=2)
                
                print(f"✅ Success. Total dataset size: {len(dataset)}")
                
            time.sleep(2)
            
    except KeyboardInterrupt:
        print("\n\n⏹️ Stopped by user.")
    
    # Calculate Self-BLEU comparison
    new_transcripts = [d['transcript'] for d in dataset if 'transcript' in d]
    print(f"\n--- DIVERSITY METRICS (Self-BLEU) ---")
    print("Lower score = more diverse (0.0 - 1.0)")
    
    if os.path.exists(OLD_DATA_FILE):
        try:
            with open(OLD_DATA_FILE, "r", encoding="utf-8") as f:
                old_data = json.loads(f.read())
                old_transcripts = [d['transcript'] for d in old_data if 'transcript' in d]
                print(f"Self-BLEU BEFORE (Single Agent): {measure_self_bleu(old_transcripts):.3f}")
        except:
            print("Could not calculate old dataset Self-BLEU.")
            
    print(f"Self-BLEU AFTER (Multi-Agent):   {measure_self_bleu(new_transcripts):.3f}")

if __name__ == "__main__":
    if DOCTOR_API_KEY == "YOUR_CEREBRAS_KEY_1" or PATIENT_API_KEY == "YOUR_CEREBRAS_KEY_2":
        print("⚠️  WARNING: Please edit the script to add your TWO Cerebras API keys before running.")
    else:
        main()
