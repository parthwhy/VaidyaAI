import json
import time
import os
from openai import OpenAI

# NOTE: Set your Cerebras API key here before running the script
CEREBRAS_API_KEY = "csk-kvv45fv86w8pv6kw2yrw5j3xx2f3j4wf22vddtmt348mfcr9"

client = OpenAI(
    api_key=CEREBRAS_API_KEY,
    base_url="https://api.cerebras.ai/v1"
)

# 100 verified scenarios covering common rural Indian conditions (Hinglish context)
SCENARIOS = [
    # General & Fever
    "Fever 3 days bukhar, Paracetamol 500mg",
    "Body ache sharir dard bukhar ke baad, Paracetamol 650mg",
    "Hypertension BP high 160/90, Amlodipine 5mg",
    "Type 2 diabetes sugar ki bimari, Metformin 500mg",
    "Malaria chills sardi lag ke bukhar, Artemether-Lumefantrine",
    "Pregnancy weakness khoon ki kami, IFA (Iron Folic Acid) tablets",
    "Infant fever 6 months, Paracetamol drops 100mg/ml",
    "Chronic acidity pet mein gas jalna, Pantoprazole 40mg",
    "Skin boil phoda pak gaya, Amoxicillin 500mg",
    "TB cough with blood balgam mein khoon, Rifampicin + INH DOTS therapy",
    
    # Infectious Diseases
    "Typhoid fever miyadi bukhar 5 days, Cefixime 200mg",
    "Dengue mild fever haddi tod bukhar, Paracetamol + ORS",
    "UTI peshab mein jalan aur ruk ruk ke aana, Norfloxacin 400mg",
    "Pneumonia chest pain pasli chalna, Azithromycin 500mg",
    "Scabies raat mein tez khujli, Permethrin 5% lotion",
    "Ringworm daad gol chakatte, Clotrimazole cream",
    "Filaria haathi pao swelling, DEC 100mg",
    "Leprosy sunn nishan skin patch, MDT referral",
    "Chickenpox mata nikalna, Paracetamol + Calamine lotion",
    "Mumps galsooa swelling face, Paracetamol + warm compress",

    # Gastrointestinal 
    "Loose motion dast patli latrine, ORS + Zinc tablets",
    "Dysentery pechish latrine mein khoon/aanw, Ofloxacin + Ornidazole (O2)",
    "Constipation chronic kabz, Bisacodyl 5mg",
    "Worm infection pet ke keede, Albendazole 400mg",
    "Piles bleeding masso ki bavasir, Lignocaine gel + Ispaghula husk",
    "Indigestion heavy stomach badhazmi, Domperidone + Omeprazole",
    "Food poisoning ulti vomiting khana kharab, Ondansetron 4mg",
    "Jaundice peeliya aankh pili, B-complex + low fat diet advice",
    "Gallstone pain pit ki thaili pathri ka dard, Drotaverine",
    "Mouth ulcer chhale mooh mein, B-complex + Choline Salicylate gel",

    # Respiratory
    "Dry cough sookhi khansi, Dextromethorphan syrup",
    "Wet cough bhalgam wali khansi, Ambroxol + Guaifenesin syrup",
    "Asthma dama saans phulna, Salbutamol inhaler",
    "COPD breathlessness beedi smoker, Deriphyllin tablet",
    "Allergic rhinitis lagatar chheenk aana, Cetirizine 10mg",
    "Tonsillitis gala dard aur nigalne me takleef, Amoxicillin + Clavulanate",
    "Sinusitis sir dard band naak, Levocetirizine + Montelukast",
    "TB follow-up 2nd month cough check, DOTS continued",
    "Sore throat kharash aawaz baithna, Povidone-Iodine gargle",
    "Viral cold zukaam sardi naak behna, Phenylephrine + CPM",

    # Women's Health & Obstetrics
    "White discharge likoriya (Syndromic Kit 2), Fluconazole + Secnidazole",
    "Period pain mahmari ka dard, Meftal Spas",
    "Irregular periods ruka hua mahina, Medroxyprogesterone",
    "Morning sickness ulti pregnant woman, Doxylamine + B6",
    "Postpartum weakness jachcha kamzori bacha hone ke baad, Calcium + Iron tablets",
    "Breast engorgement doodh pilane wali maa chhati dard, Paracetamol + hot compress",
    "UTI in pregnancy peshab rukk ke aana, Nitrofurantoin",
    "Menopause hot flashes badan tootna garmi lagna, Calcium + Vitamin D3",
    "Early pregnancy 1st trimester supplement, Folic acid 5mg",
    "Heavy bleeding periods zyada khoon aana, Tranexamic acid",

    # Pediatric / Child Health
    "Child pneumonia tez saans chalna pasli, Amoxicillin syrup",
    "Child dry cough sookhi khansi, CPM + Dextromethorphan syrup",
    "Child ear discharge kaan behna pus, Ciprofloxacin ear drops",
    "Child threadworms chunne kaatna, Albendazole syrup",
    "Child skin rash ghamori garmi se, Prickly heat powder + Calamine",
    "Newborn jaundice peeliya, Sunlight exposure advice",
    "Malnutrition sookha rog kamzor baccha, Multivitamin + Protein syrup",
    "Teething pain daant nikalte waqt rona/chiddchida, Paracetamol drops",
    "Child asthma wheezing seeti ki awaz, Levosalbutamol syrup",
    "Child constipation poty na aana hard stool, Lactulose syrup",

    # Chronic Diseases / NCDs
    "Hypothyroidism motapa badhna thakan thyroid, Thyroxine 50mcg",
    "High cholesterol lipid badha hua, Atorvastatin 10mg",
    "Diabetic foot ulcer madhumeh ka ghav pairo mein, Amoxicillin-Clavulanate + daily dressing",
    "Heart disease risk chhati mein jalan / dabav, Sorbitrate SOS",
    "Osteoarthritis ghutno ka dard budhapa uthne me takleef, Etoricoxib 90mg",
    "Severe joint pain gathiya hath pair murna, Prednisolone + Diclofenac",
    "Chronic kidney disease pairo mein sujan chehre par sujan, Furosemide 40mg",
    "Gout uric acid high per ke anguthe mein achanak dard, Allopurinol 100mg",
    "Migraine aadhe sir ka dard chakkar aur ulti, Naproxen 500mg",
    "Epilepsy mirgi ke daure jhatke aana mooh se jhaag, Phenytoin 100mg",

    # Skin, Eye, and Ear
    "Conjunctivitis aankh aana laal aankh kichad, Ciprofloxacin eye drops",
    "Cataract motiyabind dhundhla pan nazar kamzor, Eye camp surgical referral",
    "Eye injury khet mein tinka lag gayi, Antibiotic eye drops + eye pad",
    "Vitiligo safed daag leucoderma, Referral to dermatologist",
    "Dandruff severe roosi baal jhadna, Ketoconazole shampoo",
    "Acne pimples muhase jawani, Clindamycin gel",
    "Fungal ear infection kaan mein khujli, Clotrimazole ear drops",
    "Ear wax blockage kaan mail kam sunai dena, Paradichlorobenzene ear drops",
    "Abscess pus bhara phoda mavad, Ichthammol ointment",
    "Eczema purani khujli rash chamdi moti, Clobetasol cream",

    # Pain, Injury & First Aid
    "Back pain kamar dard heavy lifting bojh uthana, Aceclofenac + Thiocolchicoside",
    "Muscle sprain moch aana pair mudna, Diclofenac gel + crepe bandage",
    "Burn wound minor chulhe se jal jana, Silver Sulfadiazine cream",
    "Dog bite pagal kutta kata, Rabies vaccine schedule + TT",
    "Cut wound khet mein hasiya/lohe se kata, TT injection + Povidone dressing",
    "Heel pain aedi dard subah uthne par, Calcaneal spur exercises + NSAIDs",
    "Neck pain cervical gardan dard ghumane me takleef, Ibuprofen 400mg",
    "Shoulder stiffness kandha jaam hath upar nahi jana, Aceclofenac + hot bag sek",
    "Toothache cavity daant me keeda tez dard, Ketorolac 10mg",
    "Head injury minor gir gaya gumda soojan, Observation + Paracetamol",

    # Miscellaneous, Deficiencies & Emergencies
    "B12 deficiency nason mein jhanjhanahat sunn padna, Methylcobalamin 1500mcg",
    "Vitamin D deficiency haddi dard kamzori, Cholecalciferol 60k sachet",
    "Generalized weakness thakan sasti kaam me man nahi, B-Complex capsules",
    "Vertigo chakkar aana aas paas ghumna, Betahistine 16mg",
    "Insomnia neend na aana chinta tension, Alprazolam 0.25mg",
    "Anxiety ghabrahat dil tez dhadakna bechaini, Propranolol 10mg",
    "Kidney stone pain gurde ki pathri ka achanak tez dard, Drotaverine + Mefenamic acid",
    "Enlarged prostate peshab ruk ruk ke aana budhe aadmi, Tamsulosin 0.4mg",
    "Hernia swelling naabhi/groin ke pas sujan khansi se badhna, Surgery referral + Painkiller",
    "Snake bite suspected saap kata (non-poisonous check), Observation + TT + Referral preparation"
]

OUTPUT_FILE = "vaidyaai_training_data.json"

def generate_hindi_medical_conversation(scenario):
    # System prompt to enforce few-shot examples and strict formatting
    system_prompt = """You are an expert AI creating high-quality synthetic training data.
Your goal is to simulate realistic Hindi doctor-patient conversations (Hinglish context, rural Indian patient, formal doctor) and extract the medical data into a STRICT JSON schema.

Here is an example of the desired format:
USER: Generate a realistic Hindi doctor-patient conversation for: Fever 3 days bukhar, Paracetamol 500mg
ASSISTANT: {"transcript":"डॉक्टर: क्या तकलीफ है?\\nमरीज: सर बुखार है तीन दिन से, 102 degree।\\nडॉक्टर: Paracetamol 500mg लो, दिन में तीन बार खाने के बाद। पांच दिन तक।\\nमरीज: ठीक है सर।\\nडॉक्टर: पानी खूब पियो, आराम करो।","medications":[{"name":"Paracetamol","dosage":"500mg","frequency":"thrice daily","timing":"after food","duration":"5 days","hindi_instruction":"खाना खाने के बाद Paracetamol की एक गोली दिन में तीन बार लें।"}],"vitals":[{"type":"temperature","value":"102","unit":"fahrenheit"}],"instructions":[{"text":"Drink plenty of water and rest","hindi_text":"खूब पानी पियें और आराम करें","urgency":"routine","category":"activity"}],"followups":[],"patient_summary_hindi":"आपको 3 दिन से बुखार है। आपको पैरासिटामोल 500mg दिन में तीन बार खाने के बाद लेनी है। खूब पानी पिएं और आराम करें।"}

Output ONLY the raw JSON object, without any markdown formatting like ```json or ```.
"""

    user_prompt = f"""Generate a realistic Hindi doctor-patient conversation for: {scenario}

Rules:
- Natural Hinglish (Hindi + English medical terms mixed)
- Rural Indian patient speaking, formal doctor
- 3-4 exchanges, ~30 seconds when spoken aloud
- Include specific medication, dosage, frequency based on the scenario

Then output ONLY this JSON (no other text):
{{"transcript": "...", "medications": [{{"name":"","dosage":"","frequency":"","timing":"","duration":"","hindi_instruction":""}}], "vitals": [], "instructions": [{{"text":"","hindi_text":"","urgency":"","category":""}}], "followups": [], "patient_summary_hindi": "..."}}"""

    max_retries = 5
    base_delay = 5
    
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="qwen-3-235b-a22b-instruct-2507", # Fallback to llama3.1-70b or 8b if qwen is unavailable on Cerebras
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                max_completion_tokens=1000,
                temperature=0.7
            )
            return response.choices[0].message.content
        except Exception as e:
            error_str = str(e)
            if "429" in error_str or "queue" in error_str.lower() or "too_many_requests" in error_str.lower():
                wait_time = base_delay * (2 ** attempt)  # 5s, 10s, 20s...
                print(f"      [Rate Limited] Cerebras queue is full. Retrying in {wait_time}s... (Attempt {attempt+1}/{max_retries})")
                time.sleep(wait_time)
            else:
                raise e
    
    raise Exception(f"Failed after {max_retries} retries due to rate limits.")

def main():
    dataset = []
    completed_scenarios = set()

    # Load existing data for checkpointing
    if os.path.exists(OUTPUT_FILE):
        try:
            with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
                content = f.read().strip()
                if content:
                    dataset = json.loads(content)
                    for item in dataset:
                        if 'scenario' in item:
                            completed_scenarios.add(item['scenario'])
            print(f"Loaded {len(dataset)} existing records from {OUTPUT_FILE}.")
        except Exception as e:
            print(f"Error loading existing data (starting fresh): {e}")

    for scenario in SCENARIOS:
        if scenario in completed_scenarios:
            print(f"⏭️ Skipping already completed: {scenario[:40]}...")
            continue
            
        try:
            raw = generate_hindi_medical_conversation(scenario)
            # strip markdown if present
            raw = raw.strip().strip("```json").strip("```").strip()
            
            data = json.loads(raw)
            # Add the scenario to the object for future checkpointing tracking
            data['scenario'] = scenario 
            
            dataset.append(data)
            
            # Save incrementally after every successful generation (Checkpointing)
            with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
                json.dump(dataset, f, ensure_ascii=False, indent=2)
                
            completed_scenarios.add(scenario)
            print(f"✅ Generated: {scenario[:40]}...")
            
            time.sleep(1)  # respect rate limits
        except json.JSONDecodeError:
            print(f"❌ JSON Parse Error on {scenario[:40]}... (Model outputted bad JSON)")
            print(f"Raw output: {raw[:100]}...")
        except Exception as e:
            print(f"❌ Error on {scenario[:40]}... : {e}")

    print(f"\nFinished! Total generated examples: {len(dataset)}")
    print("Formatting into HuggingFace dataset format...")
    
    # Optional: Convert to HuggingFace instruction format for fine-tuning
    hf_dataset = []
    for item in dataset:
        # Create a copy without the 'scenario' tag to use in the assistant response
        response_json = dict(item)
        if 'scenario' in response_json:
            del response_json['scenario']
            
        hf_dataset.append({
            "messages": [
                {
                    "role": "user",
                    "content": f"Extract medical info from this Hindi doctor-patient conversation as JSON:\n\n{item.get('transcript', '')}"
                },
                {
                    "role": "assistant",
                    "content": json.dumps(response_json, ensure_ascii=False)
                }
            ]
        })
        
    with open("vaidyaai_finetune_ready.json", "w", encoding="utf-8") as f:
        json.dump(hf_dataset, f, ensure_ascii=False, indent=2)
        
    print(f"Saved {len(hf_dataset)} instruction pairs to vaidyaai_finetune_ready.json")

if __name__ == "__main__":
    if CEREBRAS_API_KEY == "YOUR_CEREBRAS_KEY":
        print("⚠️  WARNING: Please edit generate_synthetic_data.py and add your CEREBRAS_API_KEY before running.")
    else:
        main()
