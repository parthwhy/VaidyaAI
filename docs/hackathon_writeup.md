# VaidyaAI: Overcoming Medical Data Scarcity with Multi-Agent Synthetic Generation

One of the biggest challenges in building **VaidyaAI**—a real-time medical extraction pipeline for rural India—is the complete lack of open-source conversational data between rural patients and doctors in Hindi/Hinglish. Existing datasets are either entirely in English, overly formal, or structured as rigid Q&A rather than natural, messy human dialogue.

To train an extraction model capable of handling real-world clinic noise, we engineered a **Research-Quality Synthetic Data Pipeline** leveraging a dual-agent LLM architecture.

## What's New & Unique in Our Approach?

### 1. Dual-Agent Generation to Break the "Perfect QA" Bias
Traditional synthetic data generation uses a single prompt (e.g., *"Generate a conversation between a doctor and patient"*). This results in predictable, sterile dialogue where the patient perfectly answers every question.
*   **Our Solution:** We decoupled the generation into two separate LLM API calls with distinct personas.
    *   **The Doctor Agent** focuses purely on diagnosing and prescribing based on the ICD-10 matrix.
    *   **The Patient Agent** is assigned a random persona (e.g., *"The Rambler"*, *"The Panicker"*) and is only fed the doctor's previous turn. 
*   **The Result:** The patient agent frequently interrupts, uses filler words, or gives irrelevant backstory, forcing the transcript to mirror the chaos of a real 30-second clinic interaction.

### 2. Conversational Archetypes
Medical visits aren't just "first-time diagnoses." We implemented a matrix of **8 structural archetypes**, including:
*   Emergency walk-ins (chaotic, short turns)
*   Follow-up visits (adjusting dosages)
*   Non-compliance discussions (patient stopped taking meds)
*   Family member intermediaries (third-person symptom description)

### 3. Objective Diversity Measurement (Self-BLEU)
How do we mathematically prove our synthetic dataset is diverse and not just the LLM repeating the same sentence structures?
*   We implemented **Self-BLEU scoring**. By comparing every generated transcript against the rest of the dataset, we quantify lexical diversity. 
*   A lower Self-BLEU score proves that our multi-agent pipeline generates structurally unique conversations, preventing our extraction model from overfitting to a specific prompt template.

### 4. Bypassing Rate Limits via Agent Splitting
High-speed synthetic generation often hits API rate limits. By splitting the Doctor and Patient agents across two separate API keys and leveraging exponential backoff, we effectively doubled our generation throughput while adhering to strict RPM (Requests Per Minute) limits.

### 5. Semantic Deduplication
Before writing any conversation to our training file, we run a `SequenceMatcher` to calculate similarity against all existing transcripts. If the similarity exceeds 85%, the generation is discarded. This ensures every row in our dataset provides unique gradient signals during fine-tuning.

## Why This Matters for the Hackathon
By engineering the data rather than just prompting for it, VaidyaAI's extraction model learns to ignore rambling, parse through panic, and accurately extract the JSON schema (medications, vitals, follow-ups) regardless of how the patient speaks. This makes our backend genuinely robust enough for deployment in rural Indian healthcare settings.
