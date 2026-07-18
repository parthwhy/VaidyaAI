# VaidyaAI 🩺

> **Autonomous Edge-Capable Clinical Scribing & Prescriptions for Rural India**  
> *Built for the Kaggle Gemma 4 Hackathon 2026*

[![GitHub Pages](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-47614A?style=for-the-badge&logo=github)](https://parthwhy.github.io/VaidyaAI/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Ollama](https://img.shields.io/badge/Ollama-Gemma%204-black?style=for-the-badge&logo=ollama)](https://ollama.ai/)
[![VAD](https://img.shields.io/badge/Silero%20VAD-ONNX-0052FF?style=for-the-badge)](https://github.com/snakers4/silero-vad)

VaidyaAI is an intelligent, edge-capable clinical assistant designed to solve a critical healthcare bottleneck in rural India: the administrative burden on doctors. A doctor speaks naturally in Hindi/Hinglish with a patient; every 30 seconds, audio is captured and processed locally to transcribe speech, filter silence, extract medical entities, and ultimately compile a structured, FHIR-ready prescription accompanied by a patient-friendly Hindi summary.

---

## 🌟 The Core Value Proposition
* **The Goal:** Input a 30-second conversational Hindi/Hinglish audio chunk → Output structured medication lists, vitals, and plain Hindi patient instructions.
* **The Constraint:** End-to-end processing must complete in **under 20 seconds** on standard local hardware (e.g., a laptop in a rural clinic) without cloud dependencies.
* **Privacy by Design:** Patient data remains on the clinic device. No cloud storage is required for core inferencing.

---

## 🏗️ System Architecture

```mermaid
graph TD
    A[Android App / Client] -->|30s WAV PCM-16 Base64| B[FastAPI Endpoint: /process-chunk]
    B --> C[Silero VAD ONNX]
    C -->|Speech Detected| D[Speech-to-Text / Whisper]
    C -->|Silence / Noise| E[Skip Chunk]
    D --> F[Session State Store]
    F -->|End Session Request| G[Gemma 4 via Ollama]
    G --> H[Entity Extractor & Compiler]
    H -->|Structured Output| I[FHIR-Ready JSON Prescription]
    H -->|Plain Devanagari| J[Hindi Patient Instructions]
    I & J --> K[Response to Client]
```

---

## 🧪 Data Engineering: Overcoming Medical Scarcity
One of the most challenging aspects of clinical AI in rural India is the **lack of open-source conversational datasets** in regional dialects (Hindi/Hinglish). Rather than training on sterile, idealized Q&A datasets, we engineered a research-grade **Dual-Agent Synthetic Data Generation Pipeline** located in [`data_pipeline/`](file:///c:/Users/Parth%20Patel/Downloads/VaidyaAi%20-Backend/data_pipeline).

### Key Features of Our Data Engine:
1. **Dual-Agent Dialogue Simulation:**
   Instead of using a single prompt (which generates predictable, formal answers), we split generation between a **Doctor Agent** (following ICD-10 diagnostic trees) and a **Patient Agent** with randomized personalities.
2. **Conversational Archetypes:**
   The Patient Agent adopts clinical personas like *The Rambler* (gives long irrelevant stories), *The Panicker* (stresses about minor details), and *The Intermediary* (a relative describing a child's symptoms). This forces the model to learn to extract information from messy, unstructured conversation.
3. **Self-BLEU Diversity Scoring:**
   We calculate lexical diversity mathematically using Self-BLEU scores to guarantee that the synthetic conversations are structurally diverse and do not repeat prompt templates.
4. **Semantic Deduplication:**
   Before adding any conversation to our training dataset, we check similarity using a `SequenceMatcher`. If the similarity to existing conversations exceeds 85%, it is discarded to prevent model overfitting.

---

## 💻 Tech Stack
* **Backend:** FastAPI (Python), Uvicorn
* **Model Inference (Edge):** Ollama running `gemma4:e4b-it-q4_K_M` (~2.5GB)
* **Voice Activity Detection:** Silero VAD (ONNX format) for real-time silence gating
* **Frontend Demo:** Static HTML5 / Tailwind CSS Dashboard (deployed via GitHub Pages)

---

## 🚀 Quick Start & Setup

### 1. Install Ollama
Download and install Ollama from [ollama.ai](https://ollama.ai).

### 2. Pull the Gemma 4 Model
```bash
ollama pull gemma4:e4b-it-q4_K_M
```

### 3. Download Silero VAD Model
Save the ONNX file into the `vaidya_backend/models/` folder:
```powershell
# Windows PowerShell
Invoke-WebRequest -Uri "https://github.com/snakers4/silero-vad/raw/master/files/silero_vad.onnx" -OutFile "vaidya_backend\models\silero_vad.onnx"
```

### 4. Install Dependencies
```bash
# Install PyTorch (CPU version is sufficient for VAD)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu

# Install FastAPI and other requirements
pip install -r vaidya_backend/requirements.txt
```

### 5. Run the Server
```bash
cd vaidya_backend
python main.py
```
The server will start on `http://0.0.0.0:8765`.

---

## 📡 API Endpoints

| Method | Endpoint | Description | Request/Response Format |
|--------|----------|-------------|-------------------------|
| `GET`  | `/health` | Verifies server and Gemma 4 model status | JSON |
| `POST` | `/process-chunk` | Gated by VAD; processes 30s base64-encoded WAV chunk | JSON |
| `POST` | `/end-session` | Finalizes encounter; returns JSON prescription + Hindi instructions | JSON |

*For complete payload and schema structures, refer to [`docs/Doc1_Integration_Contract.pdf`](file:///c:/Users/Parth%20Patel/Downloads/VaidyaAi%20-Backend/docs/Doc1_Integration_Contract.pdf).*

---

## 📂 Project Structure

```
.
├── vaidya_backend/            # Core Backend FastAPI Application
│   ├── main.py                # App entrypoint & routing
│   ├── config.py              # Constants & system configuration
│   ├── models/                # VAD & Local model wrappers
│   ├── pipeline/              # Chunker, extractor, compiler pipelines
│   ├── schemas/               # Pydantic request/response models
│   └── tests/                 # Unit & Integration test suites
├── data_pipeline/             # Synthetic generation & fine-tuning notebooks
│   ├── VaidyaAI_Finetune.ipynb
│   └── generate_synthetic_data.py
├── docs/                      # ICD-10 matrices, integration briefs, and checklists
└── website/                   # Interactive frontend dashboard (served on gh-pages)
```

---

## 🛡️ Compliance & Safety
VaidyaAI is architected with healthcare compliance principles in mind:
* **Zero Cloud Backing option:** Works fully offline, mitigating HIPAA and local data protection concerns.
* **Doctor-in-the-Loop:** Structured outputs must be verified and signed off by the clinician before generating the final FHIR record.
