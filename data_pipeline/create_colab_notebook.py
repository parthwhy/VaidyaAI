import json

cells = []

def add_markdown(text):
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.split("\n")]
    })

def add_code(code):
    cells.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [line + "\n" for line in code.split("\n")]
    })

add_markdown("""# VaidyaAI: Gemma LoRA Fine-Tuning with Unsloth
This notebook is designed to be run on **Google Colab** (using a free T4 GPU). It takes your generated `advanced_training_data.json` and fine-tunes a quantized Gemma model to perfect its medical extraction capabilities.

## 1. Install Dependencies
We use Unsloth because it makes fine-tuning 2x faster and uses 70% less VRAM.""")

add_code("""!pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
!pip install --no-deps "xformers<0.0.27" "trl<0.9.0" peft accelerate bitsandbytes""")

add_markdown("""## 2. Load Model & Weights
We load a 4-bit quantized version of Gemma. Unsloth will automatically download the optimized weights.""")

add_code("""from unsloth import FastLanguageModel
import torch

max_seq_length = 2048 # Supports up to 8192
dtype = None # None for auto detection. Float16 for Tesla T4, Bfloat16 for Ampere+
load_in_4bit = True # Use 4bit quantization to reduce memory usage. Can be False.

# Load the base model (Unsloth supports gemma-7b, gemma-2b, etc.)
# If you want to use the latest available, change this to the appropriate unsloth handle.
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/gemma-7b-it-bnb-4bit", # Or "unsloth/gemma-2-9b-it-bnb-4bit"
    max_seq_length = max_seq_length,
    dtype = dtype,
    load_in_4bit = load_in_4bit,
)

# Set up LoRA adapter
model = FastLanguageModel.get_peft_model(
    model,
    r = 16, # Choose any number > 0 ! Suggested 8, 16, 32, 64, 128
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj",],
    lora_alpha = 16,
    lora_dropout = 0, # Supports any, but = 0 is optimized
    bias = "none",    # Supports any, but = "none" is optimized
    use_gradient_checkpointing = "unsloth", # True or "unsloth" for very long context
    random_state = 3407,
    use_rslora = False,
    loftq_config = None,
)""")

add_markdown("""## 3. Data Preparation
Upload your `advanced_training_data.json` to the Colab files pane before running this block.
This prepares the formatting so the model learns to map the transcript directly to the JSON schema.""")

add_code("""import json
from datasets import Dataset

# Load your generated data
with open("advanced_training_data.json", "r", encoding="utf-8") as f:
    raw_data = json.load(f)

formatted_data = {"text": []}
prompt_template = \"\"\"<bos><start_of_turn>user
Extract medical data from this rural Indian clinic transcript into strict JSON.
Transcript: {transcript}<end_of_turn>
<start_of_turn>model
{json_output}<end_of_turn>\"\"\"

for item in raw_data:
    transcript = item.pop("transcript", "")
    # Remove scenario, archetype, persona from the training output if they exist
    item.pop("scenario", None)
    item.pop("archetype", None)
    item.pop("persona", None)
    
    json_output = json.dumps(item, ensure_ascii=False, indent=2)
    formatted_data["text"].append(prompt_template.format(transcript=transcript, json_output=json_output))

dataset = Dataset.from_dict(formatted_data)
print(f"Loaded {len(dataset)} training examples.")""")

add_markdown("""## 4. Train the Model""")

add_code("""from trl import SFTTrainer
from transformers import TrainingArguments

trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = max_seq_length,
    dataset_num_proc = 2,
    packing = False, # Can make training 5x faster for short sequences.
    args = TrainingArguments(
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4,
        warmup_steps = 5,
        max_steps = 60, # Change to num_train_epochs = 1 for full run
        learning_rate = 2e-4,
        fp16 = not torch.cuda.is_bf16_supported(),
        bf16 = torch.cuda.is_bf16_supported(),
        logging_steps = 1,
        optim = "adamw_8bit",
        weight_decay = 0.01,
        lr_scheduler_type = "linear",
        seed = 3407,
        output_dir = "outputs",
    ),
)

trainer_stats = trainer.train()""")

add_markdown("""## 5. Save the Fine-Tuned Model
We save the LoRA weights, which you can later load into your local VaidyaAI backend.""")

add_code("""# Save the LoRA adapter locally in Colab
model.save_pretrained("vaidyaai_lora_model") # Local saving
tokenizer.save_pretrained("vaidyaai_lora_model")

# If you want to merge it into a full GGUF for Ollama:
# model.save_pretrained_gguf("vaidyaai_model", tokenizer, quantization_method = "q4_k_m")
print("Model saved successfully!")""")

notebook = {
  "cells": cells,
  "metadata": {
    "colab": {
      "provenance": []
    },
    "kernelspec": {
      "display_name": "Python 3",
      "name": "python3"
    },
    "language_info": {
      "name": "python"
    }
  },
  "nbformat": 4,
  "nbformat_minor": 0
}

with open("VaidyaAI_Finetune.ipynb", "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=2, ensure_ascii=False)
print("Notebook created successfully!")
