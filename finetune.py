"""
finetune.py — QLoRA fine-tuning of Mistral-7B-Instruct-v0.2
on ChatDoctor-HealthCareMagic-100k (real doctor-patient conversations).

Run:
    python src/finetune.py

T4 x2 estimate: ~3h for 1 epoch on full 100k samples.
"""

import os
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

import sys
sys.path.append(os.path.dirname(__file__))
from config import (
    BASE_MODEL_ID, DATASET_ID, ADAPTER_PATH, TEST_SET_PATH,
    MAX_SEQ_LEN, TRAIN_EPOCHS, BATCH_SIZE, GRAD_ACCUM, LEARNING_RATE,
    WARMUP_RATIO, LORA_R, LORA_ALPHA, LORA_DROPOUT, LORA_TARGET_MODULES,
    COMPUTE_DTYPE,
)

# ── Prompt template ───────────────────────────────────────────────────────────

SYSTEM_MSG = (
    "You are a helpful medical assistant. "
    "Listen to the patient's description and give an accurate, "
    "clear medical response."
)

def format_prompt(example: dict) -> dict:
    """
    ChatDoctor format:
        instruction: "If you are a doctor..."  (we ignore, use our system msg)
        input:  patient's message
        output: doctor's response
    """
    patient_msg = (example.get("input") or "").strip()
    doctor_resp = (example.get("output") or "").strip()

    if not patient_msg or not doctor_resp:
        return {"text": ""}

    # Mistral instruct template
    text = (
        f"<s>[INST] {SYSTEM_MSG}\n\n"
        f"Patient: {patient_msg} [/INST] "
        f"{doctor_resp} </s>"
    )
    return {"text": text}


# ── Model helpers ─────────────────────────────────────────────────────────────

def get_bnb_config():
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=COMPUTE_DTYPE,  # fp16 for T4
    )

def get_lora_config():
    return LoraConfig(
        r=LORA_R,                         # 16 on T4 x2
        lora_alpha=LORA_ALPHA,            # 32 (always 2x r)
        target_modules=LORA_TARGET_MODULES,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
    )

def load_model_and_tokenizer():
    print(f"Loading {BASE_MODEL_ID} in 4-bit …")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    tokenizer.pad_token    = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=get_bnb_config(),
        device_map="auto",         # spreads across both T4s automatically
        torch_dtype=COMPUTE_DTYPE,
    )
    model.config.use_cache      = False
    model.config.pretraining_tp = 1

    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, get_lora_config())
    model.print_trainable_parameters()

    return model, tokenizer


# ── Training ──────────────────────────────────────────────────────────────────

def main():
    os.makedirs(os.path.dirname(ADAPTER_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(TEST_SET_PATH), exist_ok=True)

    model, tokenizer = load_model_and_tokenizer()

    # Load dataset
    print(f"Loading {DATASET_ID} …")
    raw     = load_dataset(DATASET_ID, split="train")
    dataset = raw.map(format_prompt, remove_columns=raw.column_names)

    # Remove empty rows (bad samples in dataset)
    dataset = dataset.filter(lambda x: len(x["text"]) > 50)

    # 90/10 split — save test set for evaluation
    splits    = dataset.train_test_split(test_size=0.1, seed=42)
    train_set = splits["train"]
    test_set  = splits["test"]
    test_set.save_to_disk(TEST_SET_PATH)
    print(f"Train: {len(train_set):,}  |  Test (saved): {len(test_set):,}")

    # Training args
    # NOTE: fp16=True for T4 — bf16 is Ampere+ only (A100, RTX3090+)
    training_args = TrainingArguments(
        output_dir=ADAPTER_PATH,
        num_train_epochs=TRAIN_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,   # 2 per GPU × 2 GPUs = 4
        gradient_accumulation_steps=GRAD_ACCUM,   # effective batch = 16
        gradient_checkpointing=True,
        optim="paged_adamw_32bit",
        learning_rate=LEARNING_RATE,
        fp16=True,                                # ← fp16 for T4, NOT bf16
        max_grad_norm=0.3,
        warmup_ratio=WARMUP_RATIO,
        lr_scheduler_type="cosine",
        logging_steps=50,
        save_strategy="epoch",
        evaluation_strategy="no",
        report_to="none",
        dataloader_num_workers=2,
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_set,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LEN,
        tokenizer=tokenizer,
        args=training_args,
        packing=False,
    )

    print("Training started …")
    trainer.train()

    trainer.model.save_pretrained(ADAPTER_PATH)
    tokenizer.save_pretrained(ADAPTER_PATH)
    print(f"\n✓ Adapter saved to {ADAPTER_PATH}")


if __name__ == "__main__":
    main()
