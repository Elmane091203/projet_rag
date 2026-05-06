"""
Phase 5 — Fine-tuning QLoRA (4-bit) sur le dataset 5G FR.
Modele base : mistralai/Mistral-7B-Instruct-v0.2
Prerequis   : GPU avec >= 8 GB VRAM (ou Google Colab T4 / Kaggle P100).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import BASE_MODEL_FT, FINETUNED_MODEL, DATASET_PATH
import importlib.util as _ilu

def _load_generate_dataset():
    spec = _ilu.spec_from_file_location(
        "generate_dataset",
        Path(__file__).parent / "generate_dataset.py",
    )
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.generate_dataset, mod.OUTPUT_PATH

generate_dataset, OUTPUT_PATH = _load_generate_dataset()

try:
    import torch
    from datasets import Dataset
    from transformers import (
        AutoTokenizer, AutoModelForCausalLM,
        BitsAndBytesConfig, TrainingArguments,
    )
    from peft import LoraConfig, get_peft_model, TaskType
    from trl import SFTTrainer
except ImportError as e:
    print(f"Dependance manquante : {e}")
    print("pip install transformers peft trl datasets bitsandbytes accelerate")
    raise


BNB_CONFIG = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

LORA_CONFIG = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,
    lora_alpha=32,
    lora_dropout=0.1,
    target_modules=[
        "q_proj", "v_proj", "k_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    bias="none",
)


def train(
    base_model: str = BASE_MODEL_FT,
    output_dir: str = FINETUNED_MODEL,
    dataset_path: str = DATASET_PATH,
    num_epochs: int = 3,
):
    if not Path(dataset_path).exists():
        print(f"Dataset non trouve, generation en cours...")
        generate_dataset(dataset_path)

    with open(dataset_path, encoding="utf-8") as f:
        data = json.load(f)
    dataset = Dataset.from_list(data)

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=BNB_CONFIG,
        device_map="auto",
        trust_remote_code=True,
    )
    model = get_peft_model(model, LORA_CONFIG)
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        warmup_steps=10,
        logging_steps=10,
        save_steps=50,
        fp16=True,
        optim="paged_adamw_8bit",
        lr_scheduler_type="cosine",
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=1024,
        args=training_args,
        packing=False,
    )

    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Modele fine-tune sauvegarde dans {output_dir}")


if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("ATTENTION : aucun GPU detecte. Le fine-tuning est tres lent sur CPU.")
        print("Utilisez Google Colab (T4 gratuit) ou Kaggle (P100).")
        sys.exit(1)
    train()
