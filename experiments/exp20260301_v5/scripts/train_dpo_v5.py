import os
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import DPOTrainer, DPOConfig

# ========================================
# 設定
# ========================================
MODEL_ID = "satoyutaka/Qwen3-4B-AgentBench-llm2025_advance_1st"
DATA_PATH = "/Users/yutako/AgentBench-comp/experiments/exp20260301_v5/data/dpo_train_teacher.jsonl"
OUTPUT_DIR = "/Users/yutako/AgentBench-comp/experiments/exp20260301_v5/adapters"

def main():
    print(f"🚀 Starting DPO Training: {MODEL_ID}")

    # 1. デバイス設定 (Mac MPS 対応)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    if torch.cuda.is_available(): device = "cuda"
    print(f"💻 Using device: {device}")

    # 2. トークナイザーのロード
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token

    # 3. データセットのロード
    dataset = load_dataset("json", data_files=DATA_PATH, split="train")
    
    # 4. モデルのロード (4-bit 量子化でメモリ節約)
    # Macでは bitsandbytes が動かない場合があるため、一旦 BF16/FP16 で試行
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16 if device != "cpu" else torch.float32,
        device_map=device,
        trust_remote_code=True
    )
    
    # 5. LoRA 設定
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    # 6. DPOTrainer 設定
    training_args = DPOConfig(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=5e-7, # 薄く DPO するための極低学習率
        lr_scheduler_type="cosine",
        num_train_epochs=1,
        save_steps=50,
        logging_steps=1,
        remove_unused_columns=False,
        bf16=True if device == "cuda" else False, # Macでは明示的に指定しない
        max_steps=100, # デモ用に短く設定
        report_to="none",
        beta=0.1,
        max_length=2048,
    )

    dpo_trainer = DPOTrainer(
        model,
        ref_model=None, # Noneにすると自動的にPEFTモデルのベースをリファレンスにする(メモリ節約)
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    # 7. 学習開始
    print("🔥 Training started...")
    dpo_trainer.train()

    # 8. 保存
    print(f"💾 Saving adapter to {OUTPUT_DIR}...")
    dpo_trainer.model.save_pretrained(OUTPUT_DIR)
    
    print("\n✅ DPO Training Complete!")

if __name__ == "__main__":
    main()
