import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# ========================================
# 設定
# ========================================
BASE_MODEL_ID = "satoyutaka/Qwen3-4B-AgentBench-llm2025_advance_1st"
ADAPTER_PATH = "/Users/yutako/AgentBench-comp/experiments/exp20260301_v5/adapters"
MERGED_SAVE_PATH = "/Users/yutako/AgentBench-comp/experiments/exp20260301_v5/merged_model"

def merge_model():
    print(f"🔄 1/3: ベースモデルの読み込み開始 ({BASE_MODEL_ID})...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    
    # メモリ不足を避けるためCPUで読み込み、float32でマージを行います。
    device = "cpu"
    
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, 
        torch_dtype=torch.float32,
        device_map=device,
        trust_remote_code=True
    )

    print(f"🔗 2/3: DPOアダプターの読み込みと結合 ({ADAPTER_PATH})...")
    model = PeftModel.from_pretrained(model, ADAPTER_PATH)
    model = model.merge_and_unload()

    print(f"💾 3/3: マージ済みモデルのローカル保存 ({MERGED_SAVE_PATH})...")
    if not os.path.exists(MERGED_SAVE_PATH):
        os.makedirs(MERGED_SAVE_PATH)
        
    model.save_pretrained(MERGED_SAVE_PATH)
    tokenizer.save_pretrained(MERGED_SAVE_PATH)
    
    print(f"✅ マージ完了！保存先: {MERGED_SAVE_PATH}")

if __name__ == "__main__":
    merge_model()
