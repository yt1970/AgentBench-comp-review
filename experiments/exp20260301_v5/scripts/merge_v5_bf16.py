import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# ========================================
# 設定: BF16 (約8GB) 専用
# ========================================
BASE_MODEL_ID = "satoyutaka/Qwen3-4B-AgentBench-llm2025_advance_1st"
ADAPTER_PATH = "/Users/yutako/AgentBench-comp/experiments/exp20260301_v5/adapters"
# 別フォルダに保存してFP32版と干渉させない
MERGED_SAVE_PATH = "/Users/yutako/AgentBench-comp/experiments/exp20260301_v5/merged_model_bf16"

def merge_model():
    print(f"🔄 1/3: ベースモデルの読み込み (BF16指定)...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    
    # 正常なサイズのBF16にするためにdtypeを明示
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, 
        torch_dtype=torch.bfloat16, # ここをBF16にすることで8GBになります
        device_map="cpu",
        trust_remote_code=True
    )

    print(f"🔗 2/3: アダプターの結合...")
    model = PeftModel.from_pretrained(model, ADAPTER_PATH)
    model = model.merge_and_unload()

    print(f"💾 3/3: 保存中 ({MERGED_SAVE_PATH})...")
    if not os.path.exists(MERGED_SAVE_PATH):
        os.makedirs(MERGED_SAVE_PATH)
        
    model.save_pretrained(MERGED_SAVE_PATH)
    tokenizer.save_pretrained(MERGED_SAVE_PATH)
    
    # READMEのコピーなどは後で行う
    print(f"✅ BF16版マージ完了！ 保存先: {MERGED_SAVE_PATH}")

if __name__ == "__main__":
    merge_model()
