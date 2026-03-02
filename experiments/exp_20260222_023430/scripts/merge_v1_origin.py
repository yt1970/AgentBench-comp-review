import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# ========================================
# 設定: V1 (1st) 実績版の復元
# ========================================
V1_BASE_ID = "satoyutaka/Qwen3-4B-AgentBench-llm2025_advance_1st" # ベースは同じ
V1_EXPERIMENT_DIR = "/Users/yutako/AgentBench-comp/experiments/exp_20260222_023430"
V1_ADAPTER_PATH = os.path.join(V1_EXPERIMENT_DIR, "adapter") # checkpoint-100ではなく直下を指定
# 混合を避けるため独立したフォルダに保存
V1_MERGED_SAVE_PATH = "/Users/yutako/AgentBench-comp/experiments/exp_20260222_023430/merged_model_v1_origin"

def merge_v1():
    print(f"🔄 V1(1st)ベースモデルの読み込み開始...")
    tokenizer = AutoTokenizer.from_pretrained(V1_BASE_ID)
    
    # 確実に正常なサイズにするためBF16でマージ
    model = AutoModelForCausalLM.from_pretrained(
        V1_BASE_ID, 
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True
    )

    print(f"🔗 V1アダプターの結合中... ({V1_ADAPTER_PATH})")
    # V1のアダプターを特定して読み込む
    model = PeftModel.from_pretrained(model, V1_ADAPTER_PATH)
    model = model.merge_and_unload()

    print(f"💾 ローカル保存中 ({V1_MERGED_SAVE_PATH})...")
    os.makedirs(V1_MERGED_SAVE_PATH, exist_ok=True)
    model.save_pretrained(V1_MERGED_SAVE_PATH)
    tokenizer.save_pretrained(V1_MERGED_SAVE_PATH)
    
    print(f"✅ V1 (1st) 実績版の復元マージが完了しました！")

if __name__ == "__main__":
    merge_v1()
