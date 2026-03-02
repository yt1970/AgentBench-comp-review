import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from huggingface_hub import HfApi

# ========================================
# 設定
# ========================================
BASE_MODEL_ID = "satoyutaka/Qwen3-4B-AgentBench-llm2025_advance_1st"
# Hugging Faceのアップロード先リポジトリ（V1のベースと同じ場所に上書きする仕様）
REPO_ID = "satoyutaka/Qwen3-4B-AgentBench-llm2025_advance_1st" 
ADAPTER_PATH = "/Users/yutako/AgentBench-comp/experiments/exp20260301_v5/adapters"
MERGED_SAVE_PATH = "/Users/yutako/AgentBench-comp/experiments/exp20260301_v5/merged_model"

def merge_model():
    print(f"🔄 1/3: ベースモデルの読み込み開始 ({BASE_MODEL_ID})...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    
    # Macのメモリ節約のため基本CPUで処理
    device = "cpu"
    
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, 
        torch_dtype=torch.float32, # CPUマージはfloat32が安全
        device_map=device,
        trust_remote_code=True
    )

    print(f"🔗 2/3: DPOアダプターの読み込みと結合 ({ADAPTER_PATH})...")
    model = PeftModel.from_pretrained(model, ADAPTER_PATH)
    model = model.merge_and_unload()

    print(f"💾 3/3: マージ済みモデルのローカル保存 ({MERGED_SAVE_PATH})...")
    model.save_pretrained(MERGED_SAVE_PATH)
    tokenizer.save_pretrained(MERGED_SAVE_PATH)
    
    print("✅ マージ完了！")

def upload_model():
    print(f"\n🚀 Hugging Faceへのアップロードを開始します...")
    print(f"Repository: https://huggingface.co/{REPO_ID}")
    
    api = HfApi()
    
    try:
        api.create_repo(repo_id=REPO_ID, exist_ok=True, repo_type="model")
    except Exception as e:
        pass # 既存の場合は無視
        
    try:
        api.upload_folder(
            folder_path=MERGED_SAVE_PATH,
            repo_id=REPO_ID,
            repo_type="model",
            commit_message="Update with Iron Guard V5 DPO training"
        )
        print("\n🎉 Hugging Faceへのアップロードが完了しました！")
    except Exception as e:
        print(f"\n❌ アップロード中にエラーが発生しました: {e}")
        print("`huggingface-cli login` が完了しているか確認してください。")

def main():
    # 1. マージの実行
    merge_model()
    # 2. HFへのアップロード
    upload_model()

if __name__ == "__main__":
    main()
