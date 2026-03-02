import os
from huggingface_hub import HfApi

# ========================================
# 設定: V5 FP32 退避用 (15GB)
# ========================================
REPO_ID = "satoyutaka/Qwen3-4B-AgentBench-llm2025_advance_v5_ironguard-fp32"
# 先ほど1stを上書きしたのと同じフォルダ (15GB版)
MODEL_FOLDER = "/Users/yutako/AgentBench-comp/experiments/exp20260301_v5/merged_model"

def backup_fp32():
    print(f"🚀 V5 FP32版の退避アップロードを開始します...")
    api = HfApi()
    
    # 完全に新しいリポジトリを作成
    try:
        api.create_repo(repo_id=REPO_ID, exist_ok=True, repo_type="model")
        print(f"✅ 退避用リポジトリの準備が完了しました: {REPO_ID}")
    except Exception as e:
        print(f"⚠️ リポジトリ準備中に通知がありました: {e}")

    # 15GB版（FP32）をアップロード
    try:
        print("📦 15GBモデルのアップロードを開始します...")
        api.upload_folder(
            folder_path=MODEL_FOLDER,
            repo_id=REPO_ID,
            repo_type="model",
            commit_message="Backup upload of V5 Iron Guard (FP32 - 15GB)"
        )
        print("\n🎉 V5 FP32版の確保が完了しました！")
    except Exception as e:
        print(f"\n❌ アップロード中にエラーが発生しました: {e}")

if __name__ == "__main__":
    backup_fp32()
