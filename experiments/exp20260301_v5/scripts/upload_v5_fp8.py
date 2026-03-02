import os
from huggingface_hub import HfApi

# ========================================
# 設定: V5 Iron Guard (FP8) 専用
# ========================================
REPO_ID = "satoyutaka/Qwen3-4B-AgentBench-llm2025_advance_v5_ironguard-fp8"
MODEL_FOLDER = "/Users/yutako/AgentBench-comp/experiments/exp20260301_v5/v5_speed_fp8"

def upload_v5_fp8():
    print(f"🚀 V5 FP8版 (4GB) の最終アップロードを開始します...")
    print(f"Repository: https://huggingface.co/{REPO_ID}")
    
    api = HfApi()
    
    # 完全に新しいリポジトリを作成
    try:
        api.create_repo(repo_id=REPO_ID, exist_ok=True, repo_type="model")
        print("✅ 新リポジトリを準備しました。")
    except Exception as e:
        print(f"⚠️ リポジトリ準備中に通知がありました: {e}")

    # 4GBモデル (FP8) をアップロード
    try:
        print("📦 4.1GBモデルのアップロードを開始します...")
        api.upload_folder(
            folder_path=MODEL_FOLDER,
            repo_id=REPO_ID,
            repo_type="model",
            commit_message="Initial upload of V5 Iron Guard (FP8 Lightweight)"
        )
        print("\n🎉 V5 FP8版のアップロードが完了しました！")
    except Exception as e:
        print(f"\n❌ アップロード中にエラーが発生しました: {e}")

if __name__ == "__main__":
    upload_v5_fp8()
