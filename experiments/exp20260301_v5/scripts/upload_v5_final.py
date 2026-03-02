import os
from huggingface_hub import HfApi

# ========================================
# 設定
# ========================================
REPO_ID = "satoyutaka/Qwen3-4B-AgentBench-llm2025_advance_1st"
MODEL_FOLDER = "/Users/yutako/AgentBench-comp/experiments/exp20260301_v5/merged_model"

def upload_model():
    print(f"🚀 Hugging Faceへのアップロードを開始します...")
    print(f"Repository: https://huggingface.co/{REPO_ID}")
    print(f"Source Folder: {MODEL_FOLDER}")
    
    api = HfApi()
    
    # リポジトリの準備
    try:
        api.create_repo(repo_id=REPO_ID, exist_ok=True, repo_type="model")
        print("✅ リポジトリの準備が完了しました。")
    except Exception as e:
        print(f"⚠️ リポジトリ準備中に通知がありました: {e}")

    # アップロード実行
    try:
        print("📦 ファイルのアップロードを開始します（これには2時間〜かかる可能性があります）...")
        api.upload_folder(
            folder_path=MODEL_FOLDER,
            repo_id=REPO_ID,
            repo_type="model",
            commit_message="Final V5 Iron Guard DPO merged model"
        )
        print("\n🎉 アップロードが完全に完了しました！")
    except Exception as e:
        print(f"\n❌ アップロード中にエラーが発生しました: {e}")
        print("💡 `huggingface-cli login` が完了しているか確認してください。")

if __name__ == "__main__":
    upload_model()
