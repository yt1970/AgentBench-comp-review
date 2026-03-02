import os
from huggingface_hub import HfApi

# ========================================
# 設定: V5 独立リポジトリ (上書き防止)
# ========================================
REPO_ID = "satoyutaka/Qwen3-4B-AgentBench-llm2025_advance_v5_ironguard"
# 先ほどマージ完了したはずのBF16版を指定
MODEL_FOLDER = "/Users/yutako/AgentBench-comp/experiments/exp20260301_v5/merged_model_bf16"

def upload_model():
    print(f"🚀 V5専用リポジトリへのアップロードを開始します...")
    print(f"Repository: https://huggingface.co/{REPO_ID}")
    
    api = HfApi()
    
    # 完全に新しいリポジトリを作成
    try:
        api.create_repo(repo_id=REPO_ID, exist_ok=True, repo_type="model")
        print("✅ 新リポジトリの準備が完了しました。")
    except Exception as e:
        print(f"⚠️ リポジトリ準備中に通知がありました: {e}")

    # BF16版（正規サイズ）をアップロード
    try:
        print("📦 8GBモデルのアップロードを開始します...")
        api.upload_folder(
            folder_path=MODEL_FOLDER,
            repo_id=REPO_ID,
            repo_type="model",
            commit_message="Initial upload of V5 Iron Guard (BF16)"
        )
        print("\n🎉 V5独立リポジトリへのアップロードが完了しました！")
    except Exception as e:
        print(f"\n❌ アップロード中にエラーが発生しました: {e}")

if __name__ == "__main__":
    upload_model()
