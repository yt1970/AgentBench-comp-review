import os
from huggingface_hub import HfApi

def upload_model():
    # 設定情報
    repo_id = "satoyutaka/Qwen2.5-4B-AgentBench-llm2025_advance_1st"
    model_folder = "/Users/yutako/AgentBench-comp/experiments/exp_20260222_025202/merged_model"
    
    print(f"Hugging Faceへアップロードを開始します...")
    print(f"Repository: https://huggingface.co/{repo_id}")
    
    api = HfApi()
    
    # リポジトリの作成（存在すればスキップ）
    try:
        api.create_repo(repo_id=repo_id, exist_ok=True, repo_type="model")
        print("リポジトリの準備が完了しました。")
    except Exception as e:
        print(f"リポジトリ準備中に通知がありました（無視して続行可能）: {e}")

    # フォルダのアップロード（大容量ファイルも自動的にLFSで処理されます）
    try:
        print("ファイルのアップロードを開始します。これには数分〜数十分かかる場合があります...")
        api.upload_folder(
            folder_path=model_folder,
            repo_id=repo_id,
            repo_type="model",
            commit_message="Initial upload of AgentBench fine-tuned model"
        )
        print("\n🎉 アップロードが完全に完了しました！")
    except Exception as e:
        print(f"\n❌ アップロード中にエラーが発生しました: {e}")
        print("`huggingface-cli login` が完了しているか確認してください。")

if __name__ == "__main__":
    upload_model()
