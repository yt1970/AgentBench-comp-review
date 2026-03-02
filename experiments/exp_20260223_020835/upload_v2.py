import os
from huggingface_hub import HfApi, create_repo

def upload_to_hf():
    repo_id = "satoyutaka/Qwen2.5-4B-AgentBench-llm2025_advance_v2"
    local_model_path = "/Users/yutako/AgentBench-comp/experiments/exp_20260223_020835/merged_model"
    
    api = HfApi()
    
    print(f"Hugging Faceへアップロードを開始します...")
    print(f"Repository: https://huggingface.co/{repo_id}")
    
    try:
        create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
        print("リポジトリの準備が完了しました。")
        
        print("ファイルのアップロードを開始します。これには数分〜数十分かかる場合があります...")
        api.upload_folder(
            folder_path=local_model_path,
            repo_id=repo_id,
            repo_type="model",
            commit_message="V2 release: Improved SQL aggregation and expanded context to 2048."
        )
        print(f"\n🎉 アップロードが完全に完了しました！")
        print(f"URL: https://huggingface.co/{repo_id}")
        
    except Exception as e:
        print(f"エラーが発生しました: {e}")

if __name__ == "__main__":
    upload_to_hf()
