from huggingface_hub import HfApi, login
import os

def upload_v3_speed():
    # V3-speed (7B FP8) の設定
    repo_id = "satoyutaka/Qwen2.5-7B-AgentBench-llm2025_advance_v3-speed"
    model_folder = "/Users/yutako/AgentBench-comp/experiments/exp_20260224_035423/v3_speed_fp8"
    
    print(f"Hugging Faceへ V3-speed (7B FP8) モデルのアップロードを開始します...")
    
    # トークンは環境変数から取得
    token = os.getenv("HUGGING_FACE_HUB_TOKEN") or os.getenv("HF_TOKEN")
    if token:
        login(token=token)
    else:
        # すでにログイン済みか確認
        try:
            from huggingface_hub import whoami
            whoami()
        except:
            print("Error: HF_TOKEN or HUGGING_FACE_HUB_TOKEN is not set, and not logged in.")
            return

    api = HfApi()
    
    # リポジトリの作成 (存在しない場合)
    api.create_repo(repo_id=repo_id, exist_ok=True, repo_type="model")
    print(f"Repository: https://huggingface.co/{repo_id}")
    
    # フォルダ全体のアップロード
    print(f"Uploading {model_folder}...")
    api.upload_folder(
        folder_path=model_folder,
        repo_id=repo_id,
        repo_type="model",
        commit_message="V3-speed: FP8 quantized version for high-speed evaluation"
    )
    
    print("✅ V3-speed モデルのアップロードが完了しました！")

if __name__ == "__main__":
    upload_v3_speed()
