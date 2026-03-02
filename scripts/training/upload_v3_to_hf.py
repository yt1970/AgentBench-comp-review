import os
from huggingface_hub import HfApi, login

def upload_v3_model():
    # V3 (7Bモデル) 用の設定情報
    # ユーザー名 satoyutaka を引き継ぎ、V3であることを明示
    repo_id = "satoyutaka/Qwen2.5-7B-AgentBench-llm2025_advance_v3-BF16"
    model_folder = "/Users/yutako/AgentBench-comp/experiments/exp_20260224_035423/merged_model_bf16"
    
    print(f"Hugging Faceへ V3 (7B) モデルのアップロードを開始します...")
    
    # トークンの入力を促す（ユーザーから提供される前提）
    token = os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        print("エラー: 環境変数 HUGGING_FACE_HUB_TOKEN が設定されていません。")
        token = input("Hugging Face トークンを入力してください: ")
    
    try:
        login(token=token)
        print("ログインに成功しました。")
    except Exception as e:
        print(f"ログイン失敗: {e}")
        return

    api = HfApi()
    
    # リポジトリの作成
    print(f"Repository: https://huggingface.co/{repo_id}")
    try:
        api.create_repo(repo_id=repo_id, exist_ok=True, repo_type="model")
        print("リポジトリの準備が完了しました。")
    except Exception as e:
        print(f"リポジトリ準備中: {e}")

    # フォルダのアップロード
    try:
        print(f"フォルダ {model_folder} のアップロードを開始します...")
        api.upload_folder(
            folder_path=model_folder,
            repo_id=repo_id,
            repo_type="model",
            commit_message="V3: Qwen2.5-7B fine-tuned with enhanced SQL/ALFWorld data (Iter 1500)"
        )
        print("\n🎉 V3 モデルのアップロードが完了しました！")
    except Exception as e:
        print(f"\n❌ アップロード中にエラーが発生しました: {e}")

if __name__ == "__main__":
    upload_v3_model()
