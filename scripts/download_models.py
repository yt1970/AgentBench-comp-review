import os
from huggingface_hub import snapshot_download, hf_hub_download
from dotenv import load_dotenv

# .envから環境変数を読み込む
load_dotenv()

def download_model(repo_id, local_dir, is_gguf=False, filename=None):
    print(f"Starting download: {repo_id} to {local_dir}")
    token = os.getenv("HF_TOKEN")
    if not token or token == "your_huggingface_token_here":
        print("Warning: HF_TOKEN is not set or still default in .env. Download might be slow or fail for private/gated models.")
    
    try:
        if is_gguf and filename:
            # GGUFの場合は特定のファイルだけ落とす
            hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                local_dir=local_dir,
                token=token
            )
        else:
            # 標準モデルの場合はまるごと落とす
            snapshot_download(
                repo_id=repo_id,
                local_dir=local_dir,
                local_dir_use_symlinks=False,
                token=token
            )
        print(f"Successfully downloaded {repo_id}")
    except Exception as e:
        print(f"Error downloading {repo_id}: {e}")

if __name__ == "__main__":
    # Student Model (Standard Transformers format) - 4B
    # すでに一部落ちている可能性があるので再開/確認
    download_model("Qwen/Qwen3-4B-Instruct-2507", "models/student")
    
    # Teacher Model (GGUF format) - 30B
    # UnslothのGGUFリポジトリからQ4_K_M.ggufをダウンロード
    # ホワイトリストにある本家リポジトリの派生としてGGUF版を使用
    download_model(
        repo_id="unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF", 
        local_dir="models/teacher", 
        is_gguf=True, 
        filename="Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf"
    )
