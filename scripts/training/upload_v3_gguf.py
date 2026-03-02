from huggingface_hub import HfApi, login
import os

def upload_v3_gguf():
    # V3 (7Bモデル) GGUF量子化版の設定
    repo_id = "satoyutaka/Qwen2.5-7B-AgentBench-llm2025_advance_v3-GGUF"
    gguf_path = "/Users/yutako/AgentBench-comp/experiments/exp_20260224_035423/v3_Q4_K_M.gguf"
    
    print(f"Hugging Faceへ V3 (7B) GGUFモデルのアップロードを開始します...")
    
    # トークンは環境変数から取得、または保存されているものを使用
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
    api.create_repo(repo_id=repo_id, exist_ok=True)
    print(f"Repository: https://huggingface.co/satoyutaka/Qwen2.5-7B-AgentBench-llm2025_advance_v3-GGUF")
    
    # GGUFファイルのアップロード
    print(f"Uploading {gguf_path}...")
    api.upload_file(
        path_or_fileobj=gguf_path,
        path_in_repo="qwen2.5-7b-v3-q4_k_m.gguf",
        repo_id=repo_id,
        commit_message="V3-GGUF: Optimized 4-bit quantization for high-speed inference"
    )
    
    # 簡易なREADMEのアップロード
    readme_content = f"""# Qwen2.5-7B-AgentBench-llm2025_advance_v3-GGUF

This is the **GGUF quantized version** of the specialized Agent model for **AgentBench-comp**.

## Model Details
- **Base Model**: Qwen2.5-7B-Instruct
- **Quantization**: Q4_K_M (4-bit)
- **Purpose**: High-speed inference to avoid timeouts in evaluation environments.

## Usage with vLLM
```bash
python3 -m vllm.entrypoints.openai.api_server \\
  --model {repo_id} \\
  --tokenizer Qwen/Qwen2.5-7B-Instruct \\
  --max-model-len 8192
```
"""
    api.upload_file(
        path_or_fileobj=readme_content.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo_id,
        commit_message="Add GGUF README"
    )

    print("✅ V3 GGUFモデルのアップロードが完了しました！")

if __name__ == "__main__":
    upload_v3_gguf()
