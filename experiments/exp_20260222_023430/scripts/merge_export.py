import os
import argparse
import subprocess

def main():
    from datetime import datetime
    
    parser = argparse.ArgumentParser(description="Merge MLX LoRA adapter with base model and export to HF format")
    parser.add_argument("--base-model", type=str, default="models/student", help="Path to the base model")
    parser.add_argument("--adapter-path", type=str, default="models/adapters/qwen-agent-adapter", help="Path to the trained adapter")
    parser.add_argument("--save-path", type=str, default="models/merged_student", help="Base output path for the merged HF model")
    args = parser.parse_args()
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = f"{args.save_path}_{timestamp}"
    
    print("=" * 50)
    print("MLX LoRA Adapter Merging & Export (Hugging Face Format)")
    print(f"Base Model    : {args.base_model}")
    print(f"Adapter       : {args.adapter_path}")
    print(f"Output Path   : {output_path}")
    print("=" * 50)
    
    # MLX-LM の fuse（マージ）コマンドを使って標準フォーマット（safetensors）にエクスポートする
    # --export-gguf などのフラグもありますが、HuggingFaceの推論サーバー等で使う場合は
    # デフォルトのsafetensors形式で出力し、後で必要ならGGUFにします。
    
    if not os.path.exists(args.adapter_path):
        print(f"エラー: アダプターが見つかりません。学習が完了しているか確認してください: {args.adapter_path}")
        return
        
    cmd = [
        "python", "-m", "mlx_lm.fuse",
        "--model", args.base_model,
        "--adapter-path", args.adapter_path,
        "--save-path", output_path
    ]
    
    print("\n以下のコマンドでマージ処理を開始します:")
    print(" ".join(cmd))
    print("\nマージ後、モデルは Hugging Face 互換の safetensors 形式として保存されます。")
    print("これにより、他のサーバーの PyTorch や vLLM 環境でもそのまま読み込んで推論可能になります！")
    
    subprocess.run(cmd, check=True)

if __name__ == "__main__":
    main()
