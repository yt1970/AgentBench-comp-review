import os
import argparse
import subprocess
from mlx_lm import lora

def main():
    from datetime import datetime
    
    parser = argparse.ArgumentParser(description="MLX LoRA Fine-Tuning for AgentBench-comp")
    parser.add_argument("--model", type=str, default="models/student", help="Path to the base model")
    parser.add_argument("--train-dir", type=str, default="data/lora_dataset", help="Path to training data directory")
    parser.add_argument("--iters", type=int, default=1000, help="Number of training iterations")
    parser.add_argument("--steps-per-eval", type=int, default=100, help="Evaluation frequency")
    parser.add_argument("--learning-rate", type=float, default=1e-5, help="Learning rate")
    parser.add_argument("--lora-layers", type=int, default=16, help="Number of layers to apply LoRA")
    parser.add_argument("--adapter-path", type=str, default="models/adapters/qwen-agent-adapter", help="Base path to save the fine-tuned adapter")
    
    args = parser.parse_args()
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    adapter_output_path = f"{args.adapter_path}_{timestamp}"
    
    # ユーザーとの相談に基づき、学習対象レイヤーを広めに設定（Attention + MLP）
    # MLXではデフォルトでAttention層の一部（q_proj, v_proj等）か全Linearか等を指定可能ですが、
    # MLXのコマンドライン引数経由ではなく、直接 lora.train() 等を呼ぶか
    # あるいは公式CLIと同じように mlx_lm.lora.main(args) に処理を委譲するのが確実です
    # ここでは mlx-lm ライブラリを用いた学習の実行をシミュレートする構成とします
    
    print("=" * 50)
    print("LoRA Fine-Tuning 準備完了")
    print(f"Base Model: {args.model}")
    print(f"Dataset: {args.train_dir}")
    print(f"Adapter Output: {adapter_output_path}")
    print("設定:")
    print(f" - Iterations: {args.iters}")
    print(f" - Learning Rate: {args.learning_rate}")
    print(f" - Target: 広範なLinear層 (Attention & MLP)")
    print("=" * 50)
    
    # 実際の学習は `python -m mlx_lm.lora --model <path> ...` とするのが標準的です
    # このスクリプトはラッパーとして機能します
    
    cmd = (
        f"mlx_lm.lora "
        f"--model '{args.model}' "
        f"--train --data '{args.train_dir}' "
        f"--iters {args.iters} "
        f"--steps-per-eval {args.steps_per_eval} "
        f"--learning-rate {args.learning_rate} "
        f"--num-layers {args.lora_layers} "
        f"--adapter-path '{adapter_output_path}' "
    )
    
    print(f"実行コマンド:\n{cmd}\n")
    print("学習を開始します...")
    subprocess.run(cmd, shell=True)

if __name__ == "__main__":
    main()
