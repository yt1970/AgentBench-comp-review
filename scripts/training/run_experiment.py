import os
import argparse
import subprocess
import shutil
from datetime import datetime

# 実験メタデータYAMLのテンプレート
# ユーザーの要望に合わせて日本語でプレースホルダを作成
YAML_TEMPLATE = """# 実験管理用メタデータ
experiment_id: {exp_id}
date: {date}

# --- 実験の企画 ---
concept_training: "{concept_training}"
concept_data: "{concept_data}"
expected_effect: "{expected_effect}"

# --- ハイパーパラメータ・設定 ---
parameters:
  base_model: "{model}"
  dataset_source: "{dataset}"
  iterations: {iters}
  learning_rate: {lr}
  lora_layers: {lora_layers}
  lora_rank: 16
  lora_alpha: 32

# --- 実験結果と振り返り（学習後に手動・自動で記入） ---
actual_result: "{actual_result}"
loss_history: "（例: Start Loss 1.940 -> End Loss XXX）"
next_improvements: "（例: スキーマの数をさらに増やす、イテレーションを増やす等）"
"""

def main():
    parser = argparse.ArgumentParser(description="Experiment Manager for AgentBench-comp")
    parser.add_argument("--model", type=str, default="models/student", help="Path to the base model")
    parser.add_argument("--dataset", type=str, default="data/training_mixed.jsonl", help="Dataset to be copied & used")
    parser.add_argument("--eval-dataset", type=str, default="data/eval_test.jsonl", help="Evaluation dataset")
    parser.add_argument("--iters", type=int, default=2500, help="Number of training iterations (V3 default: 2500)")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--lora-layers", type=int, default=16, help="Target LoRA layers (Qwen2.5-7B has 28 layers)")
    args = parser.parse_args()

    # 1. 実験IDとフォルダの作成
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_id = f"exp_{timestamp}"
    exp_dir = os.path.join("experiments", exp_id)
    
    data_dir = os.path.join(exp_dir, "data")
    scripts_dir = os.path.join(exp_dir, "scripts")
    adapter_dir = os.path.join(exp_dir, "adapter")
    merged_dir = os.path.join(exp_dir, "merged_model")
    logs_dir = os.path.join(exp_dir, "logs")

    for d in [data_dir, scripts_dir, adapter_dir, merged_dir, logs_dir]:
        os.makedirs(d, exist_ok=True)

    print(f"=== 実験ディレクトリを作成しました: {exp_dir} ===")

    # LLMアシスタント（私）との会話に基づく、今回の実験の狙いを自動設定
    concept_training = "V3実験：7Bスケールの脳を活用し、複雑な集計SQLと論理的なAction Planning(ReAct)を完全に習得させる。"
    concept_data = "V3データセット：Thought(思考プロセス)を重視した、強化版SQLデータおよび記憶維持型ALFWorldデータ。"
    expected_effect = "4Bでは到達できなかった高度な推論と、沈黙しない安定した出力を実現する。"

    # 2. メタデータ (YAML) の作成
    yaml_content = YAML_TEMPLATE.format(
        exp_id=exp_id,
        date=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        model=args.model,
        dataset=args.dataset,
        iters=args.iters,
        lr=args.lr,
        lora_layers=args.lora_layers,
        concept_training=concept_training,
        concept_data=concept_data,
        expected_effect=expected_effect,
        actual_result="（評価前）"
    )
    with open(os.path.join(exp_dir, "experiment_info.yaml"), "w", encoding="utf-8") as f:
        f.write(yaml_content)

    # 3. 再現性のためのスクリプトとデータポイントのコピー
    if os.path.exists(args.dataset):
        shutil.copy2(args.dataset, os.path.join(data_dir, "training_data.jsonl"))
    if os.path.exists(args.eval_dataset):
        shutil.copy2(args.eval_dataset, os.path.join(data_dir, "eval_data.jsonl"))
        
    for script_file in [
        "scripts/training/train_lora.py", 
        "scripts/training/merge_export.py", 
        "scripts/generation/gen_sql.py", 
        "scripts/generation/gen_alfworld.py",
        "scripts/evaluation/local_eval.py"
    ]:
        if os.path.exists(script_file):
            shutil.copy2(script_file, scripts_dir)

    # MLX学習用のデータフォーマット準備（trainとvalidのコピー）
    shutil.copy2(args.dataset, os.path.join(data_dir, "train.jsonl"))
    shutil.copy2(args.dataset, os.path.join(data_dir, "valid.jsonl"))

    # 4. 学習の実行コマンド組み立て
    print("学習を開始します (MLX LoRA)...")
    train_log = os.path.join(logs_dir, "train.log")
    
    cmd_train = (
        f"python -m mlx_lm.lora "
        f"--model '{args.model}' "
        f"--train --data '{data_dir}' "
        f"--iters {args.iters} "
        f"--learning-rate {args.lr} "
        f"--num-layers {args.lora_layers} "
        f"--max-seq-length 2048 "
        f"--save-every 100 "
        f"--grad-checkpoint "
        f"--adapter-path '{adapter_dir}' "
        f"> {train_log} 2>&1"
    )

    print(f"実行コマンド: {cmd_train}")
    print(f"※ログは {train_log} に出力されます。")
    subprocess.run(cmd_train, shell=True)
    
    # 5. 学習完了後、マージの実行
    print("学習完了。マージ処理を開始します...")
    merge_log = os.path.join(logs_dir, "merge.log")
    
    cmd_merge = (
        f"python -m mlx_lm.fuse "
        f"--model '{args.model}' "
        f"--adapter-path '{adapter_dir}' "
        f"--save-path '{merged_dir}' "
        f"> {merge_log} 2>&1"
    )
    
    print(f"実行コマンド: {cmd_merge}")
    subprocess.run(cmd_merge, shell=True)
    
    # 5.5. MLXマージ時のtokenizer_config.json互換性問題を修正
    import json
    config_path = os.path.join(merged_dir, "tokenizer_config.json")
    if os.path.exists(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                config = json.load(f)
            
            # extra_special_tokens がリスト形式だと transformers/vLLM でエラーになるため削除または修正
            if "extra_special_tokens" in config and isinstance(config["extra_special_tokens"], list):
                print("互換性のために tokenizer_config.json から extra_special_tokens (list) を削除します。")
                del config["extra_special_tokens"]
                with open(config_path, "w", encoding="utf-8") as f:
                    json.dump(config, f, indent=4, ensure_ascii=False)
        except Exception as e:
            print(f"tokenizer_config.json の修正中にエラーが発生しました: {e}")

    # 6. 学習・マージ済みモデルによる評価用スクリプトの実行とスコア記録
    print("\nモデルのローカル検証を開始します...")
    eval_log_path = os.path.join(logs_dir, "eval.log")
    actual_result_text = "評価エラー（またはスキップ）"
    
    if os.path.exists(os.path.join(data_dir, "eval_data.jsonl")):
        cmd_eval = (
            f"python scripts/evaluation/local_eval.py "
            f"--model '{merged_dir}' "
            f"--test-data '{os.path.join(data_dir, 'eval_data.jsonl')}' "
            f"> {eval_log_path} 2>&1"
        )
        print(f"実行コマンド: {cmd_eval}")
        subprocess.run(cmd_eval, shell=True)
        
        # ログから「最終テストスコア」を抽出
        try:
            with open(eval_log_path, 'r', encoding='utf-8') as f:
                eval_log_text = f.read()
                for line in eval_log_text.splitlines():
                    if "最終テストスコア:" in line:
                        actual_result_text = line.strip()
                        print(f"-> 評価完了: {actual_result_text}")
                        break
        except Exception as e:
            print(f"評価ログの読み込みに失敗しました: {e}")
    else:
        print("評価用データが見つからなかったため、評価をスキップしました。")
        
    # メタデータ(YAML)の結果部分を上書き更新
    yaml_content = yaml_content.replace('actual_result: "（評価前）"', f'actual_result: "{actual_result_text}"')
    with open(os.path.join(exp_dir, "experiment_info.yaml"), "w", encoding="utf-8") as f:
        f.write(yaml_content)

    print("\n" + "="*50)
    print(f"★ すべてのプロセスが完了しました！")
    print(f"実験の全データ・モデルは以下のフォルダ内にパッケージ化されています:")
    print(f" -> {exp_dir}")
    print(f"スコア: {actual_result_text}")
    print("="*50)

if __name__ == "__main__":
    main()
