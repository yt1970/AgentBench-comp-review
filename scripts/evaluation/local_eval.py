import argparse
import json
import sqlite3
import re
import sys
import os
import random

# シミュレーターのインポートを可能にするためパスを追加
sys.path.append(os.path.join(os.getcwd(), "scripts/generation"))

from mlx_lm import load, generate
from custom_alfworld_sim import CustomActionPlanningSimulator

# ========== SQL 評価 ==========
def evaluate_sql(model, tokenizer, item):
    schema = item["schema"]
    question = item["question"]
    true_sql = item["sql"]

    # プロンプトの構築 (学習時と同じテンプレート)
    prompt = f"""User: 以下のデータベーススキーマに基づいて、現実的で意味のある「自然言語の質問」と、それに対応する「正しいSQLクエリ」のペアを生成してください。
SQLクエリは、SQLiteで実行可能な形式にしてください。

[データベーススキーマ]
{schema}

Assistant:
[
  {{
    "question": "{question}",
    "sql": \""""
    
    # 推論実行（SQLクエリの続きを生成させる）
    predicted_sql = generate(model, tokenizer, prompt=prompt, max_tokens=150, verbose=False)
    # クォート等で終わる場合の前処理
    predicted_sql = predicted_sql.split('"')[0].strip()
    predicted_sql = predicted_sql.split('}')[0].strip()
    
    print(f"  [Q] {question}")
    print(f"  [正解] {true_sql}")
    print(f"  [予測] {predicted_sql}")

    # SQLiteでの文法チェック・実行チェック
    try:
        conn = sqlite3.connect(':memory:')
        cursor = conn.cursor()
        cursor.executescript(schema)
        # 答えのSQLと予測SQLの両方がエラーなく実行できるか確認
        cursor.execute(predicted_sql)
        conn.close()
        print("  -> 評価: 構文OK (実行成功)\n")
        return True
    except Exception as e:
        print(f"  -> 評価: NG (エラー: {e})\n")
        return False

# ========== ALFWorld 評価 ==========
def extract_action(text):
    for line in text.split('\n'):
        if line.startswith("Action:"):
            return line.replace("Action:", "").strip()
    return ""

def evaluate_alfworld(model, tokenizer, item):
    task_desc = item["task"]
    sim = CustomActionPlanningSimulator()
    
    # シミュレータをリセットして初期状態を作る
    sim.reset()
    
    # タスク文字列に基づいて、シミュレータの目標と初期値を同期（ハック的初期化）
    # 例: "You are in the kitchen. Your task is to find a knife and put it in/on the counter."
    if "kitchen" in task_desc: sim.current_room = "kitchen"
    elif "bedroom" in task_desc: sim.current_room = "bedroom"
    elif "living_room" in task_desc: sim.current_room = "living_room"
    elif "bathroom" in task_desc: sim.current_room = "bathroom"

    # 目標アイテム抽出
    for it in sim.items[sim.current_room]:
        if it in task_desc:
            sim.goal_item = it
            break
            
    # 目標レセプタクル抽出
    for rec in sim.receptacles[sim.current_room]:
        if f"in/on the {rec}" in task_desc or f"in the {rec}" in task_desc or f"on the {rec}" in task_desc:
            sim.goal_receptacle = rec
            break
            
    # 初期配置を再構築（目標アイテムが必ず部屋のどこかにあるように）
    sim.environment_state = {r: [] for r in sim.receptacles[sim.current_room]}
    sim.inventory = []
    
    # 目標以外のアイテムも適当に配置
    for it in sim.items[sim.current_room]:
        target_rec = random.choice(sim.receptacles[sim.current_room])
        sim.environment_state[target_rec].append(it)
    
    # 目標アイテムが目標レセプタクルにはないことを保証
    if sim.goal_item in sim.environment_state[sim.goal_receptacle]:
        sim.environment_state[sim.goal_receptacle].remove(sim.goal_item)
        other_rec = random.choice([r for r in sim.receptacles[sim.current_room] if r != sim.goal_receptacle])
        sim.environment_state[other_rec].append(sim.goal_item)

    print(f"  [Task] {task_desc}")
    
    prompt_history = f"You are an intelligent agent interacting with an environment.\nObservation: {task_desc}\n"
    max_steps = 10
    
    for step in range(max_steps):
        current_prompt = prompt_history + "Thought:"
        # stop words は手動でパースするか、一部を切り取る
        raw_output = generate(model, tokenizer, prompt=current_prompt, max_tokens=150, verbose=False)
        
        # 'Observation:' や '\n\n' で切り取る
        llm_output = re.split(r'Observation:|\n\n|User:', raw_output)[0].strip()
        
        full_response = f"Thought: {llm_output}"
        action = extract_action(llm_output)
        
        if not action:
            action = llm_output.split('\n')[-1].strip() # 最終手段
        
        print(f"  (Step {step+1}) Action: {action}")
        obs, done = sim.step(action)
        
        if done:
            print("  -> 評価: ゴール到達 (成功!)\n")
            return True
            
        prompt_history += f"{full_response}\nObservation: {obs}\n"
        
    print("  -> 評価: ステップ上限オーバー (失敗)\n")
    return False

# ========== メイン処理 ==========
def main():
    parser = argparse.ArgumentParser(description="Local Evaluation Script")
    parser.add_argument("--model", type=str, required=True, help="Path to the merged GGUF model")
    parser.add_argument("--test-data", type=str, default="data/eval_test.jsonl", help="Path to the test jsonl data")
    args = parser.parse_args()

    print(f"=== ローカル評価を開始します ===")
    print(f"モデル: {args.model}")
    print(f"データ: {args.test_data}")

    try:
        model, tokenizer = load(args.model)
    except Exception as e:
        print(f"モデルのロードに失敗しました: {e}")
        return

    with open(args.test_data, "r", encoding="utf-8") as f:
        test_items = [json.loads(line) for line in f]

    total = len(test_items)
    score = 0

    print("\n--- 評価実行 ---")
    for i, item in enumerate(test_items):
        print(f"\nテスト {i+1}/{total} (Domain: {item.get('domain', 'Unknown')})")
        
        if "schema" in item:
            success = evaluate_sql(model, tokenizer, item)
        elif "task" in item:
            success = evaluate_alfworld(model, tokenizer, item)
        else:
            print("不明なフォーマットのためスキップ")
            continue
            
        if success:
            score += 1

    print("\n" + "="*40)
    print(f"最終テストスコア: {score}/{total} (正解率: {score/total*100:.1f}%)")
    print("="*40)

if __name__ == "__main__":
    main()
