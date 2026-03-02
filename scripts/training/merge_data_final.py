import json
import random
import os

def format_sql(item):
    system_prompt = "You are a helpful assistant that generates SQL queries based on database schemas. Output only valid JSON containing 'question' and 'sql'."
    user_content = f"以下のデータベーススキーマに基づいて、質問に答えるSQLクエリを生成してください。\n\n[データベーススキーマ]\n{item['schema']}\n\n[質問]\n{item['question']}"
    assistant_content = json.dumps([{"question": item['question'], "sql": item['sql']}], ensure_ascii=False)
    
    return f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{user_content}<|im_end|>\n<|im_start|>assistant\n{assistant_content}<|im_end|>"

def format_alfworld(item):
    system_prompt = "You are an intelligent agent interacting with an environment.\nYou must explore the environment to achieve your given task.\nAt each step, you must output a 'Thought:' explaining your reasoning, followed by an 'Action:' to take.\nThe environment will respond with an 'Observation:'."
    # トラジェクトリはすでに ReAct 形式で保存されている
    trajectory = item['trajectory']
    
    # trajectory の最初の Observation を抽出して User 入力とし、残りを Assistant 出力とする
    # Observation: ...\nThought: ...\nObservation: ...
    marker = "\nThought:"
    split_idx = trajectory.find(marker)
    if split_idx != -1:
        user_content = trajectory[:split_idx].replace("Observation: ", "").strip()
        assistant_content = trajectory[split_idx:].strip()
    else:
        user_content = item['task']
        assistant_content = trajectory
        
    return f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{user_content}<|im_end|>\n<|im_start|>assistant\n{assistant_content}<|im_end|>"

def main():
    combined_data = []
    
    # SQLデータの読み込み
    sql_path = "data/db_bench_synthetic.jsonl"
    if os.path.exists(sql_path):
        with open(sql_path, 'r', encoding='utf-8') as f:
            for line in f:
                item = json.loads(line)
                combined_data.append({"text": format_sql(item)})
                
    # ALFWorldデータの読み込み
    alfworld_path = "data/alfworld_synthetic.jsonl"
    if os.path.exists(alfworld_path):
        with open(alfworld_path, 'r', encoding='utf-8') as f:
            for line in f:
                item = json.loads(line)
                combined_data.append({"text": format_alfworld(item)})
                
    # シャッフル
    random.shuffle(combined_data)
    
    # 保存
    output_path = "data/final_training_v1.jsonl"
    with open(output_path, 'w', encoding='utf-8') as f:
        for item in combined_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
            
    print(f"合計 {len(combined_data)} 件のデータを結合しました: {output_path}")

if __name__ == "__main__":
    main()
