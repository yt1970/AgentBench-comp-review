import json
import os
import random

def format_sql_data(item):
    """DB BenchのデータをQwen Chat Template形式に変換"""
    user_content = f"DATABASE SCHEMA:\n{item['schema']}\n\nQUESTION:\n{item['question']}\n\nPlease write a SQL query to answer the question."
    assistant_content = f"```sql\n{item['sql']}\n```"
    
    return {
        "messages": [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content}
        ]
    }

def format_alfworld_data(item):
    """ALFWorldの軌跡データをQwen Chat Template形式に変換"""
    user_content = f"Interact with the environment to solve the task.\n\n{item['task']}"
    # TrajectoryにはThought, Action, Observationが含まれている想定
    assistant_content = item['trajectory']
    
    return {
        "messages": [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content}
        ]
    }

def main():
    print("データフォーマット変換と混合を開始します...")
    
    sql_file = "data/db_bench_synthetic.jsonl"
    alfworld_file = "data/alfworld_synthetic.jsonl"
    output_file = "data/training_mixed.jsonl"
    
    mixed_data = []
    
    # SQLデータの読み込みと変換
    if os.path.exists(sql_file):
        with open(sql_file, 'r', encoding='utf-8') as f:
            for line in f:
                item = json.loads(line)
                mixed_data.append(format_sql_data(item))
        print(f"SQLデータ読み込み完了: {len(mixed_data)}件")
    else:
        print(f"警告: {sql_file} が見つかりません。")

    # ALFWorldデータの読み込みと変換
    alf_count = 0
    if os.path.exists(alfworld_file):
        with open(alfworld_file, 'r', encoding='utf-8') as f:
            for line in f:
                item = json.loads(line)
                mixed_data.append(format_alfworld_data(item))
                alf_count += 1
        print(f"ALFWorldデータ読み込み完了: {alf_count}件")
    else:
        print(f"警告: {alfworld_file} が見つかりません。")
        
    # データのシャッフル (データミックス戦略)
    random.seed(42)
    random.shuffle(mixed_data)
    
    # 保存
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        for item in mixed_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
            
    print(f"合計 {len(mixed_data)} 件の混合データを保存しました: {output_file}")

if __name__ == "__main__":
    main()
