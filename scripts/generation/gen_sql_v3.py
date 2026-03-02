import os
import json
import sqlite3
import random
import time
from llama_cpp import Llama

# V3 強化用プロンプト: 集計、比較、例外処理に特化
PROMPT_TEMPLATE = """User: 以下のデータベーススキーマに基づいて、高度な推論が必要な「自然言語の質問」と、それに対応する「正しいSQLクエリ」のペアを10個生成してください。

[重点項目]
1. 集計・比較: SUM, AVG, MAX, MIN, COUNT, HAVING を単独または組み合わせて使用する問題。
2. 複雑な条件: サブクエリ、または3つ以上のテーブルをJOINする問題。
3. 例外処理: 条件に合致するデータが1件も存在しない可能性が高い質問を1～2個含めてください。
4. 沈黙回避: 各回答には、必ず思考プロセス（Thought）を含め、回答形式を統一してください。

[出力形式 (JSON)]
[
  {
    "thought": "「なぜこのSQLになるのか、またデータがない場合の挙動についての思考プロセス」",
    "question": "「質問」",
    "sql": "「SQLite互換SQLクエリ」"
  },
  ...
]

[データベーススキーマ]
{schema}

Assistant:"""

def validate_sql(schema, sql):
    try:
        conn = sqlite3.connect(':memory:')
        cursor = conn.cursor()
        cursor.executescript(schema)
        cursor.execute(sql)
        conn.close()
        return True, "OK"
    except sqlite3.Error as e:
        return False, str(e)
    except Exception as e:
        return False, str(e)

def parse_json_response(response_text):
    try:
        start_idx = response_text.find('[')
        end_idx = response_text.rfind(']') + 1
        if start_idx != -1 and end_idx != -1:
            json_str = response_text[start_idx:end_idx]
            return json.loads(json_str)
        return None
    except Exception as e:
        print(f"JSONパースエラー: {e}")
        return None

def main():
    print("V3 強化SQLデータ生成を開始します...")
    model_path = "models/teacher/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf"
    
    if not os.path.exists(model_path):
        print(f"エラー: 教師モデルが見つかりません: {model_path}")
        return
        
    llm = Llama(model_path=model_path, n_gpu_layers=-1, n_ctx=4096, verbose=False)

    schema_file = "data/raw/seed_schemas.json"
    with open(schema_file, 'r', encoding='utf-8') as f:
        schemas = json.load(f)
        
    output_file = "data/db_bench_v3_enhanced.jsonl"
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    # 1ドメインにつき100件、合計での強化    # 各スキーマに対して生成を行う
    questions_per_domain = 30
    batch_size = 10
    
    # 逐次保存用にファイルをオープン
    with open(output_file, 'a', encoding='utf-8') as f:
        for schema_info in schemas:
            domain = schema_info["domain"]
            schema = schema_info["schema"]
            
            print(f"\n--- Domain: {domain} ---")
            for batch_start in range(0, questions_per_domain, batch_size):
                prompt = PROMPT_TEMPLATE.replace("{schema}", schema)
                
                try:
                    output = llm(prompt, max_tokens=3000, stop=["User:"], echo=False)
                    response_text = output["choices"][0]["text"]
                    generated_pairs = parse_json_response(response_text)
                    
                    if not generated_pairs: continue
                        
                    for pair in generated_pairs:
                        is_valid, msg = validate_sql(schema, pair.get("sql", ""))
                        if is_valid:
                            # 学習用フォーマット (Qwen Chat) に整形
                            item = {
                                "messages": [
                                    {"role": "user", "content": f"以下のスキーマに基づいてSQLを作成してください。\n\n[Schema]\n{schema}\n\n[Question]\n{pair['question']}"},
                                    {"role": "assistant", "content": f"Thought: {pair.get('thought', 'SQLを作成します。')}\n\n```sql\n{pair['sql']}\n```"}
                                ]
                            }
                            f.write(json.dumps(item, ensure_ascii=False) + '\n')
                            f.flush() # 即座にディスクへ書き出し
                            print(f"[OK] {pair['question'][:30]}...")
                except Exception as e:
                    print(f"Error in batch: {e}")
    
    print(f"V3 強化SQLデータの生成が完了（または一時保存）しました。")

if __name__ == "__main__":
    main()
