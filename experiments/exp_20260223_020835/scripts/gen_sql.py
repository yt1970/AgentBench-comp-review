import os
import json
import sqlite3
import random
import time
from llama_cpp import Llama

# プロンプトのテンプレート
PROMPT_TEMPLATE = """User: 以下のデータベーススキーマに基づいて、現実的で意味のある「自然言語の質問」と、それに対応する「正しいSQLクエリ」のペアを15個生成してください。
SQLクエリは、SQLiteで実行可能な形式にしてください。回答は必ず以下のJSON形式で出力してください。

[出力形式]
[
  {
    "question": "「質問1」",
    "sql": "「SQLクエリ1」"
  },
  ...
]

[データベーススキーマ]
{schema}

Assistant:"""

def validate_sql(schema, sql):
    # メモリ上のSQLiteデータベースでスキーマとSQLを実行し、構文とロジックを検証する
    try:
        conn = sqlite3.connect(':memory:')
        cursor = conn.cursor()
        # スキーマを構築
        cursor.executescript(schema)
        # クエリを実行（結果がなくてもエラーが出なければOK）
        cursor.execute(sql)
        conn.close()
        return True, "OK"
    except sqlite3.Error as e:
        return False, str(e)
    except Exception as e:
        return False, str(e)

def parse_json_response(response_text):
    # LLMの出力からJSON部分を抽出する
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
    print("SQLデータ生成を開始します...")
    model_path = "models/teacher/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf"
    
    if not os.path.exists(model_path):
        print(f"エラー: 教師モデルが見つかりません: {model_path}")
        return
        
    print("モデルを読み込んでいます...")
    try:
        llm = Llama(
            model_path=model_path,
            n_gpu_layers=-1, 
            n_ctx=4096,
            verbose=False
        )
    except Exception as e:
        print(f"モデルのロードに失敗しました: {e}")
        return

    # シードスキーマの読み込み
    schema_file = "data/raw/seed_schemas.json"
    if not os.path.exists(schema_file):
        os.makedirs(os.path.dirname(schema_file), exist_ok=True)
        print(f"エラー: シードスキーマファイルが見つかりません: {schema_file}")
        return
        
    with open(schema_file, 'r', encoding='utf-8') as f:
        schemas = json.load(f)
        
    output_data = []
    output_file = "data/db_bench_synthetic_v2.jsonl"
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    # 各スキーマに対して生成を行う
    questions_per_domain = 50
    batch_size = 10
    
    for schema_info in schemas:
        domain = schema_info["domain"]
        schema = schema_info["schema"]
        
        print(f"\n--- ドメイン: {domain} のデータ生成 ---")
        
        for batch_start in range(0, questions_per_domain, batch_size):
            print(f" バッチ {batch_start // batch_size + 1} / {questions_per_domain // batch_size} ...")
            prompt = PROMPT_TEMPLATE.replace("{schema}", schema).replace("{batch_size}", str(batch_size))
            
            try:
                start_time = time.time()
                output = llm(prompt, max_tokens=2048, stop=["User:"], echo=False)
                response_text = output["choices"][0]["text"]
                end_time = time.time()
                print(f" 生成にかかった時間: {end_time - start_time:.2f}秒")
                
                # JSON抽出
                generated_pairs = parse_json_response(response_text)
                if not generated_pairs:
                    print("JSONの抽出に失敗しました。生成スキップ。")
                    continue
                    
                for pair in generated_pairs:
                    question = pair.get("question")
                    sql = pair.get("sql")
                    
                    if not question or not sql:
                        continue
                        
                    # バリデーション
                    is_valid, msg = validate_sql(schema, sql)
                    if is_valid:
                        print(f"[OK] {question}")
                        output_data.append({
                            "domain": domain,
                            "question": question,
                            "sql": sql,
                            "schema": schema
                        })
                    else:
                        print(f"[NG] {question} | エラー: {msg}")
            except Exception as e:
                print(f"バッチ生成中にエラーが発生しました: {e}")
            
    # 結果の保存
    print(f"\n合計 {len(output_data)} 件の有効なデータを生成しました。保存します...")
    with open(output_file, 'w', encoding='utf-8') as f:
        for item in output_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    print("保存完了。")

if __name__ == "__main__":
    main()
