import os
import json
import sqlite3
import random
import time
import re
from llama_cpp import Llama

# V4 English Agentic SQL Data Generator
# Aligned with Advanced Competition Rules (ReAct tags, English, Logic-focused)

PROMPT_TEMPLATE = """User: Create 10 realistic English natural language questions and their corresponding SQL trajectories based on the database schema provided below.

Focus: Complex AGGREGATION (COUNT, SUM, AVG, GROUP BY) and INSERT/UPDATE operations.

For each sample, follow this EXACT agentic format:
1. Thought: Brief explanation of the logic in English.
2. Action: Operation
3. SQL block: markdown-formatted SQL query.
4. Action: Answer (If it's a SELECT query)
5. Final Answer: ["The Answer"] (Strict list format)

Schema:
{schema}

Output everything as a JSON list of objects with the following keys:
"question", "thought", "sql", "final_answer"
"""

def validate_sql(schema, sql):
    try:
        conn = sqlite3.connect(':memory:')
        cursor = conn.cursor()
        cursor.executescript(schema)
        cursor.execute(sql)
        conn.commit()
        conn.close()
        return True, "OK"
    except sqlite3.Error as e:
        return False, str(e)
    except Exception as e:
        return False, str(e)

def parse_json_response(response_text):
    try:
        # 最初の '[' を探す
        start_idx = response_text.find('[')
        if start_idx == -1:
            return None
        
        # '[' 以降の部分を抽出
        potential_json = response_text[start_idx:]
        
        # raw_decode でパースを試みる
        decoder = json.JSONDecoder()
        obj, idx = decoder.raw_decode(potential_json)
        return obj
    except Exception as e:
        print(f"JSONパースエラー: {e}")
        return None

def main():
    print("V4 Aligned SQL Data Generation (English/Agentic) starting...")
    model_path = "models/teacher/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf"
    
    if not os.path.exists(model_path):
        print(f"Error: Teacher model not found at {model_path}")
        return
        
    llm = Llama(model_path=model_path, n_gpu_layers=-1, n_ctx=4096, verbose=False)

    schema_file = "data/raw/seed_schemas.json"
    with open(schema_file, 'r', encoding='utf-8') as f:
        schemas = json.load(f)
        
    output_file = "data/db_bench_v4_special.jsonl"
    # 前回の日本語データを混ざらないように、必要に応じて新規作成またはリネームを検討
    # ここでは追記モードのままですが、ファイル名を分けるのが安全かもしれません。
    output_file = "data/db_bench_v4_english.jsonl" 
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    with open(output_file, 'a', encoding='utf-8') as f_out:
        # 後半のドメイン（抜けている分）にフォーカス
        for schema_info in schemas[10:]: 
            domain = schema_info["domain"]
            schema = schema_info["schema"]
            print(f"\n--- Domain: {domain} (English Agentic Generation) ---")
            
            prompt = PROMPT_TEMPLATE.replace("{schema}", schema)
            
            try:
                output = llm(prompt, max_tokens=3500, stop=["User:"], echo=False)
                res_text = output["choices"][0]["text"]
                generated_pairs = parse_json_response(res_text)
                
                if not generated_pairs:
                    print(f"[FAIL] JSON Parse Error for {domain}")
                    continue

                for pair in generated_pairs:
                    q = pair.get("question")
                    sql = pair.get("sql")
                    thought = pair.get("thought", "Analyzing the request and generating SQL.")
                    ans = pair.get("final_answer", "Operation completed successfully.")
                    
                    if q and sql:
                        is_valid, msg = validate_sql(schema, sql)
                        if is_valid:
                            print(f"[OK] {q[:50]}...")
                            # 独自に構築した英語の指示文
                            instruction = "I will provide a database schema and a question. Your goal is to help me operate the database using SQL. First, write your thought process. Then, use 'Action: Operation' followed by a markdown SQL block to execute the query. Finally, provide the final result using 'Action: Answer' and 'Final Answer: [\"...\"]'."
                            
                            item = {
                                "messages": [
                                    {"role": "user", "content": f"{instruction}\n\n[Schema]\n{schema}\n\n[Question]\n{q}"},
                                    {"role": "assistant", "content": f"Thought: {thought}\nAction: Operation\n```sql\n{sql}\n```\nAction: Answer\nFinal Answer: {json.dumps([str(ans)], ensure_ascii=False)}"}
                                ],
                                "domain": domain,
                                "type": "v4_english_aligned"
                            }
                            f_out.write(json.dumps(item, ensure_ascii=False) + '\n')
                            # f_out.flush()  # removed per-item flush
                        else:
                            print(f"[NG] {q[:30]} | Error: {msg}")
                
                f_out.flush() # flush once per domain
            except Exception as e:
                print(f"Error during generation: {e}")
                
    print(f"\nGeneration complete. Result saved to: {output_file}")

if __name__ == "__main__":
    main()
