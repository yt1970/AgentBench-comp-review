import json
import random
import os
from llama_cpp import Llama

def main():
    print("V4 SQL Japanese Spice Generation (Forgetfulness Prevention)...")
    model_path = "models/teacher/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf"
    llm = Llama(model_path=model_path, n_gpu_layers=-1, n_ctx=4000, verbose=False)
    
    input_file = "data/db_bench_v4_english.jsonl"
    output_file = "data/db_bench_v4_english.jsonl" # Append mode
    
    with open(input_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # Pick 20 samples to translate
    samples = random.sample(lines, min(20, len(lines)))
    
    translate_prompt = """User: Translate the following SQL trajectory into Japanese.
STRICT RULES:
1. Keep 'Action: Operation' and 'Action: Answer' in English.
2. Keep the SQL code block EXACTLY the same.
3. Translate 'Thought:' and the 'Final Answer: ["..."]' content into Japanese.

Trajectory:
{trajectory}

Japanese Version:
"""

    with open(output_file, 'a', encoding='utf-8') as f_out:
        for i, line in enumerate(samples):
            data = json.loads(line)
            content = data["messages"][1]["content"]
            domain = data.get("domain", "Unknown")
            
            print(f"[{i+1}/20] Translating domain: {domain}")
            
            res = llm(translate_prompt.replace("{trajectory}", content), max_tokens=1000, echo=False)
            jp_content = res["choices"][0]["text"].strip()
            
            # Create new message with JP content
            new_data = {
                "messages": [
                    data["messages"][0], # User prompt (might be English, but that's okay for diversity)
                    {"role": "assistant", "content": jp_content}
                ],
                "domain": f"{domain} (JP Spice)",
                "type": "v4_sql_jp_spice"
            }
            
            f_out.write(json.dumps(new_data, ensure_ascii=False) + '\n')
            f_out.flush()

    print("Done. 20 Japanese SQL samples appended.")

if __name__ == "__main__":
    main()
