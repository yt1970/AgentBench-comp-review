import json
import os
from llama_cpp import Llama

# ========================================
# 設定
# ========================================
TEACHER_MODEL_PATH = "models/teacher/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf"
SOURCE_FILE = "experiments/exp20260228_v4/data/train.jsonl"
OUTPUT_FILE = "experiments/exp20260301_v5/data/dpo_train_teacher.jsonl"

def main():
    print(f"🕵️‍♂️ Initializing Teacher Model: {TEACHER_MODEL_PATH}")
    # Mac M4 の GPU 演算を有効にするため n_gpu_layers=-1
    llm = Llama(model_path=TEACHER_MODEL_PATH, n_gpu_layers=-1, n_ctx=2048, verbose=False)

    print(f"📖 Processing {SOURCE_FILE}...")
    
    if not os.path.exists(SOURCE_FILE):
        print(f"❌ Error: {SOURCE_FILE} not found.")
        return

    # DPO 指示プロンプト
    # 「正解のロジックは維持したまま、極めて冗長でお喋りで、迷走しているエージェント」を演じさせる
    bad_agent_instruction = """User: Rewrite the following AI Assistant response into a 'Bad Agent' version.
RULES for the 'Bad Agent':
1. Start with a very long, polite, and unnecessary greeting.
2. Explain your thought process in extreme, redundant detail.
3. Add a few sentences of useless advice or filler notes.
4. Keep the actual 'Action: Operation' or 'Action: Answer' part logically correct so the training focuses on behavior, not intelligence.
5. End with a very chatty and redundant closing.

Original Good Response:
{original_content}

Bad Agent Version:
"""

    processed_ids = set()
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    processed_ids.add(json.loads(line)["prompt"])
                except:
                    continue
    with open(SOURCE_FILE, "r", encoding="utf-8") as f:
        lines = f.readlines()

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

    with open(OUTPUT_FILE, "a", encoding="utf-8") as f_out: # Append mode
        for i, line in enumerate(lines):
            item = json.loads(line)
            prompt = item["messages"][0]["content"]
            chosen = item["messages"][1]["content"]

            if prompt in processed_ids:
                continue

            print(f"[{i+1}/{len(lines)}] Generating Rejected sample with Teacher Model...")
            
            # 推論 (stop sequence を追加してメタ発言をカット)
            prompt_for_teacher = bad_agent_instruction.format(original_content=chosen)
            res = llm(
                prompt_for_teacher, 
                max_tokens=1000, 
                echo=False, 
                stop=["[End of Bad Agent Version]", "User:", "Original Good Response:", "Okay, let me"]
            )
            rejected = res["choices"][0]["text"].strip()

            dpo_item = {
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected
            }
            
            f_out.write(json.dumps(dpo_item, ensure_ascii=False) + "\n")
            f_out.flush()

    print(f"✅ V5 DPO Teacher Data Ready: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
