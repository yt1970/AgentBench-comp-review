import json
import os
import random

# ========================================
# 設定
# ========================================
SOURCE_FILE = "/Users/yutako/AgentBench-comp/experiments/exp20260228_v4/data/train.jsonl"
OUTPUT_FILE = "/Users/yutako/AgentBench-comp/experiments/exp20260301_v5/data/dpo_train.jsonl"

def generate_rejected_content(chosen_content):
    """
    正解データ(chosen)を元に、わざと「悪い挙動(Rejected)」を生成する。
    1. 冗長な挨拶の追加
    2. Thoughtプロセスの無駄な引き伸ばし
    3. Actionに辿り着く前のお喋り
    4. 最終回答後の余計な一言
    """
    
    # パターン1: 丁寧すぎる挨拶と冗長な導入
    preambles = [
        "Certainly! I would be happy to help you with your database request. Let me analyze the schema first and then I will provide the SQL query you need. Here is my thought process regarding your question.\n\n",
        "Hello! To answer your question correctly, I need to look at the tables you provided. This is a very interesting query that requires joining multiple tables. I will step through the logic carefully.\n\n",
        "Based on the database structure you've provided, I can definitely assist with that. It involves complex logic, so let me explain my reasoning before giving you the final command.\n\n"
    ]
    
    # パターン2: 無駄な説明の追加
    middle_filler = [
        "\nNote that I am using standard SQL syntax compatible with SQLite. Efficiency is important for these kinds of queries, so I ensure the JOIN operations are done correctly.\n",
        "\nI have verified the table names and column names against the schema you provided to prevent any syntax errors during execution.\n",
        "\nPlease make sure you have the appropriate permissions to run this SELECT statement on the production server.\n"
    ]
    
    # パターン3: 最後に余計なアドバイス
    postambles = [
        "\n\nI hope this SQL helps you with your project! Please let me know if you have any other questions or if you'd like me to modify the query further.",
        "\n\nThis query should return exactly what you're looking for. Have a great day and happy coding!",
        "\n\nDone! The results above are based on the latest data available in the schema provided."
    ]

    rejected = random.choice(preambles) + chosen_content + random.choice(middle_filler) + random.choice(postambles)
    
    # さらに、DPOの効果を強めるため、Thoughtをわざと引き伸ばす(簡易版)
    rejected = rejected.replace("Thought:", "Thought: First, let me think step by step. I will consider all the columns. Wait, maybe I should check the foreign keys too. Yes, it seems plausible. So, ")
    
    return rejected

def main():
    print(f"🛠 Generating DPO data from {SOURCE_FILE}...")
    
    dpo_data = []
    
    if not os.path.exists(SOURCE_FILE):
        print(f"❌ Error: {SOURCE_FILE} not found.")
        return

    with open(SOURCE_FILE, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            messages = item.get("messages", [])
            
            if len(messages) < 2:
                continue
            
            prompt = messages[0]["content"]
            chosen = messages[1]["content"]
            
            # Rejected の生成
            rejected = generate_rejected_content(chosen)
            
            # DPO フォーマット (Hugging Face / TRL 用)
            # { "prompt": "...", "chosen": "...", "rejected": "..." }
            dpo_item = {
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected
            }
            dpo_data.append(dpo_item)

    # 保存
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for item in dpo_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"✅ Created {len(dpo_data)} DPO pairs at {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
