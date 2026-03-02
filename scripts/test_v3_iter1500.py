"""
V3 Iter 1500 抜き打ちテスト
学習中のアダプタ (Iter 1500) をロードし、SQLとALFWorldの2問で実力を確認する。
"""
import json
from mlx_lm import load, generate

MODEL_PATH = "experiments/exp_20260224_035423/merged_model_iter1500/"
ADAPTER_PATH = None

# アダプタのディレクトリを指定（MLXはディレクトリ単位でロードする）
import os
print("\n⏳ モデルをロード中...")
if ADAPTER_PATH:
    ADAPTER_DIR = os.path.dirname(ADAPTER_PATH)
    model, tokenizer = load(MODEL_PATH, adapter_path=ADAPTER_DIR)
else:
    model, tokenizer = load(MODEL_PATH)
print("✅ ロード完了！\n")

# --- Test 1: SQL (集計JOIN問題) ---
sql_prompt = """<|im_start|>user
以下のスキーマに基づいてSQLを作成してください。

[Schema]
CREATE TABLE Employee (
    Employee_ID INTEGER PRIMARY KEY,
    Name TEXT NOT NULL,
    Department TEXT NOT NULL
);
CREATE TABLE Attendance (
    Attendance_ID INTEGER PRIMARY KEY,
    Employee_ID INTEGER,
    Date TEXT,
    Clock_In_Time TEXT,
    Clock_Out_Time TEXT,
    Overtime_Hours REAL,
    Status TEXT,
    FOREIGN KEY (Employee_ID) REFERENCES Employee(Employee_ID)
);

[Question]
部署ごとの合計残業時間を多い順に表示するSQLを作成してください。
<|im_end|>
<|im_start|>assistant
"""

print("=" * 60)
print("📝 Test 1: SQL（集計JOIN + ORDER BY）")
print("=" * 60)
response1 = generate(model, tokenizer, prompt=sql_prompt, max_tokens=512)
print(response1)

# --- Test 2: ALFWorld (探索タスク) ---
alf_prompt = """<|im_start|>system
You are an intelligent agent interacting with an environment.
At each step, output a 'Thought:' followed by an 'Action:'.
Available Actions: look, go to [receptacle], take [item] from [receptacle], put [item] in/on [receptacle], inventory.
<|im_end|>
<|im_start|>user
You are in the kitchen. Your task is to find a clean knife and put it in the drawer.
Observation: You see a counter, a sink, a cabinet, and a drawer. On the counter, you see: apple, dirty knife, sponge. On the sink, you see: nothing.
<|im_end|>
<|im_start|>assistant
"""

print("\n" + "=" * 60)
print("🏠 Test 2: ALFWorld（探索 + 論理的行動）")
print("=" * 60)
response2 = generate(model, tokenizer, prompt=alf_prompt, max_tokens=300)
print(response2)

# --- Test 3: フィクション生成 (ゆたこさんリクエスト) ---
fiction_prompt = """<|im_start|>user
Please output JSON code:

Task:
Summarize a fictional deep-sea creature with its habitat, diet, and unique abilities.

Feature Requirements:
1. 'name' is a string for the creature's name, inside 'creature'.
2. 'depth_meters' is a number for its habitat depth, inside 'habitat' within 'creature'.
3. 'temperature_celsius' is a number for habitat temperature, inside 'habitat'.
4. 'diet' is a string describing what it eats, directly in 'creature'.
5. 'abilities' is a list of strings describing unique abilities, in 'creature'.
<|im_end|>
<|im_start|>assistant
"""

print("\n" + "=" * 60)
print("🎭 Test 3: フィクション生成（ソーステキストなし・創作JSON）")
print("=" * 60)
response3 = generate(model, tokenizer, prompt=fiction_prompt, max_tokens=512)
print(response3)

print("\n" + "=" * 60)
print("🏁 テスト完了！")
print("=" * 60)
