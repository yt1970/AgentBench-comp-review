import os
import json
import time
from llama_cpp import Llama
from custom_alfworld_sim import CustomActionPlanningSimulator

# プロンプトのテンプレート: ReAct形式 (Thought, Action, Observation) を指示する
SYSTEM_PROMPT = """You are an intelligent agent interacting with an environment.
You must explore the environment to achieve your given task.
At each step, you must output a 'Thought:' explaining your reasoning, followed by an 'Action:' to take.
The environment will respond with an 'Observation:'.
If you cannot find an item, try to 'look' around the room, or 'go to' different receptacles.

Available Actions:
- `look` (examine the whole room and all visible items)
- `go to [receptacle]` (e.g. go to counter)
- `take [item] from [receptacle]` (e.g. take apple from fridge)
- `put [item] in/on [receptacle]` (e.g. put apple in sink)
- `inventory` (check what you are carrying)

Example Interaction:
Observation: You are in the kitchen. Your task is to find an apple and put it in the sink.
Thought: I need to find an apple. The fridge is a good place to look for food.
Action: go to fridge
Observation: You arrive at the fridge. On the fridge, you see: apple, bread.
Thought: I found the apple. I should take it.
Action: take apple from fridge
Observation: You pick up the apple from the fridge.
Thought: I have the apple. Now I need to put it in the sink.
Action: go to sink
Observation: You arrive at the sink. It is empty.
Thought: I am at the sink. I will put the apple in it.
Action: put apple in sink
Observation: You put the apple in/on the sink. Goal Completed!
"""

def generate_action(llm, prompt_history):
    # Llama-cpp を使って次の行動を生成
    try:
        output = llm(prompt_history, max_tokens=150, stop=["Observation:", "\n\n", "User:"], echo=False)
        response_text = output["choices"][0]["text"].strip()
        return response_text
    except Exception as e:
        print(f"LLMエラー: {e}")
        return ""

def extract_action(text):
    # LLMの出力から "Action: xxx" の部分を抽出
    for line in text.split('\n'):
        if line.startswith("Action:"):
            return line.replace("Action:", "").strip()
    return ""

def main():
    print("Action Planningデータ生成を開始します...")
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

    sim = CustomActionPlanningSimulator()
    output_data = []
    output_file = "data/alfworld_synthetic_v2.jsonl"
    target_successful_trajectories = 300
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    num_trajectories = 300 # 本格的な大規模生成
    
    for i in range(num_trajectories):
        print(f"\n--- トラジェクトリ {i+1}/{num_trajectories} 生成開始 ---")
        
        initial_obs = sim.reset()
        print(f"Task: {initial_obs}")
        
        prompt_history = f"{SYSTEM_PROMPT}\n\nObservation: {initial_obs}\n"
        trajectory_str = f"Observation: {initial_obs}\n"
        
        is_success = False
        max_steps = 15
        
        for step in range(max_steps):
            # プロンプトを作成して生成
            # QwenにThoughtとActionを出力させるため、意図的に Thought: で終わらせる
            current_prompt = prompt_history + "Thought:"
            llm_output = generate_action(llm, current_prompt)
            
            if not llm_output:
                print(" -> LLMが応答しませんでした。中止します。")
                break
                
            full_llm_response = f"Thought: {llm_output}"
            print(full_llm_response)
            
            action = extract_action(llm_output)
            if not action:
                # Action単体で出力された場合等のフォールバック
                action = llm_output.split('\n')[-1].strip()
            
            # シミュレータでアクションを実行
            obs, done = sim.step(action)
            print(f"Observation: {obs}")
            
            # 履歴に追加
            prompt_history += f"{full_llm_response}\nObservation: {obs}\n"
            trajectory_str += f"{full_llm_response}\nObservation: {obs}\n"
            
            if done:
                print(f"-> 成功！ (ステップ数: {step + 1})")
                is_success = True
                break
                
        if is_success:
            output_data.append({
                "task": initial_obs,
                "trajectory": trajectory_str,
                "domain": "custom_alfworld"
            })
        else:
            print("-> 失敗（制限ステップ超過またはエラー）。データから除外します。")
            
    # 結果の保存
    print(f"\n合計 {len(output_data)} 件の有効な完了軌跡データを生成しました。保存します...")
    with open(output_file, 'w', encoding='utf-8') as f:
        for item in output_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    print("保存完了。")

if __name__ == "__main__":
    main()
