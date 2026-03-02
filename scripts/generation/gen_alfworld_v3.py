import os
import json
import time
from llama_cpp import Llama
from custom_alfworld_sim import CustomActionPlanningSimulator

# V3 強化用プロンプト: 記憶とエラー回復の明示
SYSTEM_PROMPT = """You are an intelligent agent. To solve the task effectively, follow these rules:
1. Memory: Always mention in your 'Thought:' what you have already searched if it was empty.
2. Logic: If an item is not in the most likely place, think where else it could be based on your 'look' observation.
3. Formatting: Every response MUST start with 'Thought:' followed by 'Action:'.

Example:
Observation: You are in a living room. Task: find a remote control and put it on the sofa.
Thought: I need to find a remote control. I'll look around first.
Action: look
Observation: You see a coffee table, a television, and a sofa.
Thought: Remote controls are usually near the TV or on the coffee table. I'll check the coffee table.
Action: go to coffee table
Observation: You arrive at the coffee table. On it, you see: newspaper, coaster.
Thought: The remote is not on the coffee table. I remember I haven't checked the sofa yet, it might be tucked between cushions.
Action: go to sofa
...
"""

def generate_action(llm, prompt_history):
    try:
        output = llm(prompt_history, max_tokens=250, stop=["Observation:", "User:"], echo=False)
        return output["choices"][0]["text"].strip()
    except Exception as e:
        print(f"LLM Error: {e}")
        return ""

def main():
    print("V3 強化Action Planningデータ生成を開始します...")
    model_path = "models/teacher/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf"
    
    if not os.path.exists(model_path): return
        
    llm = Llama(model_path=model_path, n_gpu_layers=-1, n_ctx=4096, verbose=False)
    sim = CustomActionPlanningSimulator()
    output_data = []
    output_file = "data/alfworld_v3_enhanced.jsonl"
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    num_trajectories = 50 # 質の高い軌跡を50件生成
    
    # 逐次保存用にファイルをオープン
    with open(output_file, 'a', encoding='utf-8') as f:
        for i in range(num_trajectories):
            print(f"\n--- Trajectory {i+1} ---")
            obs = sim.reset()
            prompt_history = f"{SYSTEM_PROMPT}\n\nObservation: {obs}\n"
            messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": obs}]
            
            is_success = False
            
            for step in range(15):
                # Qwen Chat Format に合わせるため role 交代で記録
                res = generate_action(llm, prompt_history + "Thought:")
                full_res = f"Thought: {res}"
                
                # Action 抽出
                action = ""
                for line in full_res.split('\n'):
                    if "Action:" in line:
                        action = line.split("Action:")[1].strip()
                if not action: break

                new_obs, done = sim.step(action)
                
                # 会話フォーマットに保存
                messages.append({"role": "assistant", "content": full_res})
                messages.append({"role": "user", "content": new_obs})
                
                prompt_history += f"{full_res}\nObservation: {new_obs}\n"
                print(f"Step {step}: {action} -> {new_obs[:30]}...")
                
                if done:
                    is_success = True
                    break
                    
            if is_success:
                f.write(json.dumps({"messages": messages}, ensure_ascii=False) + '\n')
                f.flush()
                print("-> Success!")
    
    print(f"V3 強化Trajectoryの生成が完了（または一時保存）しました。")

if __name__ == "__main__":
    main()
