import os
import json
import time
import re
from llama_cpp import Llama
from custom_alfworld_sim import CustomActionPlanningSimulator

# V4 English ALFWorld Trajectory Generator (ALIGNED WITH ADVANCED COMPETITION)
# Goal: 1:1 format match with competition ReAct logic

SYSTEM_PROMPT = """Interact with a household to solve a task. Imagine you are an intelligent agent in a household environment and your target is to perform actions to complete the task goal.
Your output must strictly follow this format:
"THOUGHT: your thoughts.\nACTION: your next action"
Or directly:
"ACTION: your next action"

Reminder:
1. The action must be chosen from the given available actions. Any actions except provided available actions will be regarded as illegal.
2. Think when necessary, try to act directly more in the process.
"""

def generate_step(llm, prompt_history):
    try:
        # Prompt model to generate THOUGHT and ACTION
        output = llm(prompt_history, max_tokens=400, stop=["Observation:", "\n\nUser:"], echo=False)
        return output["choices"][0]["text"].strip()
    except Exception as e:
        print(f"Generation Error: {e}")
        return ""

def extract_action(text):
    # Extract the line starting with ACTION:
    # Need to handle potential THOUGHT: block before it
    lines = text.split('\n')
    for line in lines:
        if line.strip().upper().startswith("ACTION:"):
            action = line.split(":", 1)[1].strip()
            # Clean common artifacts (like extra spaces or trailing punctuation)
            return action.strip()
    return ""

def main():
    print("V4 Advanced Aligned ALFWorld Trajectory Generation starting...")
    model_path = "models/teacher/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf"
    
    if not os.path.exists(model_path):
        print(f"Error: Teacher model not found at {model_path}")
        return
        
    llm = Llama(model_path=model_path, n_gpu_layers=-1, n_ctx=4000, verbose=False)
    sim = CustomActionPlanningSimulator()
    
    output_file = "data/alfworld_v4_english_aligned.jsonl"
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    num_target_success = 100 # High quality aligned trajectories
    success_count = 0
    
    with open(output_file, 'a', encoding='utf-8') as f_out:
        for i in range(500): # Attempts
            if success_count >= num_target_success:
                break
                
            obs_full = sim.reset() # This includes AVAILABLE ACTIONS
            print(f"Attempt {i+1} (Success: {success_count}/{num_target_success})...")
            
            # Start trajectory with instructions
            prompt_history = f"{SYSTEM_PROMPT}\n\n{obs_full}\n"
            steps_log = []
            is_success = False
            
            for step in range(20): # Max steps
                res_text = generate_step(llm, prompt_history)
                if not res_text: break
                
                action = extract_action(res_text)
                if not action:
                    print(f"  [FAIL] No ACTION Tag found in: {res_text[:100]}...")
                    break
                
                res_obs, done = sim.step(action)
                print(f"  Step {step+1}: {action} -> {res_obs[:50].replace('\n', ' ')}...")
                
                steps_log.append({
                    "model_output": res_text,
                    "action": action,
                    "observation": res_obs
                })
                
                prompt_history += f"{res_text}\nObservation: {res_obs}\n"
                
                if done:
                    is_success = True
                    break
            
            if is_success:
                print("  [SUCCESS] Saving aligned trajectory.")
                # We save in ChatML format, but keeping the exact THOUGHT/ACTION/Observation structure
                messages = [{"role": "user", "content": f"{SYSTEM_PROMPT}\n\n{obs_full}"}]
                for s in steps_log:
                    messages.append({"role": "assistant", "content": s["model_output"]})
                    # Observation usually comes from the 'system' or 'user' in these benchmarks
                    messages.append({"role": "user", "content": f"Observation: {s['observation']}"})
                
                f_out.write(json.dumps({"messages": messages, "type": "v4_alfworld_aligned"}, ensure_ascii=False) + '\n')
                f_out.flush()
                success_count += 1
            else:
                print("  [FAIL] Failed or took too many steps.")
                
    print(f"\nALFWorld Generation Complete. Total Successful: {success_count}")

if __name__ == "__main__":
    main()
