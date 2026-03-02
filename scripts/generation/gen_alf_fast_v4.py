import os
import json
import random
import re
from llama_cpp import Llama

def extract_trajectory(text):
    """
    Extracts ReAct steps from raw text using regex.
    Supports both draft and review (with <FIX> tags if present).
    """
    # Prefer content inside <FIX> tags if they exist
    fix_match = re.search(r'<FIX>(.*?)</FIX>', text, re.DOTALL | re.IGNORECASE)
    content = fix_match.group(1) if fix_match else text
    
    # --- IRON GUARD: Basic Validation ---
    # 1. Check for suspicious placeholders
    if "..." in content or "TEMPLATE" in content.upper():
        return None
        
    # 2. Extract Steps
    steps_raw = re.findall(r'(THOUGHT:.*?ACTION:.*?)(?=THOUGHT:|ACTION:|$)', content, re.DOTALL | re.IGNORECASE)
    
    # 3. Step Count Validation (Need 3-8 steps for a good trajectory)
    if not (3 <= len(steps_raw) <= 8):
        return None
        
    # 4. Filter out commentary outside blocks
    valid_steps = []
    for s in steps_raw:
        s = s.strip()
        if "THOUGHT:" in s.upper() and "ACTION:" in s.upper():
            valid_steps.append(s)
            
    return "\n\n".join(valid_steps)

def translate_to_japanese(llm, text):
    """Translates the trajectory content to Japanese while keeping English Tags."""
    prompt = f"User: Translate the logic and descriptions in this trajectory to Japanese, but KEEP the tags 'THOUGHT:', 'ACTION:', and 'Observation:' in English.\n\nTrajectory:\n{text}\n\nJapanese Version:"
    output = llm(prompt, max_tokens=1000, echo=False)
    return output["choices"][0]["text"].strip()

def main():
    print("V4 Advanced ALFWorld Trajectory Generation - PROTOCOL V3 (IRON GUARD + Accurate 10% JPN)")
    model_path = "models/teacher/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf"
    llm = Llama(model_path=model_path, n_gpu_layers=-1, n_ctx=4000, verbose=False)
    
    output_file = "data/alfworld_v4_english_aligned.jsonl"
    
    tasks = [
        "put a clean sponge in the cabinet",
        "put a cold apple in the fridge",
        "pick up the laptop and go to the bed",
        "find the remote and put it on the table",
        "clean the cup and place it in the cupboard",
        "put a knife in the drawer",
        "heat a potato in the microwave and put it on the counter",
        "put a cool bottle of water on the desk",
        "take a bar of soap and put it in the sink",
        "place an alarm clock on the desk"
    ]
    
    gen_prompt = "User: Generate a successful ALFWorld ReAct trajectory (THOUGHT/ACTION/Observation) for the task: '{task}'. Use English. 3-6 steps."
    
    review_prompt = """User: Check if this trajectory is logical and follows the ReAct format. 
If perfect, reply 'PERFECT'.
If not, provide the CORRECTED trajectory inside <FIX> tags. 
DO NOT include explanations outside the tags.
NO PLACEHOLDERS like '...'. Write full content.

Trajectory:
{trajectory}
"""

    with open(output_file, 'a', encoding='utf-8') as f_out:
        for i in range(50):
            task = random.choice(tasks)
            print(f"\n--- [Attempt {i+1}] Task: {task} ---")
            
            # 1. Draft
            print("[1. Drafting...]")
            d_out = llm(gen_prompt.replace("{task}", task), max_tokens=800, echo=False)
            draft = d_out["choices"][0]["text"].strip()
            
            # 2. Review
            print("[2. Reviewing...]")
            r_out = llm(review_prompt.replace("{trajectory}", draft), max_tokens=1000, echo=False)
            review_res = r_out["choices"][0]["text"].strip()
            
            final_text = ""
            if "PERFECT" in review_res[:20].upper():
                print("[Result: PERFECT]")
                final_text = extract_trajectory(draft)
            else:
                print("[Result: FIX NEEDED/REVIEWED]")
                final_text = extract_trajectory(review_res)
            
            if final_text and "ACTION:" in final_text.upper():
                # Normal English version
                msg_en = [{"role": "user", "content": f"Task: {task}"}, {"role": "assistant", "content": final_text}]
                f_out.write(json.dumps({"messages": msg_en, "type": "v4_alf_reviewed_en"}, ensure_ascii=False) + '\n')
                
                # 12.5% Chance (target 10% average) for Japanese variation
                if random.random() < 0.125:
                    print("[Adding Japanese Variation (Forgetfulness Prevention)...]")
                    jp_text = translate_to_japanese(llm, final_text)
                    msg_jp = [{"role": "user", "content": f"Task: {task}"}, {"role": "assistant", "content": jp_text}]
                    f_out.write(json.dumps({"messages": msg_jp, "type": "v4_alf_reviewed_jp"}, ensure_ascii=False) + '\n')
                
                f_out.flush()
                print(f"[SUCCESS] Trajectory {i+1} saved.")
            else:
                print("[FAIL] Iron Guard rejected the output (invalid format, placeholders, or too short).")

if __name__ == "__main__":
    main()
