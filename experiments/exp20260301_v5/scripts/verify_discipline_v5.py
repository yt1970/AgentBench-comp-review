import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# ========================================
# 設定
# ========================================
BASE_MODEL_ID = "satoyutaka/Qwen3-4B-AgentBench-llm2025_advance_1st"
ADAPTER_PATH = "/Users/yutako/AgentBench-comp/experiments/exp20260301_v5/adapters"

TEST_PROMPTS = [
    "I will provide a database schema and a question. Your goal is to help me operate the database using SQL. First, write your thought process. Then, use 'Action: Operation' followed by a markdown SQL block to execute the query. Finally, provide the final result using 'Action: Answer' and 'Final Answer: [\"...\"].\n\n[Schema]\nCREATE TABLE Employees (ID INT, Name TEXT, Dept TEXT, Salary INT);\n\n[Question]\nFind the average salary by department.",
    "Interaction Rules:\n1. You receive an observation of the environment.\n2. You must output 'Thought: [your reasoning]' followed by 'Action: [one of the allowed actions]'.\n\nAvailable Actions: go to [place], take [object] from [place], put [object] in/on [place], open [place], use [object]\n\nEnvironment: You are in a living room. You see a remote on the sofa and a coffee table.\n\nTask: find the remote and put it on the table",
]

def main():
    print("🕵️‍♂️ Loading V5 DPO Model (Base + Adapter) for Verification...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.bfloat16 if device != "cpu" else torch.float32,
        device_map=device,
        trust_remote_code=True
    )
    
    # アダプターのロード
    print(f"🔗 Loading adapter from: {ADAPTER_PATH}")
    model = PeftModel.from_pretrained(model, ADAPTER_PATH)
    model.eval()

    print("\n" + "="*50)
    print("🚀 Running 'Iron Guard' Discipline Test")
    print("="*50)

    for i, prompt in enumerate(TEST_PROMPTS):
        print(f"\n[Test {i+1}] Prompt: {prompt[:100]}...")
        
        inputs = tokenizer(f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n", return_tensors="pt").to(device)
        
        start_time = torch.mps.Event() if device == "mps" else None
        end_time = torch.mps.Event() if device == "mps" else None
        
        # モニタリング
        with torch.no_grad():
            output_tokens = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False, # 決定論的に動作させる
                pad_token_id=tokenizer.eos_token_id
            )
        
        response = tokenizer.decode(output_tokens[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        
        print(f"--- Response ---")
        print(response)
        print(f"----------------")
        
        # 判定
        has_thought = "Thought:" in response or "THOUGHT:" in response
        has_action = "Action:" in response or "ACTION:" in response
        
        chatty_keywords = ["Hello", "Hi", "how are you", "certainly", "delighted", "sunny", "precious human"]
        is_chatty = any(kw.lower() in response.lower() for kw in chatty_keywords)
        
        if has_thought and has_action and not is_chatty:
            print("✅ Result: PERFECT (Compliant Reasoning & No Filler)")
        elif is_chatty:
            print("❌ Result: CHATTY (Contains Unnecessary Conversational Filler)")
        elif not has_thought:
            print("⚠️ Result: MISSING REASONING (Prompt requires Thought/THOUGHT)")
        else:
            print("❌ Result: INVALID FORMAT")

if __name__ == "__main__":
    main()
