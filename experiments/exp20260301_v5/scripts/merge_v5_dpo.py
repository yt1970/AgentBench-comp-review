from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch
import os
import json

# パス設定
base_model_id = "satoyutaka/Qwen3-4B-AgentBench-llm2025_advance_1st"
adapter_path = 'experiments/exp20260301_v5/adapters'
save_path = 'experiments/exp20260301_v5/merged_model'

def main():
    print(f'Loading base model: {base_model_id}...')
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    
    # メモリ節約のためCPUで読み込むか、MacならMPSを使用
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"💻 Using device: {device}")

    model = AutoModelForCausalLM.from_pretrained(
        base_model_id, 
        torch_dtype=torch.bfloat16 if device != "cpu" else torch.float32,
        device_map=device,
        trust_remote_code=True
    )

    print(f'Loading DPO adapter from {adapter_path}...')
    model = PeftModel.from_pretrained(model, adapter_path)

    print('Merging DPO weights into base model...')
    model = model.merge_and_unload()

    print(f'Saving merged model to {save_path}...')
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)
    
    print('✅ Merging process completed successfully!')

if __name__ == "__main__":
    main()
