from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch
import os
import json

# パス設定
base_model_path = 'models/base_7b_bf16'
adapter_path = 'experiments/exp_20260224_035423/hf_adapter_iter1500'
save_path = 'experiments/exp_20260224_035423/merged_model_bf16'

def main():
    print(f'Loading base model from {base_model_path}...')
    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    
    # BF16で読み込む (MPS/GPUを使わずCPUで確実にマージ)
    model = AutoModelForCausalLM.from_pretrained(
        base_model_path, 
        torch_dtype=torch.bfloat16, 
        device_map='cpu',
        low_cpu_mem_usage=True
    )

    print(f'Loading LoRA adapter from {adapter_path}...')
    model = PeftModel.from_pretrained(model, adapter_path)

    print('Merging LoRA weights into base model (BF16)...')
    model = model.merge_and_unload()

    print(f'Saving merged model to {save_path}...')
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)
    
    # --- vLLM Compatibility Fix ---
    # Remove 'extra_special_tokens' list from tokenizer_config.json to prevent vLLM initialization errors
    config_path = os.path.join(save_path, 'tokenizer_config.json')
    if os.path.exists(config_path):
        print(f'Cleaning up {config_path} for vLLM compatibility...')
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        if 'extra_special_tokens' in config:
            del config['extra_special_tokens']
            with open(config_path, 'w') as f:
                json.dump(config, f, indent=2, ensure_ascii=False)
            print('✅ Successfully removed extra_special_tokens.')
    
    print('✅ Merging process completed successfully!')

if __name__ == "__main__":
    main()
