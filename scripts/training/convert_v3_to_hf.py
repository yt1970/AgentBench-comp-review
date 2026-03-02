import torch
import os
import json
from safetensors.torch import load_file, save_file

def convert_mlx_adapter_to_hf(mlx_adapter_path, output_path):
    """MLXのアダプタ(safetensors)をTransformers/PEFT形式に変換する"""
    print(f"変換中: {mlx_adapter_path}")
    
    # MLXのウェイトをロード
    mlx_weights = load_file(mlx_adapter_path)
    hf_weights = {}

    # キーの変換マッピング
    for key, value in mlx_weights.items():
        # MLX: model.layers.1.attention.wq.lora_a
        # HF:  base_model.model.model.layers.1.self_attn.q_proj.lora_A.weight
        
        new_key = key.replace("model.layers.", "base_model.model.model.layers.")
        new_key = new_key.replace(".attention.wq", ".self_attn.q_proj")
        new_key = new_key.replace(".attention.wk", ".self_attn.k_proj")
        new_key = new_key.replace(".attention.wv", ".self_attn.v_proj")
        new_key = new_key.replace(".attention.wo", ".self_attn.o_proj")
        new_key = new_key.replace(".attention.w_combined", ".self_attn.W_pack") # Qwen2.5の特殊ケース
        new_key = new_key.replace(".feed_forward.w1", ".mlp.gate_proj")
        new_key = new_key.replace(".feed_forward.w2", ".mlp.down_proj")
        new_key = new_key.replace(".feed_forward.w3", ".mlp.up_proj")
        
        # LoRA A/B の変換と転置 (MLX -> HF)
        # MLX A: [hidden, rank] -> HF A: [rank, hidden]
        # MLX B: [rank, out] -> HF B: [out, rank]
        if "lora_a" in new_key:
            new_key = new_key.replace("lora_a", "lora_A.weight")
            hf_weights[new_key] = value.t().contiguous() # 転置
        elif "lora_b" in new_key:
            new_key = new_key.replace("lora_b", "lora_B.weight")
            hf_weights[new_key] = value.t().contiguous() # 転置
            
    os.makedirs(output_path, exist_ok=True)
    save_file(hf_weights, os.path.join(output_path, "adapter_model.safetensors"))
    
    # adapter_config.json の作成 (Rank 8 に修正)
    config = {
        "base_model_name_or_path": "Qwen/Qwen2.5-7B-Instruct",
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": 8, # MLXのデフォルトは8
        "target_modules": ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "lora_alpha": 32,
        "lora_dropout": 0.0,
        "fan_in_fan_out": False,
        "bias": "none",
        "inference_mode": True,
        "modules_to_save": None
    }
    with open(os.path.join(output_path, "adapter_config.json"), "w") as f:
        json.dump(config, f, indent=4)
        
    print(f"✅ HF形式のアダプタを保存しました: {output_path}")

if __name__ == "__main__":
    mlx_path = "experiments/exp_20260224_035423/adapter/0001500_adapters.safetensors"
    out_path = "experiments/exp_20260224_035423/hf_adapter_iter1500"
    convert_mlx_adapter_to_hf(mlx_path, out_path)
