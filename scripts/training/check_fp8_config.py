import json

def create_v3_speed_config():
    # V3-speed (FP8) 用の config.json テンプレート
    config = {
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "torch_dtype": "float16",  # 重み自体は FP8 だが、計算精度として指定
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [1, 1]
        }
    }
    
    # これをアップロードするリポジトリに含める想定
    print("=== Generated quantization_config section ===")
    print(json.dumps(config["quantization_config"], indent=4))
    print("\nThis config allows vLLM to automatically detect the model as FP8 quantized.")

if __name__ == "__main__":
    create_v3_speed_config()
