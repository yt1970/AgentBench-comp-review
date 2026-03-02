import os
import time
from llama_cpp import Llama
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

def test_teacher_model():
    print("\n" + "="*50)
    print("Testing Teacher Model (GGUF - 30B)...")
    print("="*50)
    
    model_path = "models/teacher/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf"
    
    if not os.path.exists(model_path):
        print(f"FAILED: Model file not found at {model_path}")
        return False
    
    try:
        # MacのGPU(Metal)を使用するようにn_gpu_layersを設定
        # -1 は全てのレイヤーをGPUにオフロードすることを試みます
        llm = Llama(
            model_path=model_path,
            n_gpu_layers=-1, 
            n_ctx=2048,
            verbose=False
        )
        
        prompt = "User: こんにちは。自己紹介をしてください。\nAssistant:"
        start_time = time.time()
        output = llm(prompt, max_tokens=50, stop=["User:", "\n"], echo=False)
        end_time = time.time()
        
        response = output["choices"][0]["text"]
        print(f"Response: {response}")
        print(f"Time taken: {end_time - start_time:.2f}s")
        print("SUCCESS: Teacher model is working correctly on GPU.")
        return True
    except Exception as e:
        print(f"FAILED: Error testing teacher model: {e}")
        return False

def test_student_model():
    print("\n" + "="*50)
    print("Testing Student Model (Standard - 4B)...")
    print("="*50)
    
    model_dir = "models/student"
    
    if not os.path.exists(os.path.join(model_dir, "config.json")):
        print(f"FAILED: Model directory not found at {model_dir}")
        return False
    
    try:
        # Macではmps (Metal Performance Shaders) を使用
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        print(f"Using device: {device}")
        
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            torch_dtype=torch.float16, # 学習時はFP16/BF16が一般的
            device_map={"": device}
        )
        
        prompt = "User: 富士山の高さは？\nAssistant:"
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        
        start_time = time.time()
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=20)
        end_time = time.time()
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"Response: {response.replace(prompt, '').strip()}")
        print(f"Time taken: {end_time - start_time:.2f}s")
        print("SUCCESS: Student model is working correctly.")
        return True
    except Exception as e:
        print(f"FAILED: Error testing student model: {e}")
        return False

if __name__ == "__main__":
    print("Starting Project Environment Check...")
    
    # 生徒モデルはサイズが小さいので先にチェック可能
    student_ok = test_student_model()
    
    # 教師モデルはダウンロードが終わるまで待つ必要がある
    teacher_ok = test_teacher_model()
    
    print("\n" + "="*50)
    print("Final Status:")
    print(f"Student Model: {'OK' if student_ok else 'PENDING/FAILED'}")
    print(f"Teacher Model: {'OK' if teacher_ok else 'PENDING/FAILED'}")
    print("="*50)
