import os
import subprocess
import datetime
import json

def main():
    # --- CONFIGURATION (Managed in experiment folder) ---
    exp_dir = "experiments/exp20260228_v4"
    data_dir = os.path.join(exp_dir, "data")
    adapter_path = os.path.join(exp_dir, "adapters")
    log_file = os.path.join(exp_dir, "logs/training_log.txt")
    
    # MLX LoRA Params
    model_name = "models/Qwen2.5-3B-Instruct"
    iters = 1200
    batch_size = 4
    learning_rate = 2e-5
    
    # --- STEP 1: LOGGING ---
    print(f"V4 FINAL BATTLE TRAINING - Experiment: {exp_dir}")
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # Write experiment status
    with open(os.path.join(exp_dir, "experiment_info.yaml"), "a") as f:
        f.write(f"\n# Training Session started at: {now}\n")
        f.write(f"last_training_config:\n")
        f.write(f"  model: {model_name}\n")
        f.write(f"  iters: {iters}\n")
        f.write(f"  batch_size: {batch_size}\n")
        f.write(f"  learning_rate: {learning_rate}\n")
        f.write(f"  data_path: {data_dir}/train.jsonl\n")

    # --- STEP 2: MLX LORA COMMAND ---
    command = [
        "/Users/yutako/AgentBench-comp/.venv/bin/python3", "-m", "mlx_lm.lora",
        "--model", model_name,
        "--train",
        "--data", data_dir,
        "--iters", str(iters),
        "--batch-size", str(batch_size),
        "--learning-rate", str(learning_rate),
        "--adapter-path", adapter_path,
        "--save-every", "100"
    ]
    
    # --- STEP 3: EXECUTE & CAPTURE LOGS ---
    print(f"Starting MLX LoRA training in background...")
    print(f"Adapters will be saved to: {adapter_path}")
    print(f"Training history will be recorded to: {log_file}")
    
    with open(log_file, "w") as f_log:
        f_log.write(f"--- Training Execution Log {now} ---\n")
        # MLX Training Execution
        process = subprocess.Popen(command, stdout=f_log, stderr=subprocess.STDOUT)
        
    print(f"Training started. (Process ID: {process.pid})")
    print(f"Check logs with: tail -f {log_file}")

if __name__ == "__main__":
    main()
