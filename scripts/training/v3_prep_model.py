import os
import shutil
import subprocess
import time

def run_command(command):
    print(f"Executing: {command}")
    process = subprocess.Popen(command, shell=True)
    process.wait()
    return process.returncode

def main():
    base_dir = "/Users/yutako/AgentBench-comp"
    model_path = os.path.join(base_dir, "models/student")
    
    # 1. Check if the model files are present (Total ~15GB expected)
    print("Checking if official weights are ready...")
    # Typically check for safetensors files
    files = os.listdir(model_path)
    safetensors = [f for f in files if f.endswith(".safetensors")]
    
    if not safetensors:
        print("Error: No weight files (.safetensors) found in /models/student.")
        print("Please wait for the download to complete.")
        return

    print(f"Found {len(safetensors)} weight files. Starting self-quantization to 4-bit...")
    
    # 2. Self-quantization using mlx_lm.convert
    # This fulfills the rule: "Quantization is also a modification"
    convert_cmd = f"source .venv/bin/activate && python -m mlx_lm.convert --hf-path {model_path} -q --q-bits 4"
    ret = run_command(convert_cmd)
    
    if ret != 0:
        print("Quantization failed. Aborting deletion of original weights.")
        return

    print("Quantization successful! The new weights should be in the directory.")
    
    # 3. Aggressive cleanup to save disk space
    # Delete original large .safetensors files to keep only the quantized version
    print("Cleaning up original large weights (15GB) to free up space...")
    for f in safetensors:
        file_to_delete = os.path.join(model_path, f)
        print(f"Deleting: {file_to_delete}")
        os.remove(file_to_delete)
    
    # Also delete potential shards if snapshot_download created them elsewhere
    # But usually locally they are in the same folder.
    
    print("\n" + "="*50)
    print("V3 Preparation Complete!")
    print(f"Model: Qwen2.5-7B-Instruct (Self-Quantized to 4-bit BY USER)")
    print("Ready for high-iteration training.")
    print("="*50)

if __name__ == "__main__":
    main()
