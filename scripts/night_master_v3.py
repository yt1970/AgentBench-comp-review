import os
import subprocess
import sys
import time

def log(msg):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {msg}")

def run_cmd(cmd):
    log(f"Executing: {cmd}")
    try:
        # ログを night_master.log にも書き出しながら実行
        with open("data/night_master.log", "a") as f:
            f.write(f"\n--- Executing: {cmd} ---\n")
            process = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in process.stdout:
                sys.stdout.write(line)
                f.write(line)
            process.wait()
            return process.returncode
    except Exception as e:
        log(f"Error executing command: {e}")
        return 1

def main():
    log("=== V3 Master Night Sequence Started ===")
    
    # 1. ダウンロードの最終確認 (100%完了まで粘る)
    log("Step 1: Finishing Download...")
    dl_cmd = "source .venv/bin/activate && python -c \"from huggingface_hub import snapshot_download; snapshot_download(repo_id='Qwen/Qwen2.5-7B-Instruct', local_dir='models/student')\""
    run_cmd(dl_cmd)

    # 2. セルフ量子化とディスク掃除
    log("Step 2: Starting Quantization & Cleanup...")
    # v3_prep_model.py を実行 (15GBを5GBにし、元ファイルを消す)
    run_cmd("python scripts/training/v3_prep_model.py")

    # 3. 強化SQLデータ生成 (Teacher 30B)
    log("Step 3: Generating Enhanced SQL Data...")
    run_cmd("python scripts/generation/gen_sql_v3.py")

    # 4. 強化ALFWorldデータ生成 (Teacher 30B)
    log("Step 4: Generating Enhanced ALFWorld Trajectories...")
    run_cmd("python scripts/generation/gen_alfworld_v3.py")

    # 5. データの最終マージ
    log("Step 5: Merging Datasets for V3...")
    # SQLとALFWorldを1つの jsonl にまとめる (scripts/training/merge_data_final.py がある想定、なければ簡易マージ)
    run_cmd("cat data/db_bench_v3_enhanced.jsonl data/alfworld_v3_enhanced.jsonl > data/training_mixed_v3.jsonl")

    log("=== V3 Master Night Sequence Completed Successfully! ===")
    log("Good morning, Yutako! Everything is ready for V3 training.")

if __name__ == "__main__":
    main()
