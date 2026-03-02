---
description: BF16モデルの学習から評価までの全自動ワークフロー（V4以降用）
---

# 🏆 AgentBench 勝利のワークフロー

設定を変えるだけで、学習 → 変換 → 評価 まで一気通貫で実行できるワークフロー。

---

## ★★★ 設定（ここだけ変える） ★★★

```bash
# バージョン名（V4, V5, ...）
export VERSION="v4"

# ベースモデル
export BASE_MODEL="Qwen/Qwen2.5-7B-Instruct"

# 学習データ
export TRAIN_DATA="data/sft/${VERSION}_train.jsonl"

# 学習ステップ数
export TRAIN_STEPS=1500

# 学習率
export LEARNING_RATE=1e-5

# LoRA ランク
export LORA_RANK=16

# HF リポジトリ名
export HF_USER="satoyutaka"
export HF_REPO_BF16="${HF_USER}/Qwen2.5-7B-AgentBench-llm2025_advance_${VERSION}-BF16"
export HF_REPO_SPEED="${HF_USER}/Qwen2.5-7B-AgentBench-llm2025_advance_${VERSION}-speed"
```

---

## Phase 1: Mac での学習（Apple Silicon）

### Step 1-1: ベースモデルを GGUF に変換（メモリ節約）

```bash
# mlx_lm を使ってモデルを4bit量子化（Mac用）
python -m mlx_lm.convert \
  --hf-path ${BASE_MODEL} \
  --mlx-path experiments/${VERSION}/mlx_4bit \
  -q --q-bits 4
```

### Step 1-2: MLX で LoRA 学習

```bash
python -m mlx_lm.lora \
  --model experiments/${VERSION}/mlx_4bit \
  --data ${TRAIN_DATA} \
  --train \
  --iters ${TRAIN_STEPS} \
  --learning-rate ${LEARNING_RATE} \
  --lora-rank ${LORA_RANK} \
  --batch-size 1 \
  --adapter-path experiments/${VERSION}/adapters
```

### Step 1-3: アダプタを PEFT 形式に変換

```bash
python scripts/training/convert_mlx_to_peft.py \
  --mlx-adapter experiments/${VERSION}/adapters \
  --output experiments/${VERSION}/peft_adapter \
  --base-model ${BASE_MODEL}
```

### Step 1-4: BF16 マージ

```bash
python scripts/training/merge_peft_to_bf16.py \
  --base-model ${BASE_MODEL} \
  --adapter experiments/${VERSION}/peft_adapter \
  --output experiments/${VERSION}/merged_model_bf16
```

### Step 1-5: BF16 モデルを HF にアップロード

```bash
python -c "
from huggingface_hub import HfApi
import os
api = HfApi(token=os.getenv('HF_TOKEN'))
api.create_repo(repo_id='${HF_REPO_BF16}', exist_ok=True)
api.upload_folder(
    folder_path='experiments/${VERSION}/merged_model_bf16',
    repo_id='${HF_REPO_BF16}'
)
print('✅ BF16 uploaded to: https://huggingface.co/${HF_REPO_BF16}')
"
```

---

## Phase 2: 運営サーバーでの AWQ 変換（L4 GPU）

### Step 2-0: 事前準備

```bash
# vLLM を停止（GPUメモリ確保）
sudo kill $(pgrep -f vllm) 2>/dev/null; sleep 3

# 必要なライブラリをインストール
pip install transformers==4.51.3 tokenizers autoawq==0.2.9 huggingface_hub

# Docker との互換性を維持（重要！忘れると評価ワーカーが壊れる）
pip install "requests<2.32"

# キャッシュの権限問題を回避
export HF_HOME=/tmp/hf_cache
```

### Step 2-1: AWQ 量子化 → HF アップロード

```bash
python3 -c "
from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer
from huggingface_hub import HfApi
import os

model_id = '${HF_REPO_BF16}'
quant_id = '${HF_REPO_SPEED}'
save_path = '/tmp/${VERSION}-speed-awq'
token = os.environ.get('HF_TOKEN')

print('Loading model...')
model = AutoAWQForCausalLM.from_pretrained(model_id, safetensors=True)
tokenizer = AutoTokenizer.from_pretrained(model_id, token=token)

print('Quantizing AWQ...')
quant_config = {'zero_point': True, 'q_group_size': 128, 'w_bit': 4, 'version': 'GEMM'}
calib_data = [
    'Thinking: I need to solve this SQL problem. Action: SELECT count(*) FROM users WHERE age > 20;',
    'THOUGHT: I should look around the room first. ACTION: look',
    'Thinking: The query requires a JOIN. Action: SELECT a.name, b.score FROM students a JOIN exams b ON a.id = b.student_id;',
    'THOUGHT: I found the object. ACTION: take apple 1 from table 1',
] * 32
model.quantize(tokenizer, quant_config=quant_config, calib_data=calib_data)

print('Saving and Uploading...')
model.save_quantized(save_path)
tokenizer.save_pretrained(save_path)

api = HfApi(token=token)
api.create_repo(repo_id=quant_id, exist_ok=True)
api.upload_folder(folder_path=save_path, repo_id=quant_id)
print(f'✅ AWQ uploaded to: https://huggingface.co/{quant_id}')
"
```

---

## Phase 3: 評価実行（運営サーバー）

### Step 3-1: vLLM でモデル起動

```bash
cd ~/AgentBench
./update_model.sh ${HF_REPO_SPEED}
```

### Step 3-2: 評価ワーカーの再起動

```bash
sudo systemctl restart agentbench-controller.service
sudo systemctl restart agentbench-worker-dbbench.service
sudo systemctl restart agentbench-worker-alfworld.service
sleep 15
```

### Step 3-3: 評価開始（両タスク並列）

ターミナル1:
```bash
cd ~/AgentBench && python3 -m src.assigner -c configs/assignments/dbbench-vllm.yaml
```

ターミナル2:
```bash
cd ~/AgentBench && python3 -m src.assigner -c configs/assignments/alfworld-vllm.yaml
```

---

## 🚨 よくあるトラブルと対処法

| 症状 | 原因 | 対処 |
|------|------|------|
| vLLM 起動失敗 (Engine core failed) | config.json の互換性問題 | `layer_types` を削除、`rope_theta` を確認 |
| OOM (CUDA out of memory) | vLLM がGPUメモリ占有 | `sudo kill $(pgrep -f vllm)` |
| `URLSchemeUnknown: http+docker` | `requests>=2.32` | `pip install "requests<2.32"` |
| `Task does not exist` | ワーカー未起動 | `systemctl restart` して `sleep 15` |
| `attention_type` エラー | transformers が新しすぎ | `transformers==4.51.3` を使う |
| `tokenizer.json` 読み込みエラー | tokenizers バージョン | `tokenizers` を最新に |
| キャリブレーション zstd エラー | fsspec が zstd 未対応 | `calib_data=` で自前データを渡す |
| HF キャッシュ PermissionError | root が作ったキャッシュ | `export HF_HOME=/tmp/hf_cache` |

---

## 📊 パフォーマンス目安

| 形式 | サイズ | 150問推定時間 | 2.5h制限 |
|------|--------|-------------|----------|
| BF16 | 15 GB | 2時間55分 | ❌ 超過 |
| AWQ 4-bit | 5.5 GB | 1時間38分 | ✅ 余裕 |

---

**Author**: おぱくん & ゆたこさん 🕵️‍♂️✨🚀🤝🦾☕️
**Last Updated**: 2026-02-27
