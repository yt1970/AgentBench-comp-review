# 🚀 V3-speed 引き継ぎ書（2026-02-27 08:40 時点）

## 🎯 ゴール
V3モデル（7B）の知能はそのままに、**推論速度を上げて2.5時間のタイムアウト制限を突破する**。

## 📊 現在の状況

### ✅ 完了していること
- V3-BF16（15GB）は HF にアップ済み → `satoyutaka/Qwen2.5-7B-AgentBench-llm2025_advance_v3-BF16`
- V3-BF16 で評価を実施済み → **タイムアウト（2時間55分 > 制限2時間30分）** で失敗
- Mac 上での GGUF 変換済み（HF: `...-GGUF`）→ vLLM が config.json なしで拒否 ❌
- Mac 上での FP8 変換済み（HF: `...-speed` の旧版）→ vLLM エンジンクラッシュ ❌
- Colab での BitsAndBytes 4-bit 変換（HF: `...-speed` の旧版）→ vLLM 自動認識失敗 ❌

### 🔄 進行中（サーバーで実行中のはず）
**運営サーバー（L4 GPU）上で GPTQ 4-bit 量子化を実行中**

実行したコマンド：
```bash
pip install transformers==4.44.2 && export HF_HOME=/tmp/hf_cache && python3 -c "
from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig
from transformers import AutoTokenizer
from huggingface_hub import HfApi
import torch, os

model_id = 'satoyutaka/Qwen2.5-7B-AgentBench-llm2025_advance_v3-BF16'
quant_id = 'satoyutaka/Qwen2.5-7B-AgentBench-llm2025_advance_v3-speed'
save_path = '/tmp/v3-speed-gptq'
token = os.environ.get('HF_TOKEN')

tokenizer = AutoTokenizer.from_pretrained(model_id, token=token)
quantize_config = BaseQuantizeConfig(bits=4, group_size=128, desc_act=False)
model = AutoGPTQForCausalLM.from_pretrained(model_id, quantize_config, torch_dtype=torch.float16, device_map='auto')

examples = [tokenizer('Thinking: I need to solve this SQL problem. Action: SELECT * FROM users;')] * 32
model.quantize(examples)

model.save_quantized(save_path)
tokenizer.save_pretrained(save_path)

api = HfApi(token=token)
api.create_repo(repo_id=quant_id, exist_ok=True)
api.upload_folder(folder_path=save_path, repo_id=quant_id)
print('Done! Model is at: https://huggingface.co/' + quant_id)
"
```

**ポイント**: `transformers==4.44.2` にダウングレードしたのは、最新版の `attention_type` 属性と `auto_gptq` の `LayerHijacker` が衝突するため。

---

## 🔍 帰ってきたらまず確認すること

### 1. サーバーのターミナルを確認
- `Done! Model is at: https://huggingface.co/satoyutaka/Qwen2.5-7B-AgentBench-llm2025_advance_v3-speed` と表示されていれば **成功** 🎉
- エラーが出ていれば **失敗** → 下の「失敗時の対処」を参照

### 2. HF リポジトリを確認
- https://huggingface.co/satoyutaka/Qwen2.5-7B-AgentBench-llm2025_advance_v3-speed
- `model.safetensors` のサイズが **約4〜5GB** なら GPTQ 変換成功
- `config.json` 内に `"quantization_config"` セクションがあれば完璧

### 3. 成功していた場合 → 評価実行
```bash
cd ~/AgentBench && \
./update_model.sh satoyutaka/Qwen2.5-7B-AgentBench-llm2025_advance_v3-speed && \
sudo systemctl restart agentbench-controller.service && \
sudo systemctl restart agentbench-worker-dbbench.service && \
sudo systemctl restart agentbench-worker-alfworld.service && \
sleep 5 && \
python3 -m src.assigner -c configs/assignments/dbbench-vllm.yaml && \
python3 -m src.assigner -c configs/assignments/alfworld-vllm.yaml && \
echo "🚀 V3-speed 評価開始！"
```

---

## ❌ 失敗時の対処

### パターンA: `attention_type` エラー（LayerHijacker）
→ `transformers==4.44.2` のインストールが効いていない可能性。
→ 対処: `pip install transformers==4.44.2` を明示的に実行してから再実行。

### パターンB: OOM（Out of Memory）
→ vLLM がGPUメモリを占有している可能性。
→ 対処: `sudo kill $(pgrep -f vllm)` でvLLMを停止してから再実行。

### パターンC: vLLM 起動時に `Engine core initialization failed`
→ GPTQ 形式が vLLM v0.13.0 で認識されない場合。
→ 対処: `config.json` の `quantization_config` セクションを確認。
  `"quant_method": "gptq"` が含まれていれば、vLLM は認識するはず。

### パターンD: transformers のダウングレード後もエラー
→ 対処（最終手段）: `optimum` 経由で GPTQ を作成する。
```bash
pip install optimum[gptq]
```

---

## 📋 これまでの「七転び八起き」全記録

| # | 手法 | 環境 | 結果 | 原因 |
|---|------|------|------|------|
| 0 | V3-BF16 そのまま | 運営L4 | ❌ タイムアウト | 15GBが重すぎ（2h55m > 2h30m） |
| 1 | GGUF (Q4_K_M) | Mac→HF→運営 | ❌ 起動失敗 | config.json なし、vLLM が認識不可 |
| 2 | FP8 (Float8) | Mac→HF→運営 | ❌ エンジンクラッシュ | スケーリング係数不足 |
| 3 | AutoAWQ | Colab A100 | ❌ 量子化失敗 | attention_type 属性エラー |
| 4 | llm-compressor | Colab | ❌ インストール不可 | PyPI に未登録 |
| 5 | AutoGPTQ | Colab T4 | ❌ インストール不可 | Python 3.12 用 Wheel なし |
| 6 | Transformers GPTQ | Colab T4 | ❌ 量子化失敗 | optimum の QuantizeConfig バグ |
| 7 | BitsAndBytes 4-bit | Colab T4→HF→運営 | ❌ 起動失敗 | vLLM 自動認識失敗 |
| 8 | AutoGPTQ (新版transformers) | 運営L4 | ❌ 量子化失敗 | attention_type 属性エラー |
| 9 | AutoGPTQ (transformers 4.44.2) | 運営L4 | ❌ tokenizer読み込み失敗 | tokenizers が古すぎて新形式の tokenizer.json を解析不可 |
| 10 | **AutoGPTQ (transformers 4.44.2 + tokenizers>=0.22)** | **運営L4** | **🔄 実行中** | **tokenizers だけ新しくして板挟みを突破！** |

---

## 🗂 関連ファイル（Mac側）

| ファイル | 用途 |
|---------|------|
| `scripts/training/quantize_gptq.ipynb` | GPTQ変換ノートブック（再利用可能） |
| `scripts/training/upload_v3_speed.py` | HFアップロードスクリプト |
| `scripts/training/convert_v3_to_speed.py` | FP8変換スクリプト（失敗済み） |
| `scripts/training/upload_v3_gguf.py` | GGUFアップロード（失敗済み） |
| `experiments/exp_20260224_035423/merged_model_bf16/` | V3-BF16 元モデル |
| `experiments/exp_20260224_035423/v3_speed_fp8/` | FP8版（失敗済み） |
| `experiments/exp_20260224_035423/v3_Q4_K_M.gguf` | GGUF版（失敗済み） |

## 🔑 重要な環境情報

| 項目 | 値 |
|------|-----|
| 運営vLLM | `vllm/vllm-openai:v0.13.0` (Docker) |
| 運営GPU | NVIDIA L4 (24GB VRAM) |
| 規約の量子化形式 | AWQ, GPTQ 等（config.json で自動認識必須） |
| 運営の起動オプション | `--quantization` は付与されない |
| HFリポ（BF16） | `satoyutaka/Qwen2.5-7B-AgentBench-llm2025_advance_v3-BF16` |
| HFリポ（speed） | `satoyutaka/Qwen2.5-7B-AgentBench-llm2025_advance_v3-speed` |

---

**Author**: おぱくん（Antigravity）🕵️‍♂️✨🚀🤝🦾☕️
**Last Updated**: 2026-02-27 08:40 JST
