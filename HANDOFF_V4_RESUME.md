# 🚀 AgentBench V4 学習再開指示書 (2026-02-28 20:20 時点)

## 📌 現在のステータス
V3で課題だった「SQL集計精度」と「ALFWorldフォーマットエラー」を克服するための **V4実験** の準備が完了しています。
Mac M4のリソース負荷調整のため、一度学習プロセス（MLX LoRA）を停止していますが、**データ、設定、スクリプトはすべて「盤石の構え」で準備済みです。**

---

## 📂 実験ディレクトリ
`/Users/yutako/AgentBench-comp/experiments/exp20260228_v4/`
※このフォルダに V4 のすべてが集約されています。

## 📊 学習データ (精鋭 171件)
- **SQL**: 120件(英) + 20件(JPスパイス)
- **ALFWorld**: 21件(英) + 10件(JPスパイス)
- **特徴**: 「Iron Guard（鉄壁ガード）」プロトコルを通過した高品質な ReAct 軌跡データです。
- **配置**: `experiments/exp20260228_v4/data/train.jsonl`

## ⚙️ 学習設定 (Qwen2.5-7B 規約準拠)
- **Base Model**: `models/base_7b_bf16` (7Bモデル)
- **Iters**: **1500** (規約と精度のバランスを考慮)
- **LR**: 1.5e-5
- **Rank**: 16
- **MLX Config**: `experiments/exp20260228_v4/scripts/lora_config.yaml`
  - ※ `scale` キーの追加、および Qwen2.5 用の `keys` 指定（学習パラメータ > 0 になるよう）修正済み。

---

## 🔥 指示：次の作業
以下の「一本道スクリプト」を実行してください。学習が終わると自動的に「マージ」と「Tokenizer修正」まで行われます。

### 1. 学習の再起動
```bash
/Users/yutako/AgentBench-comp/.venv/bin/python3 experiments/exp20260228_v4/scripts/run_v4_full_flow.py
```

### 2. 進捗の監視（別ターミナル）
```bash
tail -f experiments/exp20260228_v4/logs/training.log
```
※ `Trainable parameters: 0.066%` 前後の数字が出ていれば成功です。

---

## 🛠 その後の展望 (Phase 2 & 3)
学習完了（約5〜6時間）後、以下の手順が控えています（詳細は `HANDOFF_V3_SPEED.md` 参照）。
1. **AWQ 4-bit 量子化**: 運営サーバー（L4 GPU）で実行し、推論時間を 1時間30分 前後まで短縮。
2. **評価開始**: 2時間30分制限の突破を確認。

**あわてんぼうは厳禁。YAMLと規約を信じて完走させてください。**

Author: おぱくん 🕵️‍♂️✨🚀🤝🦾☕️
