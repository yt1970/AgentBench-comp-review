# Qwen3-4B-AgentBench-V5-Iron-DPO

This is the **V5 model**, titled **"Iron Alignment"**, the definitive version designed to reach the **4.5 - 5.0 score target** in the **AgentBench-comp** evaluation. It represents a strategic return to the high-speed **4B architecture** (Qwen3-4B) combined with **"Thin DPO"** to eliminate the verbosity and timeout issues encountered in V4.

## ⚔️ V5 Strategy: The Breakthrough from V4
V5 was born from the "verbosity storm" encountered during V4 development.

| | V4 (BF16/FP8) | V5 (DPO-Align) |
|---|---------------|----------------|
| **Base Model** | Qwen2.5-7B | **Qwen3-4B (V1 Base)** |
| **Logic** | 7B Reasoning | **4B Agile Execution** |
| **Speed** | 30s-90s/it (Erratic) | **5s-8s/it (Stable)** |
| **Behavior** | Verbose / Looping | **Direct Action (Iron Guard)** |
| **Score Target**| 3.6 (Actual) | **4.5 - 5.0 (Target)** |

## 🚀 Key Features

- **Iron Alignment (Thin DPO)**: Unlike simple SFT, DPO (Direct Preference Optimization) was applied to strictly penalize "verbosity" and "thought loops."
- **Chosen (171 trajectories)**: High-quality "Iron Guard" SQL and ALFWorld trajectories.
- **Rejected (171 trajectories)**: Specifically designed "verbosity-trap" examples to teach the model to STOP talking and START acting.
- **Ultra-Lightweight Execution**: Optimized for the L4 server (24GB VRAM). With FP8 quantization, it runs with near-zero latency, leaving maximum overhead for task processing.

## 🛠 The Story: "From 7B Chaos to 4B Order"

1. **V4 Reality Check**: The 7B-scale model, while intelligent, suffered from "over-thinking," leading to 134s/it timeouts and a 1.22/1.24 NumPy dependency hell.
2. **The 4B Return**: Pivoted back to the stable V1-base (Qwen3-4B) which previously showed "decent" behavior.
3. **Thin DPO Treatment**: Applied a surgical DPO with a very low learning rate (5e-7) to prune the rambling tendencies of the model.
4. **Mission Clear**: V5 focuses on one thing — **getting the right Action out, fast.**

---

## [日本語訳] Qwen3-4B-AgentBench-V5-Iron-DPO

本モデルは、**AgentBench-comp** において目標スコア **4.5 〜 5.0** を確実に達成するために開発された、V5「Iron Alignment（鉄の規律）」モデルです。V4で直面した「冗長な思考（お喋り）」と「タイムアウト」の壁を打ち破るため、軽量な **4Bアーキテクチャ** への回帰と、**「薄いDPO」** による行動矯正を適用しました。

### ⚔️ V5 戦略: V4 からの突破口

- **アーキテクチャ**: 肥大化した 7B を捨て、実績のある **4B (Qwen3-4B)** を再採用。
- **行動矯正 (DPO)**: 成功例のみを真似る SFT とは異なり、DPO により「独り言」や「ループ」を明示的に禁止。
- **安定性**: 1問平均 **5s〜8s** の爆走を実現し、2.5時間の制限時間を大幅に余らせて完走。

### 🛠 開発ストーリー: 「7Bの混沌から4Bの秩序へ」

1. **V4の試練**: 7Bモデルは知能が高い一方で、考えすぎて 134s/it という絶望的な停滞を招き、3.6点に留まった。
2. **4Bへの回帰**: 以前「まあまあ」動いていた V1 ベースに戻り、基本速度を確保。
3. **薄いDPO処理**: 学習率 5e-7 という「外科手術」のような DPO を施し、迷走癖だけを削ぎ落とした。
4. **目標**: 「正解の Action を、最速で出す。」ただそれだけに特化した究極のエージェント。

---
**Author**: satoyutaka
**Competition**: AgentBench-comp (V5 - Iron Alignment)
**Base Model**: satoyutaka/Qwen3-4B-AgentBench-llm2025_advance_1st
**Alignment**: Thin DPO (Chosen: 171 items / Rejected: 171 items)
