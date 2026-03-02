# AgentBench-comp

LLMのエージェント能力を競うコンペティションの攻略プロジェクトです。「DB Bench（SQL生成）」と「ALFWorld（行動計画）」の2つのタスクを、単一のモデルで高精度にこなすことを目指します。

## 1. プロジェクト概要

- **タスク**: DB Bench (SQL) & ALFWorld (Action Planning)
- **ターゲット**: 高精度なエージェント能力を単一モデルで実現

## 2. 戦略的アプローチ

- **データ合成 (Distillation)**: ホワイトリストモデル（Qwen3-30B-A3B等）を使用し、思考プロセス付きデータを生成。
- **混合学習 (Multi-task Learning)**: DB Bench, ALFWorld, 一般常識データをブレンド。
- **ハイブリッド運用**: Mac M4 (Local) で開発・学習、Omni Campus (L4) で最終確認。

## 3. 鉄の掟

- **本家データ使用禁止**: AgentBench/ALFWorldのオリジナルデータや模倣データは使用しない。
- **商用API禁止**: OpenAI, Anthropic, Google等のAPIを用いたデータ合成は不可。
- **提出形式**: LoRAはマージ済み、語彙追加なしの状態。

## 4. ディレクトリ構成

```text
AgentBench-comp/
├── data/                       # すべてのデータ管理
├── models/                     # モデル管理
├── scripts/                    # 実行スクリプト
├── eval/                       # 推論・評価関連
├── docs/                       # ドキュメント
├── .env                        # 環境変数
└── requirements.txt            # 依存ライブラリ
```
