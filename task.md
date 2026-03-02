# プロジェクトタスク一覧: AgentBench-comp

> [!IMPORTANT]
> **【AIへの絶対遵守ルール】以後のすべての出力、計画書、コードコメント、コミットメッセージは必ず「日本語」で記述すること。**
> **【モデル管理ルール】学習済みアダプターおよびマージ後のモデルを保存する際は、必ず日時（YYYYMMDD_HHMMSS）やパラメータ等を含めたフォルダ名（例: `qwen-agent-adapter_20260221_190000`）で保存し、バージョンを明確に区別すること。**

## Phase 1: 環境構築 & セットアップ

- [x] 依存ライブラリのインストール (MLX, Transformers等)
- [x] モデルのダウンロード (教師: Qwen3-30B-GGUF, 生徒: Qwen3-4B)
- [x] ローカルGPUでのモデル動作確認

## Phase 2: データ生成戦略の策定 (計画)

- [x] データ生成戦略の定義 (SQL & 行動計画)
- [x] 実装計画書の作成

## Phase 3: SQLデータ生成 (DB Bench)

- [x] クリーンな外部スキーマ（Spider等）の準備・変換処理
- [x] SQLクエリ生成用プロンプトの設計 (固有ベンチマークに依存しないText-to-SQL)
- [x] `scripts/generation/gen_sql.py` の実装
  - [x] クエリ生成機能
  - [x] バリデータ (SQLiteでの実行確認)
- [x] 初期データセットの生成 (例: 1000件) & 検証

## Phase 4: 行動計画データ生成 (ALFWorld)

- [x] タスク仕様に基づく独自シミュレータの実装計画 (部屋・アイテム・アクションの独自定義)
- [x] 独自シミュレータを用いた軌跡生成用プロンプト設計 (ReAct形式)
  - [x] 思考 (Thought) -> 行動 (Action) -> 観察 (Observation) のループ
- [x] `scripts/generation/gen_alfworld.py` の実装
- [x] 初期データセットの生成 & 検証

## Phase 5: 学習 (Fine-tuning)

- [x] データをQwen用フォーマット (Chat Template) に変換
  - [x] SQLとALFWorldのデータの混合 (データミックス戦略)
- [/] 学習スクリプトの実装 (`mlx-lm` または `transformers` 使用)
- [ ] 生徒モデルへのLoRAファインチューニング実行

## Phase 7: V3 評価と分析 (済)

- [x] V3-speed (AWQ) の運営環境での完走 (1時間17分)
- [x] スコア 2.0922 の達成
- [x] 弱点の特定 (ALFWorld: Invalid Action 70%, DBBench: Counting/Insert 低迷)

## Phase 8: V4 "Precision & Trajectory" (現在進行中)

### 1. データ生成の高度化
- [ ] **ALFWorld**: 軌跡データ（Thinking -> Action）のバリデータを厳格化。シミュレータの許容するアクションリストの完全一致を保証。
- [ ] **DBBench**: `COUNT` / `SUM` / `INSERT` に特化した 500 件の追加データ生成 (`gen_sql_v4.py`)
- [ ] **データ検証**: 生成データの `Action:` フォーマットが AgentBench の期待する正規表現に合致するか 10% サンプリング確認。

### 2. 学習とマージ
- [ ] **V4 実験フォルダの作成**: `experiments/exp20260228_v4`
- [ ] **学習実行**: 弱点補強データ 30% + 成功済み V3 データ 70% のミックス
- [ ] **Macベンチマーク検証**: BF16 マージ後、Mac 上で「沈黙しないか」「Thought: と Action: を正しく出力するか」を数問テスト。

### 3. 量子化・最終評価
- [ ] **AWQ 変換**: 運営サーバーで `quantize_awq.ipynb` を実行
- [ ] **提出用メタデータ作成**: `llm26advancesubmmission-v4_speed().csv` の更新
- [ ] **最終フォーマット検証**: `.csv` のリポジトリ名とトークンが正しいか、コンマ区切り形式に間違いがないか最終確認。
- [ ] **運営環境一括評価**: スコア 3.5 以上を目指す

## 📚 参照ドキュメント
- [ ] [全自動ワークフロー (train-and-evaluate.md)](.agent/workflows/train-and-evaluate.md) - 学習〜評価の全手順
- [ ] [V3-speed 引き継ぎ書 (HANDOFF_V3_SPEED.md)](HANDOFF_V3_SPEED.md) - トラブル解決集
