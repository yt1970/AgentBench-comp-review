# AgentBench-comp V5 DPO 戦略: "Iron Guard"

## 目標 (Objective)
AgentBench（DBBench, ALFWorld）において、モデルの「不必要なおしゃべり（Chatty）」を排除し、厳格な出力フォーマット（Thought -> Action -> Observation ループ）を死守させるためのDPOアライメントを実施する。

- ターゲットスコア: 4.5 〜 5.0
- ペルソナ: "Iron Guard"（無駄口を叩かず、沈黙のうちにタスクを完遂する冷徹なエージェント）

## 背景・課題 (Current Issues in V4)
V4 (Qwen3-7B) は高知能ではあったが、「考えすぎる」性質があり、1つのプロンプトに対して複数パターンの推論（ループ）を行ったり、最後のアクションを出す前にタイムアウトするエラーが多発（67%がInvalid Action）。この「冗長性」が最大の減点要因であった。

## 解決策: Thin DPO on Qwen3-4B
今回は強力な7Bモデルを敢えて捨て、軽量で安定した **Qwen3-4B (V1ベース)** に回帰する。その上で、動作矯正に特化したDPO（Direct Preference Optimization）を適用する。

### 教師データの構造
- **Chosen (良い例)**:
  - `Thought:` に必要最小限の思考だけを記す。
  - すぐに `Action: ...` を実行する。
- **Rejected (悪い例)**:
  - 冒頭で「こんにちは」「かしこまりました」などの挨拶や補足をする。
  - 無駄に長い文字数で思考を展開する。

### 学習設定 (train_dpo_v5.py)
最も重要なポイントは、「モデルに確実にフォーマット（`Action:` の形式）を遵守させること」であるため、以下の設定を採用した。

1. **`max_length=2048`**:
   - 当初の1024では、Rejected側の「長いおしゃべり」の後方にある肝心の `Action:` 部分までモデルが読み込めず、Actionフォーマットが崩れる危険性があったため拡張。
2. **`target_modules=["q_proj", "v_proj", "k_proj", "o_proj"]`**:
   - 表現の修正（v_proj）だけでなく、長い文脈の維持（q, k）と、最終的なフォーマットの形成（o_proj）までを一貫して矯正するため、Attention全層をターゲットに指定。
   - ※VRAM（Mac）の超過爆発を防ぐため、MLP層（gate_proj等）は今回除外。

## 今後のフロー（明朝以降）
1. **DPO学習の完了確認**
2. **マージ & HFアップロード**: `merge_and_upload_v5.py` を実行し、ベースモデルに今回のアダプターを統合しHugging Faceへプッシュ。
3. **推論テスト**: Macのローカル環境にて `verify_discipline_v5.py` を実行し、「Iron Guard」としての沈黙・フォーマット遵守が達成されているか確認。
4. **AWQ量子化 & 評価**: 運営環境にて量子化と最終評価を実行。
