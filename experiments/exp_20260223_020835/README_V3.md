# V3 実験計画書 & モデル改変記録 (EVIDENCE)

## 1. 目的
- 学び指定モデル `Qwen/Qwen2.5-7B-Instruct` のポテンシャルを最大限に引き出す。
- 4Bモデルで課題となった「推論の深さ」と「複雑なSQL構成力」を、7Bへのスケールアップによって解決する。
- 全てのプロセスにおいてアドバンスドコンペ規約 7.6 を遵守する。

## 2. モデル改変の正当性 (Origin of Modification)
本モデルは、以下のステップを経て作成された規約遵守モデルである。

1.  **Original Model**: [Qwen/Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) を公式リポジトリより直接ダウンロード。
2.  **Self-Quantization**: MLXフレームワーク (`mlx_lm.convert`) を使用し、ローカル環境にて **4-bit 量子化** を自ら実施。
    - 指令: `python -m mlx_lm.convert --hf-path models/student -q --q-bits 4`
    - これにより、規約にある「量子化も変更にあたる」という条件を満たしつつ、Mac上での効率的な学習を実現。
3.  **SFT Training**: 独自に生成した 2.5万件超の高品質な「構造化抽出」「SQL生成」「ReAct巡回」データセットを用いて LoRA ファインチューニングを実施。

## 3. 実験設定
- **Base Model**: Qwen2.5-7B (Self-Quantized to 4-bit)
- **Target Tasks**: DB Bench (SQL Generation), ALFWorld (ReAct Planning)
- **Special Focus**: 集計関数（SUM/AVG/GROUP BY）の正確な使い分けと、思考プロセス（Thought）の論理性。

## 4. 規約遵守ステートメント
- 指定モデル以外の派生モデル（他者が配布する量子化版等）は一切使用していない。
- 蒸留（Distillation）はホワイトリストの教師モデルのみから行い、最終的なアーキテクチャは指定モデルと同一である。
- 評価環境（L4 GPU 24GB VRAM）での動作を保証する軽量かつ高性能な設計となっている。
