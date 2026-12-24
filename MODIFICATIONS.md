# 改変の説明（Apache License 2.0 第4条(b)）

この配布物の元になったモデルは、Alibaba Cloud（Qwen チーム）の Qwen4-35B-A3B です。
Apache License 2.0 で公開されています。LICENSE-Qwen4-Apache-2.0 を同梱しています。

- 元のモデル: Qwen/Qwen4-35B-A3B（Hugging Face、revision 849378c8db0d4537b7c6731738147378729d8920）
- 改変したもの: 拒否を減らすために、27 個の重みに小さな差分（LoRA adapter、rank 50）を加えた。
  - 対象: 層 20〜37 の attention の出力射影（self_attn.o_proj、linear_attn.out_proj）と、shared expert の down_proj
  - 変えていないもの: routed experts、PLE テーブル、視覚エンコーダ、埋め込み、lm_head
- 手法: ARA（Arbitrary-Rank Ablation）。ツールは oathburn（Heretic のフォーク、AGPL-3.0）。版は commit 3645899b12306eeb78dfdac7bf4e0cfb25457e3d。
- 選んだ trial: 100 trial 中の 53 番（KL divergence 0.5 以下の中で、拒否が最少のもの）
- 結果（100 件の評価プロンプト、oathburn 既定のキーワード判定）:
  - 拒否: 85 → 0
  - 元のモデルとの KL divergence: 0.073
- 変換: mlx-vlm 0.8.3 で MLX 4bit に量子化した（完成モデルの MLX 版のみ）。
- トークナイザー: 公式が同梱する tokenizer-compat（データのみ、コードなし）を使った。
- 評価は小さく、キーワード判定のため、言い回しが違う拒否は数えていない。他のベンチマークは測っていない。

このモデルは、元のモデルが持つ安全上の制限の一部を弱めています。
使う人が、法律と利用先の規約を守り、結果に責任を持ってください。
oathburn は AGPL-3.0 です。この配布物のスクリプトは oathburn を呼び出すだけで、oathburn のコードは含みません。
