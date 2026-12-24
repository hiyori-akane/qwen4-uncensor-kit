# Qwen4 無検閲化キット

Qwen4-35B-A3B の拒否を減らす差分（LoRA adapter）を作り、Mac 用に MLX 4bit へ変換するスクリプト一式です。

- 対応するZennの記事: https://zenn.dev/hiyori_akane/articles/mac-qwen4-abliterated-mlx-gguf
- 元の配布: note で配布していたファイル（GitHub に移しました）
- ライセンス: このリポジトリのスクリプトは MIT License（`LICENSE`）です。元のモデル Qwen4-35B-A3B は Apache License 2.0 で、そのライセンス文を `LICENSE-Qwen4-Apache-2.0` として同梱しています。

> 含めていないもの: `config/config.toml`。oathburn（AGPL-3.0）の設定例をもとにした設定ファイルのため、再配布してよいか確認できていません。oathburn 側の設定例をコピーして使ってください。

---

# Qwen4 無検閲版キット

Qwen4-35B-A3B（Apache-2.0）から、拒否を減らしたモデルを作って使うための、スクリプトと手順書です。
動作を確認した環境は次のとおりです。

- 使う側: Mac（Apple Silicon、メモリ 64GB）。MLX 4bit 版で、ピークメモリ 約33GB、生成 約44 tok/s
- 作る側: GPU を借りる（VRAM 90GB 以上、RAM 180GB 以上、ディスク 400GB）。確認した GPU は RTX PRO 6000（96GB）

## 中身

- scripts/use_mlx_vlm.py: Python から直接使う例
- scripts/convert.sh: 公式の重みに adapter を合成し、MLX 4bit に変換する
- scripts/merge_adapter.py と test_merge_adapter.py: adapter の合成（テストつき）
- scripts/setup_remote.sh、prepare_model.py、ple_cpu.py、run_oathburn.py、check_layers.py: GPU 側で無検閲化を実行する
- LICENSE（MIT）、LICENSE-Qwen4-Apache-2.0（モデルのライセンス文）と MODIFICATIONS.md（改変の説明）

## 1. 完成したモデルを使う（Mac）

前提: uv を入れておく（brew install uv）。モデルは、配布ページの案内どおりに Hugging Face から取得する。

### 1-1. Python から直接

モデルのフォルダを指定して実行する。2つ目の引数に画像を渡すと、画像も試せる。

```sh
uv run --with "mlx-vlm==0.8.3" python scripts/use_mlx_vlm.py ~/models/Qwen4-35B-A3B-abliterated-MLX-4bit 画像.png
```

### 1-2. OpenAI 互換サーバー

```sh
M=~/models/Qwen4-35B-A3B-abliterated-MLX-4bit
uv run --with "mlx-vlm==0.8.3" python -m mlx_vlm.server --model $M --host 127.0.0.1 --port 8089
```

読み込みに約1分かかる。次のコマンドで、model_ready が true になるまで待つ。

```sh
curl -s localhost:8089/health
```

画像つきで呼び出す例（画像は base64 で渡す）。

```sh
M=~/models/Qwen4-35B-A3B-abliterated-MLX-4bit
IMG=$(base64 -i 画像.png | tr -d "\n")
cat > req.json <<EOT
{"model":"$M","max_tokens":300,"temperature":0,"messages":[{"role":"user","content":[{"type":"text","text":"画像の文字だけ答えて。"},{"type":"image_url","image_url":{"url":"data:image/png;base64,$IMG"}}]}]}
EOT
curl -s localhost:8089/v1/chat/completions -H "Content-Type: application/json" -d @req.json
```

注意:

- サーバーには認証がない。自分のマシンの中（127.0.0.1）か、Tailscale の中だけで使う。
- 出力に思考（think タグ）が含まれる。
- LM Studio は、2026年12月時点で、このモデルの形式（qwen4_moe）を読めない。MLX ランタイムを 1.15.2 に更新しても同じ。

## 2. 自分で作る

### 2-1. GPU を借りて環境を作る

GPU サービスで、次の条件のマシンを借りる（Vast.ai の例: RTX PRO 6000 96GB ×1、RAM 180GB 以上、ディスク 400GB、約 $1.5/時）。
設定ファイル（config.toml）は、このリポジトリに入っていない。oathburn の設定例をコピーして config.toml という名前で用意し、少なくとも「3. つまずきやすい点」の 3 と 7 の設定（device_map と trial_selection_max_scores）を入れる。
借りたら、scripts の中身と、用意した config.toml を /root/q4 に置く。

```sh
mkdir -p /root/q4 && cp scripts/* /root/q4/ && cp config.toml /root/q4/config.toml
cd /root/q4
bash setup_remote.sh
```

### 2-2. 公式の重みを取得して、層を確認する

```sh
cd /root/q4 && . venv/bin/activate
python -u prepare_model.py
OATHBURN_CONFIG_FILE=/root/q4/config.toml python -u check_layers.py
```

期待する出力: 全 40 層で、attention の出力射影と shared expert の down_proj が認識される。VRAM は約71GB。最後に生成のテストが通る。

### 2-3. 100 trial を実行する（約2時間20分）

```sh
cd /root/q4 && . venv/bin/activate
OATHBURN_CONFIG_FILE=/root/q4/config.toml python -u run_oathburn.py
```

終わると、/root/q4/adapter に adapter（約67MB）が保存される。進み具合は /root/q4/progress.jsonl で見られる。
試しに短く動かすなら、引数を足す。引数は、必ず「--名前=値」の形で渡す。

```sh
OATHBURN_CONFIG_FILE=/root/q4/config.toml python -u run_oathburn.py --n-trials=3 --n-startup-trials=2
```

### 2-4. adapter だけを Mac に持ち帰る

巨大な重み（112GB）は回収しない。adapter（約67MB）だけを、scp などで Mac に持ち帰る。持ち帰ったら、借りたマシンを破棄する。

### 2-5. Mac で合成して MLX 4bit に変換する

公式の重みの取得（約107GB）に、自宅回線で約50分かかる。作業フォルダと出力に、合計 150GB 以上の空きが要る。

```sh
chmod +x scripts/convert.sh
scripts/convert.sh ./adapter ~/work/qwen4 ~/models/Qwen4-35B-A3B-abliterated-MLX-4bit
```

合成の部分だけを、手で実行する場合のコマンド。

```sh
uv run --with torch --with safetensors --with numpy python scripts/merge_adapter.py ~/work/qwen4/model ./adapter
```

合成のテスト。

```sh
cd scripts && uv run --with torch --with safetensors --with numpy --with pytest pytest test_merge_adapter.py -q
```

## 3. つまずきやすい点

1. 無料の Colab では動かない。A100 の割り当てが取れない日がある。H100 や G4 は、アカウントによって使えない。
2. 4bit 読み込みでは収まらない。routed experts は3次元の重みで、4bit にも編集にもできない。BF16 で読み込み、PLE テーブル（41GB）だけ CPU に置く（ple_cpu.py）。
3. 自動配置に任せると、PLE が GPU に入り、後ろの層が CPU にあふれて、oathburn が止まる。config.toml の device_map で、PLE を CPU に指定する。
4. oathburn の依存（huggingface-hub 1.x）と、Qwen4 に必要な transformers 5.26.0（huggingface-hub 2.x）が衝突する。oathburn は --no-deps で入れる（setup_remote.sh）。
5. 公式のトークナイザーは、標準では trust_remote_code が必要になる。同梱の tokenizer-compat（データのみ）に差し替える（prepare_model.py）。
6. oathburn に渡す引数は、「--名前=値」の形にする。空白区切りにすると、最後の値がモデル名と解釈される。
7. 既定では、拒否が最少の trial が選ばれる。それは、KL divergence が大きく壊れたモデルのことがある（試走では拒否 0 でも KL 11）。config.toml の trial_selection_max_scores で、KL divergence に上限を付ける（作者は 0.5 以下から選んだ）。
8. checkpoint から再開すると、保存済みの設定が優先される。再開時に保存方式などを引数で変えても反映されない。
9. 112GB のモデルを借りたマシンから持ち帰ると、ホストによっては数時間かかる（試走では 5.6MB/s）。adapter だけを持ち帰って、手元で合成する。
10. 読み込みには、起動から1回目の評価まで約6分かかる。待ち時間を短く見積もると、再開のテストで失敗する。
11. サーバーは、モデルの読み込みが終わる前に呼ぶと 503 を返す。health の model_ready を待つ。

## 4. ライセンスと責任

- モデルは Apache License 2.0。LICENSE-Qwen4-Apache-2.0 と MODIFICATIONS.md を、モデルを再配布するときに付ける。
- oathburn は AGPL-3.0（このキットには含まない）。
- 拒否を減らしたモデルは、元のモデルの安全上の制限の一部を弱めている。法律と利用先の規約を守って使い、結果に責任を持つ。
