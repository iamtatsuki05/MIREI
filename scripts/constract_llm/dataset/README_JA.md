# データセット処理スクリプト

[English](README.md) / 日本語

言語モデルと埋め込みモデルの学習用にデータセットを準備するスクリプトです。どのスクリプトも第1引数に設定ファイル（JSON/YAML/TOML）を取り（`hard_negative_mine.py` は先にサブコマンドが必要）、設定ファイルの最上位のキーはコマンドラインで `--key=value` と指定して上書きできます。

## 処理の流れ

1. `cleanse/`: 重複レコードと、時刻表記・数字のみ・URL・メールアドレスを含むテキストを除去します。
2. `preprocess/`: テキストフィールドに NFKC 正規化と空白の圧縮を適用します。
3. `split/`: 訓練・検証・テストセットに分割します。

```bash
uv run python scripts/constract_llm/dataset/cleanse/cleanse.py config/constract_llm/dataset/cleanse/config.json
uv run python scripts/constract_llm/dataset/preprocess/preprocess.py config/constract_llm/dataset/preprocess/config.json
uv run python scripts/constract_llm/dataset/split/split.py config/constract_llm/dataset/split/config.json
```

各ステップのパラメータは [cleanse/README_JA.md](cleanse/README_JA.md)、[preprocess/README_JA.md](preprocess/README_JA.md)、[split/README_JA.md](split/README_JA.md) を参照してください。

## その他のスクリプト

### `prepare_english_embedding_data.py`

Hugging Face のデータセットリポジトリ `sentence-transformers/embedding-training-data` から `.jsonl.gz` ファイルをダウンロードし、埋め込み学習用の JSONL に変換します。

```bash
uv run python scripts/constract_llm/dataset/prepare_english_embedding_data.py config/constract_llm/dataset/prepare_english_embedding_data/wsl.json
uv run python scripts/constract_llm/dataset/prepare_english_embedding_data.py config/constract_llm/dataset/prepare_english_embedding_data/ft.json
```

- `mode: wsl` では `anchor`/`positive` のペアを書き出します。`mode: ft` では `anchor`/`positive`/`negative` の三つ組を書き出し、`random_negative: true` のペア形式ソースでは同じソース内の別の正例から負例をサンプリングします。
- 各行の `label` には設定ファイルで指定したソースのラベルが入ります。
- 行は `seed` でシャッフルされ、`train.jsonl` と `validation.jsonl` に分けて保存されます（`validation_fraction`、既定値 `0.01`）。設定と行数は `manifest.json` に記録されます。
- 出力先の既定値は `data/processed/english_embedding/<mode>` です。
- `max_samples_per_source` を指定すると全ソースの読み込み行数に上限がかかり、各ソースの `max_samples` は置き換えられます。

### `hard_negative_mine/hard_negative_mine.py`

クエリと文書のデータに対し、疎な検索モデルでハードネガティブを抽出します。Sudachi または MeCab（`tokenizer.type`）でトークナイズし、BM25（`bm25s`）または TF-IDF（`tfidf`）のモデルを文書で学習するか `embedder.embedder_path` から読み込んだうえで、クエリごとに `num_negatives` 件の負例を `output_dir/hard_negatives_<split>.json` に保存します（ローカル JSON を入力した場合は `hard_negatives_custom.json`）。

```bash
uv run python scripts/constract_llm/dataset/hard_negative_mine/hard_negative_mine.py mine path/to/config.json
uv run python scripts/constract_llm/dataset/hard_negative_mine/hard_negative_mine.py train path/to/config.json
```

サブコマンドは省略できません。`mine` は負例を抽出し、`train` はモデルを学習して `output_dir/<embedder.type>_model` に保存するだけです。このスクリプト用の設定ファイルはリポジトリにないため、モジュールの docstring にある例を参考にしてください。docstring には本番利用の準備がまだ整っていないとも書かれています。
