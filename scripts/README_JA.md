# スクリプト一覧

[English](README.md) / 日本語

プロジェクトのコマンドラインエントリーポイントです。ほとんどのスクリプトは `src/mirei` の機能を呼び出す薄いラッパーです。

## ディレクトリ

- [`constract_llm/`](constract_llm/README_JA.md) – 言語モデルと文埋め込みモデルの構築・学習・評価。
  - [`dataset/`](constract_llm/dataset/README_JA.md) – クレンジング、前処理、分割、ハードネガティブマイニング、英語埋め込みデータの準備。
  - [`tokenizer/`](constract_llm/tokenizer/README_JA.md) – トークナイザーの学習・マージ・拡張。
  - [`model/`](constract_llm/model/README_JA.md) – モデルの初期化と、カスタム（双方向化）モデルの保存。
  - [`train/`](constract_llm/train/README_JA.md) – 事前学習（`pt/`）、Sentence Transformer の学習（`ft/`）、チェックポイント用ツール（`tools/`）。
  - [`eval/`](constract_llm/eval/README_JA.md) – 下流タスクの FT 評価、MTEB/JMTEB、埋め込み速度ベンチマーク、等方性、埋め込み幾何の解析。

## 実行方法

Python スクリプトは [Google Fire](https://github.com/google/python-fire) で実装しています。設定ファイル（JSON/YAML/TOML）を渡し、個別の値は `--key=value` で上書きします。

```bash
uv run python scripts/constract_llm/dataset/cleanse/cleanse.py config/constract_llm/dataset/cleanse/config.json
uv run python scripts/constract_llm/dataset/cleanse/cleanse.py config/constract_llm/dataset/cleanse/config.json --do_deduplicate=False
```

コマンドラインで渡した値が設定ファイルより優先されます。例外は次のとおりです。

- `train/tools/convert_zero_checkpoint_to_universal.py` は argparse を使い、`eval/ft/run_jmteb.sh` はシェルスクリプトです。
- `eval/analysis/aggregate_results.py` と `compute_pairwise_cka.py` は設定ファイルを取らず、コマンドライン引数だけで動きます。
- `dataset/hard_negative_mine/hard_negative_mine.py` と `eval/isotropic/eval.py` は、設定ファイルの前にサブコマンドが必要です。
- `model/save_custom_model.py` はコマンドライン引数だけでも動きます。

## 設定ファイル

設定は `config/constract_llm/` 配下にあり、スクリプトと同じ構成です。

- `dataset/` – `cleanse/`、`preprocess/`、`split/`、`prepare_english_embedding_data/`
- `tokenizer/` – `train_tokenizer/`、`merge_spm/`、`add_tokens/`
- `model/` – `init_model/`、`save_custom_model/`、`settings/`
- `train/` – `pt/`（事前学習）、`ft/`（Sentence Transformer の学習）、`ds_config/`（DeepSpeed）
- `eval/` – `pt/`（`glue/`、`qa/`、`isotropic/`）、`ft/`（`mteb/`、`isotropic/`、`bench_sbert/`）、`analysis/`
