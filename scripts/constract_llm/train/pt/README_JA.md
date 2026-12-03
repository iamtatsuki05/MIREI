# 事前学習スクリプト

[English](README.md) / 日本語

言語モデルの事前学習スクリプトです。Hugging Face Transformers の examples をもとにしています。設定ファイルのキーは `ModelArguments`、`DataTrainingArguments`、`TrainingArguments` に振り分けて読み込みます。

| スクリプト | 目的関数 | 引数の定義 |
| --- | --- | --- |
| `run_mlm.py` | Masked Language Modeling | `src/mirei/constract_llm/train/language_model/mlm/data_class/` |
| `run_clm.py` | Causal Language Modeling | `src/mirei/constract_llm/train/language_model/clm/data_class/` |
| `run_mntp.py` | Masked Next Token Prediction | `src/mirei/constract_llm/train/language_model/mntp/data_class/` |

## 使い方

```bash
# MLM（ModernBERT）
uv run python scripts/constract_llm/train/pt/run_mlm.py config/constract_llm/train/pt/ModernBERT-JP-0.5B/stage1.json

# CLM（Llama、Mistral、Qwen2.5）
uv run python scripts/constract_llm/train/pt/run_clm.py config/constract_llm/train/pt/Llama-JP-0.5B/stage1.json

# マルチ GPU
uv run torchrun --standalone --nnodes 1 --nproc-per-node $NUM_GPU \
  scripts/constract_llm/train/pt/run_clm.py config/constract_llm/train/pt/Llama-JP-0.5B/stage1.json
```

`run_mntp.py` も同じ形式で実行します。MNTP 用の設定ファイルはリポジトリにありません。

## `run_mlm.py` / `run_clm.py`

共通のデータ関連オプション:

- 入力: Hub のデータセット（`dataset_name`、`dataset_config_name`）、ローカルファイル（`train_file`、`validation_file`）、トークナイズ済みデータ（`save_to_disk` した DatasetDict を `tokenized_dataset_path` で、Arrow シャードを `tokenized_{train,validation,test}_files` の glob で指定）。
- `streaming`、`max_seq_length`、`max_train_samples`、`max_eval_samples`、`validation_split_percentage`。
- `universal_checkpoint_resume`: DeepSpeed の Universal Checkpoint から 1 回だけ再開します。手順は [`../README_JA.md`](../README_JA.md#gpu-数を変えて再開する) を参照してください。

評価では loss と perplexity を出力します。accuracy が出るのは `prediction_loss_only` が `false` のときだけです（同梱の設定はすべて `true`）。`overwrite_output_dir` を指定しない場合は、`output_dir` 内の最新チェックポイントから再開します。

MLM 固有のオプションは `mlm_probability`（ModernBERT の設定では 0.3）と `line_by_line`、CLM 固有のオプションは `keep_linebreaks` です。

## `run_mntp.py`

MLM と同じ形式のコレーターでデコーダを学習します。モデルは `AutoModelForCausalLM` で読み込むため、`config.json` の `auto_map` で `AutoModelForCausalLM` を MNTP 用クラスに対応付けておく必要があります（例: [`model/save_custom_model.py`](../../model/README_JA.md) を `task_type: mntp` で実行して保存した `LlamaBiForMNTP`）。

`CustomArguments` のオプション:

- `mask_token_type`（既定 `blank`）: トークナイザーにマスクトークンがない場合に使うトークン。`blank` は `_`、`eos` は EOS トークン、`mask` は `<mask>` を追加して使います。
- `data_collator_type`（既定 `default`）: `default` または `all_mask`。
- `lora`（既定 `False`）、`lora_r`（既定 `8`。`lora_alpha` は `2 * lora_r`）、`lora_dropout`（既定 `0.05`）。
- `stop_after_n_steps`（既定 `100000000`）: 指定したステップ数で学習を止めます。

## 設定ファイル

設定は `config/constract_llm/train/pt/` 配下にあり、すべて `ds_config/ds_zero2.json` を使います。

| ディレクトリ | スクリプト |
| --- | --- |
| `ModernBERT-{JP,EN}-{0.5B,1B,3B}/` | `run_mlm.py` |
| `Llama-{JP,EN}-{0.5B,1B,3B}/` | `run_clm.py` |
| `Mistral-EN-0.5B/` | `run_clm.py` |
| `Qwen2.5-Scratch-EN-0.5B/` | `run_clm.py` |

各ディレクトリに `stage1.json` と `stage2.json` があり、ステージ 2 はステージ 1 のモデルから学習を始めます。1B と 3B にはバッチサイズ違いの設定もあります。`stage1.json` / `stage2.json` は total batch を 0.5B と揃えた設定で、`stage1-bs8192.json` / `stage2-bs1024.json`（1B）と `stage1-bs16384.json` / `stage2-bs2048.json`（3B）はファイル名の数値まで total batch を大きくした設定です。
