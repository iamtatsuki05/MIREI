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

## Sequence Packing（文書境界を守る packing）

`run_mlm.py` と `run_clm.py` は共通の packing オプションを受け付けます（実装は
`src/mirei/constract_llm/train/language_model/packing.py`）。文書境界を越える注意は発生しないため、文書単位で学習した場合と
結果が一致したまま、短い文書が多いデータで GPU 利用率を上げられます。

| パラメータ | 既定値 | 説明 |
|---|---|---|
| `packing` | `false` | 複数の文書を 1 行に詰める（`trl.data_utils.pack_dataset` を使用）。MLM では `line_by_line: true` が必要。 |
| `packing_strategy` | `bfd` | `bfd` は文書を分断しない（best-fit decreasing。行より長い文書は切り詰め）。`wrapped` は `group_texts` と同じ連結・分割（境界情報なし）。 |
| `packing_seq_length` | `max_seq_length` | 1 行のトークン数。 |
| `packing_encoder_mode`（MLM） | `auto` | `unpad`: 行を文書に分け直し、ModernBERT が `cu_seqlens` で再度詰める（`flash_attention_2` で本来の packing）。`mask`: 3D のブロック対角 attention mask と文書ごとの `position_ids` を渡す（BERT 系向け）。`auto` は ModernBERT なら `unpad`、それ以外は `mask`。 |
| `packing_mask_document_starts`（CLM） | `true` | 各文書の先頭トークンを CLM の損失から除外する。 |

decoder には文書ごとに振り直した `position_ids` と FlashAttention の varlen 引数（`cu_seq_lens_q/k`、`max_length_q/k`）を渡し、
`attention_mask` は渡しません。`flash_attention_2` は varlen 引数をそのまま使い、`sdpa` / `eager` は transformers（4.53 以降、
torch 2.6 以降）が `position_ids` の折り返しからブロック対角マスクを組み立てます。後者は KV cache があると無効になるため、
スクリプトは packing 時に `use_cache=false` を設定します（保存される `config.json` にも残るので、生成時に必要なら戻してください）。
古いライブラリでは境界なしで黙って学習せず、起動時にエラーにします。`wrapped` では境界処理は一切行いません。packing 時の
「バッチ」は詰めた行の数なので、マイクロバッチあたりおおよそ `per_device_train_batch_size × packing_seq_length` トークンになり、
`packing_seq_length` は `max_seq_length` 以下、MLM の packing は `pad_to_max_length` と併用不可です。

## 設定ファイル

設定は `config/constract_llm/train/pt/` 配下にあり、すべて `ds_config/ds_zero2.json` を使います。

| ディレクトリ | スクリプト |
| --- | --- |
| `ModernBERT-{JP,EN}-{0.5B,1B,3B}/` | `run_mlm.py` |
| `Llama-{JP,EN}-{0.5B,1B,3B}/` | `run_clm.py` |
| `Mistral-EN-0.5B/` | `run_clm.py` |
| `Qwen2.5-Scratch-EN-0.5B/` | `run_clm.py` |

各ディレクトリに `stage1.json` と `stage2.json` があり、ステージ 2 はステージ 1 のモデルから学習を始めます。1B と 3B にはバッチサイズ違いの設定もあります。`stage1.json` / `stage2.json` は total batch を 0.5B と揃えた設定で、`stage1-bs8192.json` / `stage2-bs1024.json`（1B）と `stage1-bs16384.json` / `stage2-bs2048.json`（3B）はファイル名の数値まで total batch を大きくした設定です。
