# Sentence Transformer の学習

[English](README.md) / 日本語

`run_st.py` は `CachedMultipleNegativesRankingLoss`（バッチ内負例。`negative_column_name` を指定した場合は明示的な負例も使用）で Sentence Transformer を学習します。学習には Sentence Transformers の Trainer を使い、終了時にモデルを `output_dir` に保存します。

## 使い方

```bash
uv run python scripts/constract_llm/train/ft/run_st.py config/constract_llm/train/ft/Sentence-ModernBERT-JP-0.5B/ft.json
```

マルチ GPU:

```bash
uv run torchrun --standalone --nnodes 1 --nproc-per-node $NUM_GPU \
  scripts/constract_llm/train/ft/run_st.py config/constract_llm/train/ft/Sentence-ModernBERT-JP-0.5B/ft.json
```

## オプション

定義は `src/mirei/constract_llm/train/st/data_class/` にあります。`TrainingArguments` には Sentence Transformers の `SentenceTransformerTrainingArguments` を使います。

データ（`DataTrainingArguments`）:

- `dataset_name` / `dataset_config_name`、または `train_file` / `validation_file`。
- `use_all_subset`（`dataset_name` の全 config を読み込む）または `use_subsets`（config のリスト）。各サブセットには定数の `label` が付き、`batch_sampler: group_by_label`（全設定で使用）がこれを使ってサブセットごとにバッチをまとめます。
- `max_subset_samples`: サブセットごとの最大サンプル数。
- `anchor_column_name`、`positive_column_name`、`negative_column_name`、`label_column_name`。
- `evaluator_type`（既定 `triplet`）: `triplet` または `information_retrieval`。
- `streaming`、`max_seq_length`、`max_train_samples`、`max_eval_samples`、`validation_split_percentage`（既定 `5`）、`disable_hf_cache`。

モデルと損失（`ModelArguments`）:

- `model_name_or_path`、`trust_remote_code`、`torch_dtype`、`attn_implementation`（既定 `sdpa`）、`low_cpu_mem_usage`。
- `loss_scale`（既定 `20.0`）、`loss_cache_mini_batch_size`、`gather_across_devices`（既定 `False`。GPU 間でバッチ内負例を集約）。

## 設定ファイル

`config/constract_llm/train/ft/<model>/` 配下にあります。各モデルは 2 段階で学習します。

- `pt.json` – WSL（weakly supervised learning、弱教師あり学習）段。事前学習済み（双方向化）モデルから始めます。日本語は `cl-nagoya/ruri-dataset-v2-pt`、英語は `data/processed/english_embedding/wsl/` を使います。
- `ft.json` – FT（教師ありファインチューニング）段。WSL 段のモデル（`Sentence-<model>-PT`）から始めます。日本語は `cl-nagoya/ruri-v3-dataset-ft`、英語は `prepare_english_embedding_data.py` を `ft.json` で実行した出力を使います。

英語データは `scripts/constract_llm/dataset/prepare_english_embedding_data.py` で作成します（設定は `config/constract_llm/dataset/prepare_english_embedding_data/`）。

モデルディレクトリ:

| サイズ | 日本語 | 英語 |
| --- | --- | --- |
| 0.5B | `Sentence-ModernBERT-JP-0.5B`、`Sentence-Llama-Bi-JP-0.5B`、`Sentence-Sarashina-Bi-0.5B` | `Sentence-ModernBERT-EN-0.5B`、`Sentence-Llama-Bi-EN-0.5B`、`Sentence-Sarashina-Bi-EN-0.5B`、`Sentence-Mistral-Bi-EN-0.5B`、`Sentence-Qwen2.5-Bi-EN-0.5B`、`Sentence-Qwen2.5-Scratch-Bi-EN-0.5B`、`Sentence-InstructLM-Bi-EN-0.5B` |
| 1B | `Sentence-ModernBERT-JP-1B`、`Sentence-Llama-Bi-JP-1B`、`Sentence-Sarashina-Bi-JP-1B` | `Sentence-ModernBERT-EN-1B`、`Sentence-Llama-Bi-EN-1B`、`Sentence-Sarashina-Bi-EN-1B` |
| 3B | `Sentence-ModernBERT-JP-3B`、`Sentence-Llama-Bi-JP-3B`、`Sentence-Sarashina-Bi-JP-3B` | `Sentence-ModernBERT-EN-3B`、`Sentence-Llama-Bi-EN-3B`、`Sentence-Sarashina-Bi-EN-3B` |

1B と 3B にはバッチサイズ違いの設定もあります。`pt.json` / `ft.json` は total batch を 0.5B と揃えた設定で、`pt-bs8192.json` / `ft-bs1024.json`（1B）と `pt-bs16384.json` / `ft-bs2048.json`（3B）はファイル名の数値まで total batch を大きくした設定です。
