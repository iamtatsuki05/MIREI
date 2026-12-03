# Sentence Transformer Training

English / [日本語](README_JA.md)

`run_st.py` trains a Sentence Transformer with `CachedMultipleNegativesRankingLoss` (in-batch negatives, plus an explicit negative when `negative_column_name` is set). Training uses the Sentence Transformers Trainer, and the model is saved to `output_dir` at the end.

## Usage

```bash
uv run python scripts/constract_llm/train/ft/run_st.py config/constract_llm/train/ft/Sentence-ModernBERT-JP-0.5B/ft.json
```

Multi-GPU:

```bash
uv run torchrun --standalone --nnodes 1 --nproc-per-node $NUM_GPU \
  scripts/constract_llm/train/ft/run_st.py config/constract_llm/train/ft/Sentence-ModernBERT-JP-0.5B/ft.json
```

## Options

Defined in `src/mirei/constract_llm/train/st/data_class/`. `TrainingArguments` are the Sentence Transformers `SentenceTransformerTrainingArguments`.

Data (`DataTrainingArguments`):

- `dataset_name` / `dataset_config_name`, or `train_file` / `validation_file`.
- `use_all_subset` (load every config of `dataset_name`) or `use_subsets` (a list of configs). Each subset gets a constant `label`, which `batch_sampler: group_by_label` (used in all configs) uses to group batches by subset.
- `max_subset_samples`: maximum samples per subset.
- `anchor_column_name`, `positive_column_name`, `negative_column_name`, `label_column_name`.
- `evaluator_type` (default `triplet`): `triplet` or `information_retrieval`.
- `streaming`, `max_seq_length`, `max_train_samples`, `max_eval_samples`, `validation_split_percentage` (default `5`), `disable_hf_cache`.

Model and loss (`ModelArguments`):

- `model_name_or_path`, `trust_remote_code`, `torch_dtype`, `attn_implementation` (default `sdpa`), `low_cpu_mem_usage`.
- `loss_scale` (default `20.0`), `loss_cache_mini_batch_size`, `gather_across_devices` (default `False`; gathers in-batch negatives across GPUs).

## Configs

Under `config/constract_llm/train/ft/<model>/`. Each model is trained in two stages:

- `pt.json` – WSL (weakly supervised learning) stage, starting from a pre-trained (bidirectional) model. Japanese configs use `cl-nagoya/ruri-dataset-v2-pt`; English configs use `data/processed/english_embedding/wsl/`.
- `ft.json` – FT (supervised fine-tuning) stage, starting from the WSL model (`Sentence-<model>-PT`). Japanese configs use `cl-nagoya/ruri-v3-dataset-ft`; English configs use the output of `prepare_english_embedding_data.py` with `ft.json`.

The English data is built with `scripts/constract_llm/dataset/prepare_english_embedding_data.py` (configs in `config/constract_llm/dataset/prepare_english_embedding_data/`).

Model directories:

| Size | Japanese | English |
| --- | --- | --- |
| 0.5B | `Sentence-ModernBERT-JP-0.5B`, `Sentence-Llama-Bi-JP-0.5B`, `Sentence-Sarashina-Bi-0.5B` | `Sentence-ModernBERT-EN-0.5B`, `Sentence-Llama-Bi-EN-0.5B`, `Sentence-Sarashina-Bi-EN-0.5B`, `Sentence-Mistral-Bi-EN-0.5B`, `Sentence-Qwen2.5-Bi-EN-0.5B`, `Sentence-Qwen2.5-Scratch-Bi-EN-0.5B`, `Sentence-InstructLM-Bi-EN-0.5B` |
| 1B | `Sentence-ModernBERT-JP-1B`, `Sentence-Llama-Bi-JP-1B`, `Sentence-Sarashina-Bi-JP-1B` | `Sentence-ModernBERT-EN-1B`, `Sentence-Llama-Bi-EN-1B`, `Sentence-Sarashina-Bi-EN-1B` |
| 3B | `Sentence-ModernBERT-JP-3B`, `Sentence-Llama-Bi-JP-3B`, `Sentence-Sarashina-Bi-JP-3B` | `Sentence-ModernBERT-EN-3B`, `Sentence-Llama-Bi-EN-3B`, `Sentence-Sarashina-Bi-EN-3B` |

The 1B and 3B directories also have batch-size variants: `pt.json` / `ft.json` keep the same total batch size as 0.5B, and `pt-bs8192.json` / `ft-bs1024.json` (1B) and `pt-bs16384.json` / `ft-bs2048.json` (3B) use the larger total batch size given in the file name.
