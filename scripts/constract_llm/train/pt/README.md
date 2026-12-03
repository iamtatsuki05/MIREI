# Pre-training Scripts

English / [日本語](README_JA.md)

Language-model pre-training scripts, based on the Hugging Face Transformers examples. Each takes a config file; keys are parsed into `ModelArguments`, `DataTrainingArguments`, and `TrainingArguments`.

| Script | Objective | Arguments |
| --- | --- | --- |
| `run_mlm.py` | Masked Language Modeling | `src/mirei/constract_llm/train/language_model/mlm/data_class/` |
| `run_clm.py` | Causal Language Modeling | `src/mirei/constract_llm/train/language_model/clm/data_class/` |
| `run_mntp.py` | Masked Next Token Prediction | `src/mirei/constract_llm/train/language_model/mntp/data_class/` |

## Usage

```bash
# MLM (ModernBERT)
uv run python scripts/constract_llm/train/pt/run_mlm.py config/constract_llm/train/pt/ModernBERT-JP-0.5B/stage1.json

# CLM (Llama, Mistral, Qwen2.5)
uv run python scripts/constract_llm/train/pt/run_clm.py config/constract_llm/train/pt/Llama-JP-0.5B/stage1.json

# Multi-GPU
uv run torchrun --standalone --nnodes 1 --nproc-per-node $NUM_GPU \
  scripts/constract_llm/train/pt/run_clm.py config/constract_llm/train/pt/Llama-JP-0.5B/stage1.json
```

`run_mntp.py` takes the same form. The repository has no MNTP config.

## `run_mlm.py` / `run_clm.py`

Common data options:

- Input: a Hub dataset (`dataset_name`, `dataset_config_name`), local files (`train_file`, `validation_file`), or pre-tokenized data (`tokenized_dataset_path` for a `save_to_disk` DatasetDict, or `tokenized_{train,validation,test}_files` for Arrow shard globs).
- `streaming`, `max_seq_length`, `max_train_samples`, `max_eval_samples`, `validation_split_percentage`.
- `universal_checkpoint_resume`: resume once from a DeepSpeed Universal Checkpoint. See [`../README.md`](../README.md#resuming-on-a-different-number-of-gpus).

Evaluation reports loss and perplexity; accuracy is added only when `prediction_loss_only` is `false` (every bundled config sets it to `true`). Training resumes from the last checkpoint in `output_dir` unless `overwrite_output_dir` is set.

MLM-specific options: `mlm_probability` (0.3 in the ModernBERT configs) and `line_by_line`. CLM-specific option: `keep_linebreaks`.

## `run_mntp.py`

Trains a decoder with an MLM-style collator. The model is loaded with `AutoModelForCausalLM`, so its `config.json` must map `AutoModelForCausalLM` to an MNTP class through `auto_map` (for example, `LlamaBiForMNTP` saved by [`model/save_custom_model.py`](../../model/README.md) with `task_type: mntp`).

Options in `CustomArguments`:

- `mask_token_type` (default `blank`): mask token used when the tokenizer has none. `blank` uses `_`, `eos` uses the EOS token, `mask` adds `<mask>`.
- `data_collator_type` (default `default`): `default` or `all_mask`.
- `lora` (default `False`), `lora_r` (default `8`; `lora_alpha` is `2 * lora_r`), `lora_dropout` (default `0.05`).
- `stop_after_n_steps` (default `100000000`): stop training after this many steps.

## Sequence packing

`run_mlm.py` and `run_clm.py` share the packing options implemented in `src/mirei/constract_llm/train/language_model/packing.py`. Packing keeps document boundaries, so attention never crosses a document: results match per-document training, and GPU utilisation goes up for short documents.

| Parameter | Default | Description |
|---|---|---|
| `packing` | `false` | Pack several documents into one row (`trl.data_utils.pack_dataset`). MLM requires `line_by_line: true`. |
| `packing_strategy` | `bfd` | `bfd` keeps documents whole (best-fit decreasing; documents longer than the row are truncated). `wrapped` concatenates and chunks like `group_texts`, with no boundaries. |
| `packing_seq_length` | `max_seq_length` | Row length in tokens. |
| `packing_encoder_mode` (MLM) | `auto` | `unpad`: rows are split back into documents and ModernBERT re-packs them with `cu_seqlens` (true packing with `flash_attention_2`). `mask`: 3D block-diagonal attention mask and per-document `position_ids` for BERT-style encoders. `auto` picks `unpad` for ModernBERT and `mask` otherwise. |
| `packing_mask_document_starts` (CLM) | `true` | Exclude the first token of every document from the causal LM loss. |

Decoders receive per-document `position_ids` and the FlashAttention varlen kwargs (`cu_seq_lens_q/k`, `max_length_q/k`), and no `attention_mask`. `flash_attention_2` uses the varlen kwargs directly. `sdpa` / `eager` rely on transformers (>= 4.53, torch >= 2.6) building the block-diagonal mask from the `position_ids` restarts, which requires `use_cache=false`; the script sets it, and it stays in the saved `config.json`, so re-enable it for generation. Older libraries are rejected at start-up instead of silently training without boundaries. `wrapped` does no boundary handling.

With packing, a batch counts packed rows, so a micro-batch holds about `per_device_train_batch_size x packing_seq_length` tokens. `packing_seq_length` must not exceed `max_seq_length`, and MLM packing cannot be combined with `pad_to_max_length`.

## Configs

All configs are under `config/constract_llm/train/pt/` and use `ds_config/ds_zero2.json`.

| Directory | Script |
| --- | --- |
| `ModernBERT-{JP,EN}-{0.5B,1B,3B}/` | `run_mlm.py` |
| `Llama-{JP,EN}-{0.5B,1B,3B}/` | `run_clm.py` |
| `Mistral-EN-0.5B/` | `run_clm.py` |
| `Qwen2.5-Scratch-EN-0.5B/` | `run_clm.py` |

Each directory has `stage1.json` and `stage2.json`; stage 2 starts from the stage-1 model. The 1B and 3B directories also have batch-size variants: `stage1.json` / `stage2.json` keep the same total batch size as 0.5B, and `stage1-bs8192.json` / `stage2-bs1024.json` (1B) and `stage1-bs16384.json` / `stage2-bs2048.json` (3B) use the larger total batch size given in the file name.
