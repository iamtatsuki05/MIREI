# Training Scripts

English / [日本語](README_JA.md)

Scripts for language-model pre-training and Sentence Transformer training.

## Directories

- [`pt/`](pt/README.md) – Pre-training.
  - `run_mlm.py` – Masked Language Modeling (encoders such as ModernBERT).
  - `run_clm.py` – Causal Language Modeling (decoders such as Llama, Mistral, Qwen2.5).
  - `run_mntp.py` – Masked Next Token Prediction for bidirectional decoders, with optional LoRA.
- [`ft/`](ft/README.md) – Sentence Transformer training.
  - `run_st.py` – Contrastive training with `CachedMultipleNegativesRankingLoss`.
- `tools/`
  - `convert_zero_checkpoint_to_universal.py` – Converts a DeepSpeed ZeRO-1/2 checkpoint to a Universal Checkpoint.

## Running

The launchers in `pt/` and `ft/` take a config file (JSON/YAML/TOML); `--key=value` overrides individual keys.

```bash
uv run python scripts/constract_llm/train/pt/run_mlm.py config/constract_llm/train/pt/ModernBERT-JP-0.5B/stage1.json
```

For multi-GPU runs, use `torchrun`:

```bash
uv run torchrun --standalone --nnodes 1 --nproc-per-node $NUM_GPU \
  scripts/constract_llm/train/pt/run_mlm.py config/constract_llm/train/pt/ModernBERT-JP-0.5B/stage1.json
```

## Configs

- `config/constract_llm/train/pt/<model>/stage{1,2}.json` – Pre-training. See [`pt/README.md`](pt/README.md).
- `config/constract_llm/train/ft/<model>/{pt,ft}.json` – WSL and FT stages. See [`ft/README.md`](ft/README.md).
- `config/constract_llm/train/ds_config/` – DeepSpeed configs (`ds_zero2.json`, `ds_zero2_cpu_offload.json`, `ds_zero2_tp.json`, `ds_zero3.json`, `ds_zero3_cpu_offload.json`).

## Resuming on a different number of GPUs

DeepSpeed cannot resume a ZeRO-1/2 checkpoint with a different world size. `run_mlm.py` and `run_clm.py` support resuming through a Universal Checkpoint instead:

1. Copy the checkpoint and convert it on a CPU node. `--inject_missing_state` is required for HF Trainer checkpoints.

   ```bash
   cp -r /path/to/checkpoint-N /path/to/checkpoint-N-uni
   uv run python scripts/constract_llm/train/tools/convert_zero_checkpoint_to_universal.py \
     --input_folder  /path/to/checkpoint-N-uni/global_stepN \
     --output_folder /path/to/checkpoint-N-uni/global_stepN_universal \
     --inject_missing_state --num_extract_workers 2 --num_merge_workers 1
   ```

2. Resume once with `universal_checkpoint_resume: true` and `resume_from_checkpoint` pointing at `checkpoint-N-uni`. Change `gradient_accumulation_steps` so the global batch size stays the same.
3. Remove `universal_checkpoint_resume` before the next restart. Checkpoints saved after the resume are regular ZeRO checkpoints, and leaving the flag on makes the next resume fail.

The converter wraps `deepspeed.checkpoint.ds_to_universal` and patches it to handle the `schedule_free_radam` optimizer state (`z`/`exp_avg_sq`). Its own options are `--state-keys` (default: detected from the first shard) and `--allow-untested-deepspeed` (it is tested with DeepSpeed 0.17.x). Other arguments are passed through to `ds_to_universal`.
