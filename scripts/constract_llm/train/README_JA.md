# 学習スクリプト

[English](README.md) / 日本語

言語モデルの事前学習と、Sentence Transformer の学習を行うスクリプトです。

## ディレクトリ

- [`pt/`](pt/README_JA.md) – 事前学習。
  - `run_mlm.py` – Masked Language Modeling（ModernBERT などのエンコーダ向け）。
  - `run_clm.py` – Causal Language Modeling（Llama、Mistral、Qwen2.5 などのデコーダ向け）。
  - `run_mntp.py` – 双方向化したデコーダ向けの Masked Next Token Prediction。LoRA にも対応。
- [`ft/`](ft/README_JA.md) – Sentence Transformer の学習。
  - `run_st.py` – `CachedMultipleNegativesRankingLoss` による対照学習。
- `tools/`
  - `convert_zero_checkpoint_to_universal.py` – DeepSpeed ZeRO-1/2 のチェックポイントを Universal Checkpoint に変換。

## 実行方法

`pt/` と `ft/` のスクリプトは設定ファイル（JSON/YAML/TOML）を受け取り、`--key=value` で個別に上書きできます。

```bash
uv run python scripts/constract_llm/train/pt/run_mlm.py config/constract_llm/train/pt/ModernBERT-JP-0.5B/stage1.json
```

マルチ GPU では `torchrun` を使います。

```bash
uv run torchrun --standalone --nnodes 1 --nproc-per-node $NUM_GPU \
  scripts/constract_llm/train/pt/run_mlm.py config/constract_llm/train/pt/ModernBERT-JP-0.5B/stage1.json
```

## 設定ファイル

- `config/constract_llm/train/pt/<model>/stage{1,2}.json` – 事前学習。詳細は [`pt/README_JA.md`](pt/README_JA.md)。
- `config/constract_llm/train/ft/<model>/{pt,ft}.json` – WSL 段と FT 段。詳細は [`ft/README_JA.md`](ft/README_JA.md)。
- `config/constract_llm/train/ds_config/` – DeepSpeed 設定（`ds_zero2.json`、`ds_zero2_cpu_offload.json`、`ds_zero2_tp.json`、`ds_zero3.json`、`ds_zero3_cpu_offload.json`）。

## GPU 数を変えて再開する

DeepSpeed は ZeRO-1/2 のチェックポイントを異なる GPU 数では再開できません。`run_mlm.py` と `run_clm.py` は Universal Checkpoint 経由の再開に対応しています。

1. チェックポイントをコピーし、CPU ノードで変換します。HF Trainer のチェックポイントでは `--inject_missing_state` が必要です。

   ```bash
   cp -r /path/to/checkpoint-N /path/to/checkpoint-N-uni
   uv run python scripts/constract_llm/train/tools/convert_zero_checkpoint_to_universal.py \
     --input_folder  /path/to/checkpoint-N-uni/global_stepN \
     --output_folder /path/to/checkpoint-N-uni/global_stepN_universal \
     --inject_missing_state --num_extract_workers 2 --num_merge_workers 1
   ```

2. `universal_checkpoint_resume: true` を設定し、`resume_from_checkpoint` に `checkpoint-N-uni` を指定して 1 回だけ再開します。グローバルバッチサイズが変わらないように `gradient_accumulation_steps` を調整してください。
3. 次に再開する前に `universal_checkpoint_resume` を外します。再開後に保存されたチェックポイントは通常の ZeRO 形式なので、フラグを残すと次の再開が失敗します。

変換スクリプトは `deepspeed.checkpoint.ds_to_universal` のラッパーで、`schedule_free_radam` のオプティマイザ状態（`z`/`exp_avg_sq`）を扱えるようにパッチを当てています。独自のオプションは `--state-keys`（既定では最初のシャードから自動検出）と `--allow-untested-deepspeed`（動作確認は DeepSpeed 0.17.x）です。それ以外の引数は `ds_to_universal` にそのまま渡します。
