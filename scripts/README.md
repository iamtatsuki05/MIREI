# Scripts

English / [日本語](README_JA.md)

Command-line entry points for the project. Most scripts are thin wrappers around `src/mirei`.

## Directories

- [`constract_llm/`](constract_llm/README.md) – Build, train, and evaluate language models and sentence embedding models.
  - [`dataset/`](constract_llm/dataset/README.md) – Cleansing, preprocessing, splitting, hard negative mining, and English embedding data preparation.
  - [`tokenizer/`](constract_llm/tokenizer/README.md) – Train, merge, and extend tokenizers.
  - [`model/`](constract_llm/model/README.md) – Initialise models and save custom (bidirectional) models.
  - [`train/`](constract_llm/train/README.md) – Pre-training (`pt/`), Sentence Transformer training (`ft/`), and checkpoint tools (`tools/`).
  - [`eval/`](constract_llm/eval/README.md) – Downstream fine-tuning evaluation, MTEB/JMTEB, embedding speed benchmark, isotropy, and geometry analysis.

## Running a script

Python scripts use [Google Fire](https://github.com/google/python-fire). Pass a config file (JSON, YAML, or TOML) and override individual keys with `--key=value`:

```bash
uv run python scripts/constract_llm/dataset/cleanse/cleanse.py config/constract_llm/dataset/cleanse/config.json
uv run python scripts/constract_llm/dataset/cleanse/cleanse.py config/constract_llm/dataset/cleanse/config.json --do_deduplicate=False
```

Values passed on the command line take precedence over the file. Exceptions:

- `train/tools/convert_zero_checkpoint_to_universal.py` uses argparse, and `eval/ft/run_jmteb.sh` is a shell script.
- `eval/analysis/aggregate_results.py` and `compute_pairwise_cka.py` take only command-line arguments, no config file.
- `dataset/hard_negative_mine/hard_negative_mine.py` and `eval/isotropic/eval.py` need a subcommand before the config file.
- `model/save_custom_model.py` also runs with command-line arguments only.

## Config files

Configs live under `config/constract_llm/`, mirroring the script layout:

- `dataset/` – `cleanse/`, `preprocess/`, `split/`, `prepare_english_embedding_data/`
- `tokenizer/` – `train_tokenizer/`, `merge_spm/`, `add_tokens/`
- `model/` – `init_model/`, `save_custom_model/`, `settings/`
- `train/` – `pt/` (pre-training), `ft/` (Sentence Transformer training), `ds_config/` (DeepSpeed)
- `eval/` – `pt/` (`glue/`, `qa/`, `isotropic/`), `ft/` (`mteb/`, `isotropic/`, `bench_sbert/`), `analysis/`
