# Dataset Processing Scripts

English / [日本語](README_JA.md)

Scripts that prepare datasets for language model and embedding model training. Each script takes a config file (JSON, YAML, or TOML) as its first argument (`hard_negative_mine.py` needs a subcommand first), and any top-level config key can be overridden on the command line as `--key=value`.

## Pipeline

1. `cleanse/`: remove duplicate records and texts that contain time schedules, only numbers, URLs or email addresses.
2. `preprocess/`: apply NFKC normalization and whitespace collapsing to text fields.
3. `split/`: split into train/validation/test sets.

```bash
uv run python scripts/constract_llm/dataset/cleanse/cleanse.py config/constract_llm/dataset/cleanse/config.json
uv run python scripts/constract_llm/dataset/preprocess/preprocess.py config/constract_llm/dataset/preprocess/config.json
uv run python scripts/constract_llm/dataset/split/split.py config/constract_llm/dataset/split/config.json
```

See [cleanse/README.md](cleanse/README.md), [preprocess/README.md](preprocess/README.md) and [split/README.md](split/README.md) for the parameters of each step.

## Other Scripts

### `prepare_english_embedding_data.py`

Downloads `.jsonl.gz` files from the Hugging Face dataset repository `sentence-transformers/embedding-training-data` and converts them to JSONL for embedding training.

```bash
uv run python scripts/constract_llm/dataset/prepare_english_embedding_data.py config/constract_llm/dataset/prepare_english_embedding_data/wsl.json
uv run python scripts/constract_llm/dataset/prepare_english_embedding_data.py config/constract_llm/dataset/prepare_english_embedding_data/ft.json
```

- `mode: wsl` writes `anchor`/`positive` pairs. `mode: ft` writes `anchor`/`positive`/`negative` triplets; for pair sources with `random_negative: true`, the negative is sampled from the other positives of the same source.
- Every row has a `label` field set to the source label from the config.
- Rows are shuffled with `seed` and written to `train.jsonl` and `validation.jsonl` (`validation_fraction`, default `0.01`). `manifest.json` records the settings and row counts.
- The output directory defaults to `data/processed/english_embedding/<mode>`.
- `max_samples_per_source` caps the rows read from every source and replaces each source's `max_samples`.

### `hard_negative_mine/hard_negative_mine.py`

Mines hard negatives for query/document data with a sparse retriever. Text is tokenized with Sudachi or MeCab (`tokenizer.type`), a BM25 (`bm25s`) or TF-IDF (`tfidf`) model is fit on the documents or loaded from `embedder.embedder_path`, and `num_negatives` negatives per query are saved to `output_dir/hard_negatives_<split>.json` (`hard_negatives_custom.json` for a local JSON input).

```bash
uv run python scripts/constract_llm/dataset/hard_negative_mine/hard_negative_mine.py mine path/to/config.json
uv run python scripts/constract_llm/dataset/hard_negative_mine/hard_negative_mine.py train path/to/config.json
```

The subcommand is required: `mine` mines negatives, `train` only fits and saves the model as `output_dir/<embedder.type>_model`. The repository has no config file for this script; the module docstring contains an example. The docstring also notes that the script is not yet ready for production use.
