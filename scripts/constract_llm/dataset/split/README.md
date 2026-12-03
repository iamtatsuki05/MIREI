# Dataset Splitting Script

English / [日本語](README_JA.md)

`split.py` splits a dataset into train, validation and test sets.

## Usage

```bash
uv run python scripts/constract_llm/dataset/split/split.py config/constract_llm/dataset/split/config.json
```

Config values can be overridden on the command line:

```bash
uv run python scripts/constract_llm/dataset/split/split.py config/constract_llm/dataset/split/config.json --test_size=0.2 --val_size=0.1
```

The input is a local JSON file or a Hugging Face dataset name. For a Hugging Face dataset, only the `train` split (or the first split if there is no `train`) is read.

Output files in `output_dir` are `train.json`, `test.json` and, when `val_size` is set, `validation.json`.

- A float size is a ratio (between 0 and 1, exclusive); an int size is a number of examples.
- `random` shuffles with `random_seed` before splitting. `sequential` keeps the input order.
- With `stratify_key`, records are grouped by that key and each group is split in the same proportions. Leftover examples from rounding go to the test set.

## Configuration

Example: `config/constract_llm/dataset/split/config.json`

```json
{
  "dataset_name_or_path": "imdb",
  "output_dir": "data/misc/json",
  "test_size": 0.1,
  "val_size": 0.1,
  "split_mode": "random",
  "random_seed": 42,
  "stratify_key": "label"
}
```

| Parameter | Default | Description |
| --- | --- | --- |
| `dataset_name_or_path` | required | Local JSON file or Hugging Face dataset name |
| `output_dir` | required | Output directory |
| `test_size` | `0.2` | Test set ratio (float) or size (int) |
| `val_size` | `null` | Validation set ratio (float) or size (int). No validation set when not set |
| `split_mode` | `random` | `random` or `sequential` |
| `random_seed` | `42` | Random seed |
| `stratify_key` | `null` | Key for stratified splitting |
