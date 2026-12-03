# Dataset Preprocessing Script

English / [日本語](README_JA.md)

`preprocess.py` normalizes text fields with NFKC Unicode normalization and collapses runs of whitespace into a single space. Non-string values are left unchanged.

## Usage

```bash
uv run python scripts/constract_llm/dataset/preprocess/preprocess.py config/constract_llm/dataset/preprocess/config.json
```

Config values can be overridden on the command line:

```bash
uv run python scripts/constract_llm/dataset/preprocess/preprocess.py config/constract_llm/dataset/preprocess/config.json --text_fields='["text"]'
```

The input is a local JSON file or a Hugging Face dataset name. For a Hugging Face dataset, only the `train` split (or the first split if there is no `train`) is read. The result is saved as `output_dir/preprocessed.json`.

## Configuration

Example: `config/constract_llm/dataset/preprocess/config.json`

```json
{
  "input_name_or_path": "imdb",
  "output_dir": "data/misc/json",
  "text_fields": ["text", "label"]
}
```

| Parameter | Default | Description |
| --- | --- | --- |
| `input_name_or_path` | required | Local JSON file or Hugging Face dataset name |
| `output_dir` | required | Output directory |
| `text_fields` | `None` | Fields to normalize. When omitted, every string field is normalized |
