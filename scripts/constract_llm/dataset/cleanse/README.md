# Dataset Cleansing Script

English / [日本語](README_JA.md)

`cleanse.py` removes duplicate and unwanted records from a local JSON file or a Hugging Face dataset.

## Usage

```bash
uv run python scripts/constract_llm/dataset/cleanse/cleanse.py config/constract_llm/dataset/cleanse/config.json
```

Config values can be overridden on the command line:

```bash
uv run python scripts/constract_llm/dataset/cleanse/cleanse.py config/constract_llm/dataset/cleanse/config.json --do_deduplicate=False
```

## Processing

Each split is processed in this order:

1. Keep the first `max_use_samples` records.
2. If `do_deduplicate` is true, drop records whose `text_fields` values (all fields when `text_fields` is not set) match an earlier record.
3. If `do_deduplicate` is true and `text_fields` is set, drop records whose text in each field duplicates an earlier one. With `do_rm_duplicated_by_minhash`, near-duplicates found by MinHash are dropped as well.
4. If `text_fields` is set, strip each field and set it to `null` when it is empty, only numeric, contains at least `rm_time_schedule_threshold` time expressions, or contains a URL or email address. A record is dropped only when all of its `text_fields` are `null`.
5. Keep the first `max_save_samples` records.

A local JSON input is saved as `output_dir/cleansed.json`. A Hugging Face dataset is saved per split as `output_dir/<split>.json`.

## Configuration

Example: `config/constract_llm/dataset/cleanse/config.json`

```json
{
  "input_name_or_path": "imdb",
  "output_dir": "data/misc/json",
  "text_fields": ["text"],
  "do_deduplicate": true,
  "do_rm_duplicated_by_minhash": true,
  "minhash_threshold": 0.95,
  "do_rm_time_schedule": true,
  "rm_time_schedule_threshold": 3,
  "do_rm_only_numeric": true,
  "do_rm_include_url_text": true,
  "do_rm_include_email_text": true
}
```

| Parameter | Default | Description |
| --- | --- | --- |
| `input_name_or_path` | required | Local JSON file or Hugging Face dataset name |
| `output_dir` | required | Output directory |
| `text_fields` | `null` | Fields to clean. Steps 3 and 4 are skipped when not set |
| `do_deduplicate` | `true` | Remove duplicate records and duplicate texts (steps 2 and 3) |
| `do_rm_duplicated_by_minhash` | `false` | Also remove near-duplicate texts with MinHash |
| `minhash_threshold` | `0.95` | MinHash similarity threshold (0.0-1.0) |
| `minhash_num_perm` | `128` | Number of MinHash permutations |
| `num_workers` | `null` | Worker processes for MinHash (CPU count when not set) |
| `do_rm_time_schedule` | `true` | Remove texts containing time schedules |
| `rm_time_schedule_threshold` | `3` | Minimum number of time expressions for removal |
| `do_rm_only_numeric` | `true` | Remove texts that are only numeric |
| `do_rm_include_url_text` | `true` | Remove texts containing URLs |
| `do_rm_include_email_text` | `true` | Remove texts containing email addresses |
| `max_use_samples` | `null` | Maximum number of input records per split |
| `max_save_samples` | `null` | Maximum number of saved records per split |
