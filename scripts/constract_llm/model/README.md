# Model Scripts

English / [日本語](README_JA.md)

Scripts that create randomly initialized models and export bidirectional custom models. Each script takes a config file (JSON, YAML, or TOML) as its first argument (`save_custom_model.py` also runs without one), and config values can be overridden on the command line as `--key=value`.

The sample configs set `push_to_hub: true`; pass `--push_to_hub=False` to save locally only.

## `init_model.py`

Builds a model with random weights from the config of an existing model (`from_config`) and saves it together with the tokenizer. No pretrained weights are loaded.

```bash
uv run python scripts/constract_llm/model/init_model.py config/constract_llm/model/init_model/config.json
uv run python scripts/constract_llm/model/init_model.py config/constract_llm/model/init_model/config.json --seed=0 --push_to_hub=False
```

| Parameter | Default | Description |
| --- | --- | --- |
| `model_name_or_path` | required | Model whose config is used (Hugging Face name or path) |
| `tokenizer_name_or_path` | `null` | Tokenizer to save with the model. Defaults to `model_name_or_path` |
| `revision` | `main` | Revision of the model config |
| `tokenizer_revision` | `null` | Revision of the tokenizer. Defaults to `revision` |
| `model_type` | required | `causal`, `masked`, `seq2seq` or `generic` (`AutoModelForCausalLM`, `AutoModelForMaskedLM`, `AutoModelForSeq2SeqLM`, `AutoModel`) |
| `output_dir` | `null` | Output directory. Defaults to `<last component of model_name_or_path>-init` |
| `push_to_hub` | `false` | Push the model and tokenizer to the Hugging Face Hub |
| `private` | `true` | Make the Hub repository private |
| `seed` | `42` | Random seed |
| `repo_id` | `null` | Hub repository. Defaults to the last component of `output_dir` |

Configs for each model size are in `config/constract_llm/model/init_model/` (for example `Llama-1B.json`, `ModernBERT-1B.json`, `Qwen2.5-0.5B.json`).

## `save_custom_model.py`

Loads a Llama, Mistral or Qwen2 checkpoint into the bidirectional model classes under `src/mirei/constract_llm/model/custom/` and saves it so that it can be loaded with `trust_remote_code=True`. The output directory gets the model, the tokenizer, a copy of `modeling_bidirectional_<family>.py`, and an `auto_map` entry in `config.json`.

```bash
uv run python scripts/constract_llm/model/save_custom_model.py config/constract_llm/model/save_custom_model/llama_bi.json
uv run python scripts/constract_llm/model/save_custom_model.py --model_name_or_path path/to/model --revision=None --custom_model_type llama --task_type mntp --output_dir ./artifacts
```

| Parameter | Default | Description |
| --- | --- | --- |
| `model_name_or_path` | required | Hugging Face name or path of the source model |
| `revision` | `main` | Hub revision. Set to `null` for a local path |
| `custom_model_type` | required | `llama`, `mistral` or `qwen2` |
| `task_type` | `mntp` | `lm` (`<Family>BiModel`), `mntp` (`<Family>BiForMNTP`) or `classification` (`<Family>BiForSequenceClassification`) |
| `output_dir` | required | Output directory |
| `push_to_hub` | `false` | Upload the output directory to the Hugging Face Hub |
| `repo_id` | `null` | Hub repository. Required when `push_to_hub` is true |
| `private` | `true` | Make the Hub repository private |

Configs for each model are in `config/constract_llm/model/save_custom_model/`.
