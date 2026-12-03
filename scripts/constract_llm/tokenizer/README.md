# Tokenizer Scripts

English / [日本語](README_JA.md)

Scripts for training, extending and merging tokenizers. Each script takes a JSON config file as its first argument, and config values can be overridden on the command line as `--key=value`.

All three scripts save the tokenizer to `output_dir`. With `push_to_hub: true` they also push it to a Hugging Face Hub repository named after the last component of `output_dir` (private when `private: true`, the default). The sample configs set `push_to_hub: true`; pass `--push_to_hub=False` to save locally only.

## `train_tokenizer.py`

Trains a SentencePiece tokenizer on a dataset loaded with `datasets.load_dataset` (streaming) and saves it in both SentencePiece and Hugging Face (`LlamaTokenizer`) formats.

```bash
uv run python scripts/constract_llm/tokenizer/train_tokenizer.py config/constract_llm/tokenizer/train_tokenizer/config.json
```

The texts are first written to `output_dir/spm_input.txt`, one example per line with newlines replaced by spaces. The SentencePiece model is saved as `output_dir/spm_tokenizer.model`.

| Parameter | Default | Description |
| --- | --- | --- |
| `dataset_name_or_path` | required | Hugging Face dataset name or a path `load_dataset` can read |
| `dataset_config` | `null` | Dataset config name |
| `split` | `train` | Split to read |
| `text_column` | `text` | Text column |
| `vocab_size` | `30000` | Vocabulary size |
| `model_type` | `unigram` | SentencePiece model type: `unigram` or `bpe`. The CLI also accepts `wordpiece`, but SentencePiece has no such type |
| `special_tokens_config` | `null` | JSON file with a list of special tokens |
| `default_special_tokens` | see below | Used when `special_tokens_config` is not set or the file does not exist |
| `max_train_samples` | `null` | Maximum number of examples to read (all when not set) |
| `train_extremely_large_corpus` | `false` | SentencePiece `train_extremely_large_corpus` |
| `character_coverage` | `1.0` | Character coverage (0.0-1.0) |
| `num_threads` | `1` | Number of training threads |
| `byte_fallback` | `true` | Enable byte fallback |
| `split_digits` | `true` | Split digits into separate pieces |
| `allow_whitespace_only_pieces` | `true` | Allow pieces that contain only whitespace |
| `remove_extra_whitespaces` | `false` | Remove extra whitespace from the input |
| `input_sentence_size` | `1000000000` | Maximum number of sentences used for training |
| `push_to_hub` | `false` | Push to the Hugging Face Hub |
| `private` | `true` | Make the Hub repository private |
| `output_dir` | required | Output directory |

`default_special_tokens` is `['<unk>', '<s>', '</s>', '<pad>', '<mask>', '<CLS>', '<SEP>', '<EOD>', '<MASK>', '\n']`. Of the special tokens, `<pad>`, `<s>` and `</s>` become control symbols, `<unk>` is skipped, and the rest become user-defined symbols.

## `add_tokens.py`

Adds normal tokens and special tokens (as `additional_special_tokens`) to an existing Hugging Face tokenizer.

```bash
uv run python scripts/constract_llm/tokenizer/add_tokens.py config/constract_llm/tokenizer/add_tokens/config/config.json
```

| Parameter | Default | Description |
| --- | --- | --- |
| `tokenizer_name_or_path` | required | Hugging Face model name or tokenizer path |
| `normal_tokens_config_path` | required | JSON file with a list of normal tokens |
| `special_tokens_config_path` | required | JSON file with a list of special tokens |
| `push_to_hub` | `false` | Push to the Hugging Face Hub |
| `private` | `true` | Make the Hub repository private |
| `output_dir` | required | Output directory |

Sample token lists are `config/constract_llm/tokenizer/add_tokens/config/normal_tokens.json` and `special_tokens.json` in the same directory.

## `merge_spm.py`

Appends the pieces of an additional SentencePiece-based tokenizer that are missing from a base tokenizer, keeping their scores. Both tokenizers are loaded with `AutoTokenizer.from_pretrained(..., use_fast=False)`, so they must be slow SentencePiece tokenizers. The merged model is saved as `output_dir/merged.model` and as a Hugging Face `LlamaTokenizer` in `output_dir`.

```bash
uv run python scripts/constract_llm/tokenizer/merge_spm.py config/constract_llm/tokenizer/merge_spm/config.json
```

| Parameter | Default | Description |
| --- | --- | --- |
| `base_tokenizer_name_or_path` | required | Base tokenizer (Hugging Face name or path) |
| `additional_tokenizer_name_or_path` | required | Tokenizer whose pieces are added |
| `output_dir` | required | Output directory |
| `push_to_hub` | `false` | Push to the Hugging Face Hub |
| `private` | `true` | Make the Hub repository private |
