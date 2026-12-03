# Alignment and Uniformity Evaluation

English / [日本語](README_JA.md)

`eval.py` loads a model with [SentenceTransformer](https://www.sbert.net/) and computes two metrics on L2-normalised embeddings:

- **Alignment**: mean squared L2 distance between positive pairs (lower means positives are closer).
- **Uniformity**: `log(mean(exp(-2 * squared distance)))` over all sentence pairs (lower means more uniform on the hypersphere).

## Usage

```bash
# Both metrics
uv run python scripts/constract_llm/eval/isotropic/eval.py main --config_file_path=config/constract_llm/eval/ft/isotropic/example.json

# Alignment only
uv run python scripts/constract_llm/eval/isotropic/eval.py alignment --config_file_path=config/constract_llm/eval/ft/isotropic/example.json

# Uniformity only
uv run python scripts/constract_llm/eval/isotropic/eval.py uniformity --config_file_path=config/constract_llm/eval/ft/isotropic/example.json

# Override config values
uv run python scripts/constract_llm/eval/isotropic/eval.py main \
  --config_file_path=config/constract_llm/eval/ft/isotropic/example.json \
  --model_name_or_path=cl-nagoya/ruri-v3-30m --output_dir=output/
```

Configs for each model are in `config/constract_llm/eval/ft/isotropic/<model>/` (sentence embedding models) and `config/constract_llm/eval/pt/isotropic/<model>/` (pre-trained models).

## Data

- Positive pairs: the first two positive passages of each query in MIRACL (`miracl_name`, `miracl_lang`, `miracl_split`). If `positive_pair_dataset_name` is set, pairs are read from that dataset instead (`positive_pair_dataset_config_name`, `positive_pair_dataset_split`, `positive_pair_sentence1_column`, `positive_pair_sentence2_column`).
- Random pairs: texts from Wikipedia (`wiki_name`, `wiki_lang`) shuffled with seed 42. Uniformity is computed over both sides of the random pairs (`2 * num_examples` texts).

## Config

Defined in `src/mirei/constract_llm/eval/sentence_model/config.py`. Example (`config/constract_llm/eval/ft/isotropic/example.json`):

```json
{
  "model_name_or_path": "cl-nagoya/ruri-v3-30m",
  "output_dir": "data/outputs/eval/isotropic",
  "num_examples": 100,
  "dtype": "bfloat16",
  "attn_implementation": "flash_attention_2",
  "seed": 42,
  "miracl_name": "miracl/miracl",
  "miracl_lang": "ja",
  "wiki_name": "wikimedia/wikipedia",
  "wiki_lang": "20231101.ja"
}
```

| Key | Default | Notes |
| --- | --- | --- |
| `model_name_or_path` | required | Loaded with `trust_remote_code=True`. |
| `output_dir` | `results` | |
| `num_examples` | `None` (all pairs) | Number of positive and random pairs. |
| `batch_size` | `32` | Encoding batch size. |
| `seed` | `42` | |
| `miracl_name` / `miracl_lang` / `miracl_split` | `miracl/miracl` / `ja` / `dev` | |
| `wiki_name` / `wiki_lang` | `wikimedia/wikipedia` / `20231101.ja` | |
| `positive_pair_dataset_name` / `positive_pair_dataset_config_name` | `None` / `None` | See [Data](#data). |
| `positive_pair_dataset_split` | `dev` | |
| `positive_pair_sentence1_column` / `positive_pair_sentence2_column` | `anchor` / `positive` | |
| `dtype` / `attn_implementation` | `None` / `None` | Leave both unset, or set `bfloat16` with `flash_attention_2` or `sdpa`. Other values raise an error. |

When both `dtype` and `attn_implementation` are set, the script checks that the loaded model reports them. If the model supports 8192 positions, `max_seq_length` is set to 8192; otherwise the model's own length is used.

## Output

Results are saved to `<output_dir>/alignment_and_uniformity/<model_name_or_path>/`, with `/` in the model name replaced by `_`:

- `main` → `result.json` (both metrics)
- `alignment` → `alignment.json`
- `uniformity` → `uniformity.json`

Each file also stores the resolved config, the model name, the number of pairs used, and a timestamp, so plots can be rebuilt from the JSON alone.

Example (`result.json`):

```json
{
  "model_name_or_path": "cl-nagoya/ruri-v3-30m",
  "config": { "...": "resolved CLIConfig fields" },
  "n_positive_pairs": 100,
  "n_random_pairs": 100,
  "meta": { "timestamp": 1752969600, "source": "isotropic_eval" },
  "alignment": 0.1234,
  "alignment_sq_distances": [0.1, 0.15, "..."],
  "uniformity": -1.2345,
  "uniformity_sq_distance_histogram": { "counts": [2, 10, "..."], "bin_edges": [0.0, 0.04, "..."] }
}
```

`alignment_sq_distances` holds the squared L2 distance of each positive pair. `uniformity_sq_distance_histogram` is a 100-bin histogram of the squared distances over all ordered off-diagonal pairs (each unordered pair is counted twice).
