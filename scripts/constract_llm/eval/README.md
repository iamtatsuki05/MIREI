# Evaluation Scripts

English / [日本語](README_JA.md)

Evaluation scripts for pre-trained language models and sentence embedding models. Most Python scripts take a config file and accept `--key=value` overrides. `analysis/aggregate_results.py` and `compute_pairwise_cka.py` take command-line arguments only, and `isotropic/eval.py` needs a subcommand first.

| Directory | Script | Purpose | Configs (`config/constract_llm/eval/`) |
| --- | --- | --- | --- |
| `pt/` | `run_glue.py` | Fine-tune and evaluate on GLUE/JGLUE classification and regression | `pt/glue/<model>/<task>.json` |
| `pt/` | `run_qa.py` | Fine-tune and evaluate on extractive QA (SQuAD/JSQuAD) | `pt/qa/<model>/{squad,jsquad}.json` |
| `pt/` | `run_csqa.py` | Fine-tune and evaluate on five-way multiple choice (CommonsenseQA/JCommonsenseQA) | `pt/qa/<model>/{csqa,jcsqa}.json` |
| `ft/` | `run_jmteb.sh` | JMTEB commands for sentence embedding models | – |
| `embedding/` | `run_mteb.py` | MTEB evaluation | `ft/mteb/<model>/` |
| `embedding/` | `bench_sbert.py` | Embedding speed and GPU usage benchmark | `ft/bench_sbert/<model>/` |
| [`isotropic/`](isotropic/README.md) | `eval.py` | Alignment and uniformity | `pt/isotropic/<model>/`, `ft/isotropic/<model>/` |
| [`analysis/`](analysis/README.md) | `run_geometry_analysis.py` and others | Attention and embedding geometry analysis | `analysis/example.json` |

## `pt/`: downstream fine-tuning of pre-trained models

```bash
uv run python scripts/constract_llm/eval/pt/run_glue.py config/constract_llm/eval/pt/glue/Llama-JP-0.5B-PT-stage2/jsts.json
uv run python scripts/constract_llm/eval/pt/run_qa.py config/constract_llm/eval/pt/qa/Llama-JP-0.5B-PT-stage2/jsquad.json
uv run python scripts/constract_llm/eval/pt/run_csqa.py config/constract_llm/eval/pt/qa/Llama-JP-0.5B-PT-stage2/jcsqa.json
```

- `run_glue.py`: `task_name` is one of `cola`, `mnli`, `mrpc`, `qnli`, `qqp`, `rte`, `sst2`, `stsb`, `wnli`, `JSTS`, `JNLI`, `JCoLA`. GLUE tasks load `nyu-mll/glue` and JGLUE tasks load `shunk031/JGLUE` unless `dataset_name` is given. Without `task_name`, it reads `dataset_name` or local `train_file` / `validation_file`.
- `run_qa.py`: loads `AutoModelForQuestionAnswering` and stops if the backbone weights are not loaded (only the QA head may be newly initialised).
- `run_csqa.py`: scores each (question, choice) pair with a one-logit sequence classification head and trains with softmax cross-entropy over the five choices. This also works for decoders, which have no `AutoModelForMultipleChoice`.

Model arguments are defined in `src/mirei/constract_llm/eval/jglue/data_class/`.

## `ft/run_jmteb.sh`

Clones [JMTEB](https://github.com/sbintuitions/JMTEB), installs it with Poetry and flash-attn, and evaluates `Sentence-Sarashina-Bi-0.5B`, `Sentence-ModernBERT-JP-0.5B`, and `Sentence-Llama-Bi-JP-0.5B` at `max_seq_length` 2048 and 512. Model names and settings are written in the script; edit it to evaluate other models. JMTEB is cloned into the current directory, so run the script from a scratch directory.

```bash
bash scripts/constract_llm/eval/ft/run_jmteb.sh
```

## `embedding/run_mteb.py`

```bash
uv run python scripts/constract_llm/eval/embedding/run_mteb.py config/constract_llm/eval/ft/mteb/Sentence-Llama-Bi-EN-0.5B/subset.json
```

Runs `mteb.evaluate` on the tasks in `tasks` (`languages` defaults to `["eng"]`). Each model directory has `subset.json` (5 tasks) and `full.json` (37 tasks); `full_chunks/` splits the full run into task groups. With `use_mteb_get_model: true`, the model is loaded with `mteb.get_model` instead of `SentenceTransformer`. Outputs in `output_dir`: `task_summary.json`, `result_summary.json`, `cache/`, and `predictions/`.

## `embedding/bench_sbert.py`

```bash
uv run python scripts/constract_llm/eval/embedding/bench_sbert.py config/constract_llm/eval/ft/bench_sbert/Sentence-Llama-Bi-JP-0.5B/default.json
```

Encodes texts from a dataset for every combination of `batch_sizes` and `seq_lengths`, and records time per text, throughput, and GPU usage. Outputs in `output_dir`: `benchmark_results.json`, `benchmark_results.csv`, and plots such as `avg_time_per_text_ms.png` and `throughput_texts_per_sec.png`.
