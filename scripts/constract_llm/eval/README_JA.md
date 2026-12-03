# 評価スクリプト

[English](README.md) / 日本語

事前学習済み言語モデルと文埋め込みモデルの評価スクリプトです。Python スクリプトの多くは設定ファイルを受け取り、`--key=value` で値を上書きできます。`analysis/aggregate_results.py` と `compute_pairwise_cka.py` はコマンドライン引数だけを取り、`isotropic/eval.py` は先にサブコマンドが必要です。

| ディレクトリ | スクリプト | 内容 | 設定（`config/constract_llm/eval/`） |
| --- | --- | --- | --- |
| `pt/` | `run_glue.py` | GLUE/JGLUE の分類・回帰タスクで FT して評価 | `pt/glue/<model>/<task>.json` |
| `pt/` | `run_qa.py` | 抽出型 QA（SQuAD/JSQuAD）で FT して評価 | `pt/qa/<model>/{squad,jsquad}.json` |
| `pt/` | `run_csqa.py` | 5 択の多肢選択（CommonsenseQA/JCommonsenseQA）で FT して評価 | `pt/qa/<model>/{csqa,jcsqa}.json` |
| `ft/` | `run_jmteb.sh` | 文埋め込みモデルの JMTEB 実行コマンド | – |
| `embedding/` | `run_mteb.py` | MTEB 評価 | `ft/mteb/<model>/` |
| `embedding/` | `bench_sbert.py` | 埋め込みの速度と GPU 使用量のベンチマーク | `ft/bench_sbert/<model>/` |
| [`isotropic/`](isotropic/README_JA.md) | `eval.py` | アライメントとユニフォーミティ | `pt/isotropic/<model>/`、`ft/isotropic/<model>/` |
| [`analysis/`](analysis/README_JA.md) | `run_geometry_analysis.py` ほか | attention と埋め込み幾何の解析 | `analysis/example.json` |

## `pt/`: 事前学習モデルの下流タスク FT

```bash
uv run python scripts/constract_llm/eval/pt/run_glue.py config/constract_llm/eval/pt/glue/Llama-JP-0.5B-PT-stage2/jsts.json
uv run python scripts/constract_llm/eval/pt/run_qa.py config/constract_llm/eval/pt/qa/Llama-JP-0.5B-PT-stage2/jsquad.json
uv run python scripts/constract_llm/eval/pt/run_csqa.py config/constract_llm/eval/pt/qa/Llama-JP-0.5B-PT-stage2/jcsqa.json
```

- `run_glue.py`: `task_name` には `cola`、`mnli`、`mrpc`、`qnli`、`qqp`、`rte`、`sst2`、`stsb`、`wnli`、`JSTS`、`JNLI`、`JCoLA` を指定します。`dataset_name` を指定しなければ、GLUE は `nyu-mll/glue`、JGLUE は `shunk031/JGLUE` を読み込みます。`task_name` がない場合は `dataset_name` かローカルの `train_file` / `validation_file` を使います。
- `run_qa.py`: `AutoModelForQuestionAnswering` で読み込み、バックボーンの重みが読み込まれなかった場合は停止します（新規初期化してよいのは QA ヘッドだけです）。
- `run_csqa.py`: （質問, 選択肢）の各ペアを 1 出力の系列分類ヘッドでスコア化し、5 つの選択肢に対する softmax 交差エントロピーで学習します。`AutoModelForMultipleChoice` がないデコーダでも使えます。

モデル引数は `src/mirei/constract_llm/eval/jglue/data_class/` で定義しています。

## `ft/run_jmteb.sh`

[JMTEB](https://github.com/sbintuitions/JMTEB) を clone して Poetry と flash-attn でインストールし、`Sentence-Sarashina-Bi-0.5B`、`Sentence-ModernBERT-JP-0.5B`、`Sentence-Llama-Bi-JP-0.5B` を `max_seq_length` 2048 と 512 で評価します。モデル名や設定はスクリプトに直接書かれているので、別のモデルを評価するときはスクリプトを編集してください。JMTEB は実行時のカレントディレクトリに clone されるので、作業用のディレクトリで実行してください。

```bash
bash scripts/constract_llm/eval/ft/run_jmteb.sh
```

## `embedding/run_mteb.py`

```bash
uv run python scripts/constract_llm/eval/embedding/run_mteb.py config/constract_llm/eval/ft/mteb/Sentence-Llama-Bi-EN-0.5B/subset.json
```

`tasks` に指定したタスクで `mteb.evaluate` を実行します（`languages` の既定は `["eng"]`）。各モデルのディレクトリには `subset.json`（5 タスク）と `full.json`（37 タスク）があり、`full_chunks/` は全タスクをタスク群ごとに分割した設定です。`use_mteb_get_model: true` にすると、`SentenceTransformer` ではなく `mteb.get_model` でモデルを読み込みます。`output_dir` には `task_summary.json`、`result_summary.json`、`cache/`、`predictions/` を出力します。

## `embedding/bench_sbert.py`

```bash
uv run python scripts/constract_llm/eval/embedding/bench_sbert.py config/constract_llm/eval/ft/bench_sbert/Sentence-Llama-Bi-JP-0.5B/default.json
```

データセットのテキストを `batch_sizes` と `seq_lengths` のすべての組み合わせでエンコードし、1 テキストあたりの時間、スループット、GPU 使用量を記録します。`output_dir` には `benchmark_results.json`、`benchmark_results.csv`、`avg_time_per_text_ms.png` や `throughput_texts_per_sec.png` などのグラフを出力します。
