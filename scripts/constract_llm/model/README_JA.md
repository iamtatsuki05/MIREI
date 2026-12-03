# モデル関連スクリプト

[English](README.md) / 日本語

ランダム初期化したモデルの作成と、双方向カスタムモデルの書き出しを行うスクリプトです。どのスクリプトも第1引数に設定ファイル（JSON/YAML/TOML）を取り（`save_custom_model.py` は設定ファイルなしでも動きます）、設定ファイルの値はコマンドラインで `--key=value` と指定して上書きできます。

同梱の設定例は `push_to_hub: true` になっているので、ローカル保存だけにしたい場合は `--push_to_hub=False` を付けてください。

## `init_model.py`

既存モデルの config から重みをランダムに初期化したモデルを作り（`from_config`）、トークナイザーと一緒に保存します。事前学習済みの重みは読み込みません。

```bash
uv run python scripts/constract_llm/model/init_model.py config/constract_llm/model/init_model/config.json
uv run python scripts/constract_llm/model/init_model.py config/constract_llm/model/init_model/config.json --seed=0 --push_to_hub=False
```

| パラメータ | 既定値 | 説明 |
| --- | --- | --- |
| `model_name_or_path` | 必須 | config の取得元モデル（Hugging Face 名またはパス） |
| `tokenizer_name_or_path` | `null` | モデルと一緒に保存するトークナイザー。未指定なら `model_name_or_path` |
| `revision` | `main` | モデル config のリビジョン |
| `tokenizer_revision` | `null` | トークナイザーのリビジョン。未指定なら `revision` |
| `model_type` | 必須 | `causal`、`masked`、`seq2seq`、`generic` のいずれか（それぞれ `AutoModelForCausalLM`、`AutoModelForMaskedLM`、`AutoModelForSeq2SeqLM`、`AutoModel`） |
| `output_dir` | `null` | 出力先ディレクトリ。未指定なら `<model_name_or_path の末尾>-init` |
| `push_to_hub` | `false` | モデルとトークナイザーを Hugging Face Hub にプッシュする |
| `private` | `true` | Hub リポジトリを非公開にする |
| `seed` | `42` | 乱数シード |
| `repo_id` | `null` | プッシュ先の Hub リポジトリ。未指定なら `output_dir` の末尾のディレクトリ名 |

モデルサイズごとの設定は `config/constract_llm/model/init_model/` にあります（例: `Llama-1B.json`、`ModernBERT-1B.json`、`Qwen2.5-0.5B.json`）。

## `save_custom_model.py`

Llama・Mistral・Qwen2 のチェックポイントを `src/mirei/constract_llm/model/custom/` の双方向モデルクラスで読み込み、`trust_remote_code=True` で読み込める形で保存します。出力先にはモデル、トークナイザー、`modeling_bidirectional_<family>.py` のコピーが置かれ、`config.json` に `auto_map` が追記されます。

```bash
uv run python scripts/constract_llm/model/save_custom_model.py config/constract_llm/model/save_custom_model/llama_bi.json
uv run python scripts/constract_llm/model/save_custom_model.py --model_name_or_path path/to/model --revision=None --custom_model_type llama --task_type mntp --output_dir ./artifacts
```

| パラメータ | 既定値 | 説明 |
| --- | --- | --- |
| `model_name_or_path` | 必須 | 元モデルの Hugging Face 名またはパス |
| `revision` | `main` | Hub のリビジョン。ローカルパスの場合は `null` にする |
| `custom_model_type` | 必須 | `llama`、`mistral`、`qwen2` のいずれか |
| `task_type` | `mntp` | `lm`（`<Family>BiModel`）、`mntp`（`<Family>BiForMNTP`）、`classification`（`<Family>BiForSequenceClassification`）のいずれか |
| `output_dir` | 必須 | 出力先ディレクトリ |
| `push_to_hub` | `false` | 出力先ディレクトリを Hugging Face Hub にアップロードする |
| `repo_id` | `null` | Hub リポジトリ。`push_to_hub` が true の場合は必須 |
| `private` | `true` | Hub リポジトリを非公開にする |

モデルごとの設定は `config/constract_llm/model/save_custom_model/` にあります。
