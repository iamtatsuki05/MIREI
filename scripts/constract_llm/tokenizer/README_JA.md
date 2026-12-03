# トークナイザー関連スクリプト

[English](README.md) / 日本語

トークナイザーの学習・拡張・マージを行うスクリプトです。どのスクリプトも第1引数に JSON 設定ファイルを取り、設定ファイルの値はコマンドラインで `--key=value` と指定して上書きできます。

3つのスクリプトはいずれもトークナイザーを `output_dir` に保存します。`push_to_hub: true` の場合は、`output_dir` の末尾のディレクトリ名を名前とする Hugging Face Hub リポジトリにもプッシュします（`private: true`（既定値）なら非公開）。同梱の設定例は `push_to_hub: true` になっているので、ローカル保存だけにしたい場合は `--push_to_hub=False` を付けてください。

## `train_tokenizer.py`

`datasets.load_dataset` で（ストリーミングで）読み込んだデータセットから SentencePiece トークナイザーを学習し、SentencePiece 形式と Hugging Face 形式（`LlamaTokenizer`）の両方で保存します。

```bash
uv run python scripts/constract_llm/tokenizer/train_tokenizer.py config/constract_llm/tokenizer/train_tokenizer/config.json
```

テキストはまず `output_dir/spm_input.txt` に、改行を空白に置き換えて1行1サンプルで書き出されます。SentencePiece モデルの保存先は `output_dir/spm_tokenizer.model` です。

| パラメータ | 既定値 | 説明 |
| --- | --- | --- |
| `dataset_name_or_path` | 必須 | Hugging Face データセット名、または `load_dataset` で読めるパス |
| `dataset_config` | `null` | データセットの設定名 |
| `split` | `train` | 読み込む分割 |
| `text_column` | `text` | テキストの列名 |
| `vocab_size` | `30000` | 語彙サイズ |
| `model_type` | `unigram` | SentencePiece のモデルタイプ（`unigram` または `bpe`）。CLI は `wordpiece` も受け付けるが、SentencePiece にはこのタイプがない |
| `special_tokens_config` | `null` | 特殊トークンのリストを書いた JSON ファイル |
| `default_special_tokens` | 後述 | `special_tokens_config` が未指定、またはファイルが存在しない場合に使う |
| `max_train_samples` | `null` | 読み込む最大サンプル数（未指定なら全件） |
| `train_extremely_large_corpus` | `false` | SentencePiece の `train_extremely_large_corpus` |
| `character_coverage` | `1.0` | 文字カバー率（0.0〜1.0） |
| `num_threads` | `1` | 学習スレッド数 |
| `byte_fallback` | `true` | バイトフォールバックを有効にする |
| `split_digits` | `true` | 数字を1桁ずつ分割する |
| `allow_whitespace_only_pieces` | `true` | 空白だけのピースを許可する |
| `remove_extra_whitespaces` | `false` | 入力の余分な空白を除去する |
| `input_sentence_size` | `1000000000` | 学習に使う最大文数 |
| `push_to_hub` | `false` | Hugging Face Hub にプッシュする |
| `private` | `true` | Hub リポジトリを非公開にする |
| `output_dir` | 必須 | 出力先ディレクトリ |

`default_special_tokens` は `['<unk>', '<s>', '</s>', '<pad>', '<mask>', '<CLS>', '<SEP>', '<EOD>', '<MASK>', '\n']` です。特殊トークンのうち `<pad>`、`<s>`、`</s>` は control symbol、それ以外は user-defined symbol として登録され、`<unk>` は登録対象から外されます。

## `add_tokens.py`

既存の Hugging Face トークナイザーに、通常トークンと特殊トークン（`additional_special_tokens`）を追加します。

```bash
uv run python scripts/constract_llm/tokenizer/add_tokens.py config/constract_llm/tokenizer/add_tokens/config/config.json
```

| パラメータ | 既定値 | 説明 |
| --- | --- | --- |
| `tokenizer_name_or_path` | 必須 | Hugging Face のモデル名またはトークナイザーのパス |
| `normal_tokens_config_path` | 必須 | 通常トークンのリストを書いた JSON ファイル |
| `special_tokens_config_path` | 必須 | 特殊トークンのリストを書いた JSON ファイル |
| `push_to_hub` | `false` | Hugging Face Hub にプッシュする |
| `private` | `true` | Hub リポジトリを非公開にする |
| `output_dir` | 必須 | 出力先ディレクトリ |

トークンリストの例は `config/constract_llm/tokenizer/add_tokens/config/normal_tokens.json` と、同じディレクトリの `special_tokens.json` です。

## `merge_spm.py`

ベースのトークナイザーにない追加トークナイザーのピースを、スコアを保ったまま末尾に追加します。どちらのトークナイザーも `AutoTokenizer.from_pretrained(..., use_fast=False)` で読み込むため、SentencePiece ベースの slow トークナイザーである必要があります。マージ結果の保存先は `output_dir/merged.model`（SentencePiece 形式）と `output_dir`（Hugging Face の `LlamaTokenizer` 形式）です。

```bash
uv run python scripts/constract_llm/tokenizer/merge_spm.py config/constract_llm/tokenizer/merge_spm/config.json
```

| パラメータ | 既定値 | 説明 |
| --- | --- | --- |
| `base_tokenizer_name_or_path` | 必須 | ベースのトークナイザー（Hugging Face 名またはパス） |
| `additional_tokenizer_name_or_path` | 必須 | ピースを追加する側のトークナイザー |
| `output_dir` | 必須 | 出力先ディレクトリ |
| `push_to_hub` | `false` | Hugging Face Hub にプッシュする |
| `private` | `true` | Hub リポジトリを非公開にする |
