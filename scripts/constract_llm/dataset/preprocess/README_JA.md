# データセット前処理スクリプト

[English](README.md) / 日本語

`preprocess.py` は、テキストフィールドに Unicode の NFKC 正規化を適用し、連続する空白を半角スペース1つにまとめます。文字列以外の値は変更しません。

## 使い方

```bash
uv run python scripts/constract_llm/dataset/preprocess/preprocess.py config/constract_llm/dataset/preprocess/config.json
```

設定ファイルの値はコマンドライン引数で上書きできます。

```bash
uv run python scripts/constract_llm/dataset/preprocess/preprocess.py config/constract_llm/dataset/preprocess/config.json --text_fields='["text"]'
```

入力はローカルの JSON ファイルまたは Hugging Face データセット名で、Hugging Face データセットの場合は `train` 分割（`train` がなければ最初の分割）だけを読み込みます。結果の保存先は `output_dir/preprocessed.json` です。

## 設定ファイル

設定例: `config/constract_llm/dataset/preprocess/config.json`

```json
{
  "input_name_or_path": "imdb",
  "output_dir": "data/misc/json",
  "text_fields": ["text", "label"]
}
```

| パラメータ | 既定値 | 説明 |
| --- | --- | --- |
| `input_name_or_path` | 必須 | ローカルの JSON ファイルまたは Hugging Face データセット名 |
| `output_dir` | 必須 | 出力先ディレクトリ |
| `text_fields` | `None` | 正規化するフィールド。指定しない場合は文字列のフィールドをすべて正規化する |
