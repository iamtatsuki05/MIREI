# データセット分割スクリプト

[English](README.md) / 日本語

`split.py` は、データセットを訓練・検証・テストセットに分割します。

## 使い方

```bash
uv run python scripts/constract_llm/dataset/split/split.py config/constract_llm/dataset/split/config.json
```

設定ファイルの値はコマンドライン引数で上書きできます。

```bash
uv run python scripts/constract_llm/dataset/split/split.py config/constract_llm/dataset/split/config.json --test_size=0.2 --val_size=0.1
```

入力はローカルの JSON ファイルまたは Hugging Face データセット名で、Hugging Face データセットの場合は `train` 分割（`train` がなければ最初の分割）だけを読み込みます。

`output_dir` には `train.json` と `test.json`、`val_size` を指定した場合は `validation.json` も出力されます。

- サイズを浮動小数点数で指定すると割合（0 と 1 の間、両端を含まない）、整数で指定すると件数として扱います。
- `random` は `random_seed` でシャッフルしてから分割し、`sequential` は入力順のまま分割します。
- `stratify_key` を指定すると、そのキーの値でレコードをグループに分け、グループごとに同じ比率で分割します。端数で余ったレコードはテストセットに入ります。

## 設定ファイル

設定例: `config/constract_llm/dataset/split/config.json`

```json
{
  "dataset_name_or_path": "imdb",
  "output_dir": "data/misc/json",
  "test_size": 0.1,
  "val_size": 0.1,
  "split_mode": "random",
  "random_seed": 42,
  "stratify_key": "label"
}
```

| パラメータ | 既定値 | 説明 |
| --- | --- | --- |
| `dataset_name_or_path` | 必須 | ローカルの JSON ファイルまたは Hugging Face データセット名 |
| `output_dir` | 必須 | 出力先ディレクトリ |
| `test_size` | `0.2` | テストセットの割合（浮動小数点数）または件数（整数） |
| `val_size` | `null` | 検証セットの割合（浮動小数点数）または件数（整数）。未指定なら検証セットを作らない |
| `split_mode` | `random` | `random` または `sequential` |
| `random_seed` | `42` | 乱数シード |
| `stratify_key` | `null` | 層化分割に使うキー |
