# データセットクレンジングスクリプト

[English](README.md) / 日本語

`cleanse.py` は、ローカルの JSON ファイルまたは Hugging Face データセットから重複レコードや不要なレコードを除去します。

## 使い方

```bash
uv run python scripts/constract_llm/dataset/cleanse/cleanse.py config/constract_llm/dataset/cleanse/config.json
```

設定ファイルの値はコマンドライン引数で上書きできます。

```bash
uv run python scripts/constract_llm/dataset/cleanse/cleanse.py config/constract_llm/dataset/cleanse/config.json --do_deduplicate=False
```

## 処理内容

各分割に対して次の順で処理します。

1. 先頭の `max_use_samples` 件だけを残します。
2. `do_deduplicate` が true なら、`text_fields` の値（`text_fields` が未指定なら全フィールド）が前のレコードと一致するレコードを削除します。
3. `do_deduplicate` が true で `text_fields` が指定されていれば、フィールドごとに前のレコードと同じテキストを持つレコードを削除します。`do_rm_duplicated_by_minhash` が true なら、MinHash で検出した類似テキストも削除します。
4. `text_fields` が指定されていれば、各フィールドの前後の空白を除き、空・数字のみ・時刻表記が `rm_time_schedule_threshold` 個以上・URL やメールアドレスを含む、のいずれかに当たる値を `null` にします。レコードを削除するのは、`text_fields` がすべて `null` になった場合だけです。
5. 先頭の `max_save_samples` 件だけを残します。

ローカル JSON を入力した場合は `output_dir/cleansed.json` に、Hugging Face データセットの場合は分割ごとに `output_dir/<split>.json` に保存します。

## 設定ファイル

設定例: `config/constract_llm/dataset/cleanse/config.json`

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

| パラメータ | 既定値 | 説明 |
| --- | --- | --- |
| `input_name_or_path` | 必須 | ローカルの JSON ファイルまたは Hugging Face データセット名 |
| `output_dir` | 必須 | 出力先ディレクトリ |
| `text_fields` | `null` | クレンジング対象のフィールド。未指定なら手順 3 と 4 を行わない |
| `do_deduplicate` | `true` | 重複レコードと重複テキストを削除する（手順 2 と 3） |
| `do_rm_duplicated_by_minhash` | `false` | MinHash で類似テキストも削除する |
| `minhash_threshold` | `0.95` | MinHash の類似度の閾値（0.0〜1.0） |
| `minhash_num_perm` | `128` | MinHash のパーミュテーション数 |
| `num_workers` | `null` | MinHash のワーカープロセス数（未指定なら CPU 数） |
| `do_rm_time_schedule` | `true` | 時刻表記を含むテキストを削除する |
| `rm_time_schedule_threshold` | `3` | 削除の対象とする時刻表記の最小個数 |
| `do_rm_only_numeric` | `true` | 数字のみのテキストを削除する |
| `do_rm_include_url_text` | `true` | URL を含むテキストを削除する |
| `do_rm_include_email_text` | `true` | メールアドレスを含むテキストを削除する |
| `max_use_samples` | `null` | 分割ごとに読み込む最大レコード数 |
| `max_save_samples` | `null` | 分割ごとに保存する最大レコード数 |
