# アライメント・ユニフォーミティ評価

[English](README.md) / 日本語

`eval.py` は [SentenceTransformer](https://www.sbert.net/) でモデルを読み込み、L2 正規化した埋め込みに対して次の 2 指標を計算します。

- **アライメント（Alignment）**: 正例ペア間の二乗 L2 距離の平均。小さいほど正例同士が近いことを表します。
- **ユニフォーミティ（Uniformity）**: 全文ペアに対する `log(mean(exp(-2 * 二乗距離)))`。小さいほど超球面上に一様に分布していることを表します。

## 使い方

```bash
# 両方を計算
uv run python scripts/constract_llm/eval/isotropic/eval.py main --config_file_path=config/constract_llm/eval/ft/isotropic/example.json

# アライメントのみ
uv run python scripts/constract_llm/eval/isotropic/eval.py alignment --config_file_path=config/constract_llm/eval/ft/isotropic/example.json

# ユニフォーミティのみ
uv run python scripts/constract_llm/eval/isotropic/eval.py uniformity --config_file_path=config/constract_llm/eval/ft/isotropic/example.json

# 設定値の上書き
uv run python scripts/constract_llm/eval/isotropic/eval.py main \
  --config_file_path=config/constract_llm/eval/ft/isotropic/example.json \
  --model_name_or_path=cl-nagoya/ruri-v3-30m --output_dir=output/
```

モデルごとの設定は `config/constract_llm/eval/ft/isotropic/<model>/`（文埋め込みモデル）と `config/constract_llm/eval/pt/isotropic/<model>/`（事前学習モデル）にあります。

## データ

- 正例ペア: MIRACL の各クエリについて、正例パッセージの先頭 2 件を使います（`miracl_name`、`miracl_lang`、`miracl_split`）。`positive_pair_dataset_name` を指定すると、そのデータセットからペアを読み込みます（`positive_pair_dataset_config_name`、`positive_pair_dataset_split`、`positive_pair_sentence1_column`、`positive_pair_sentence2_column`）。
- ランダムペア: Wikipedia（`wiki_name`、`wiki_lang`）を seed 42 でシャッフルしたテキストから作ります。ユニフォーミティはランダムペアの両側（`2 * num_examples` 文）で計算します。

## 設定

定義は `src/mirei/constract_llm/eval/sentence_model/config.py` にあります。例（`config/constract_llm/eval/ft/isotropic/example.json`）:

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

| キー | 既定値 | 備考 |
| --- | --- | --- |
| `model_name_or_path` | 必須 | `trust_remote_code=True` で読み込みます。 |
| `output_dir` | `results` | |
| `num_examples` | `None`（全ペア） | 正例ペアとランダムペアの数。 |
| `batch_size` | `32` | エンコード時のバッチサイズ。 |
| `seed` | `42` | |
| `miracl_name` / `miracl_lang` / `miracl_split` | `miracl/miracl` / `ja` / `dev` | |
| `wiki_name` / `wiki_lang` | `wikimedia/wikipedia` / `20231101.ja` | |
| `positive_pair_dataset_name` / `positive_pair_dataset_config_name` | `None` / `None` | [データ](#データ)を参照。 |
| `positive_pair_dataset_split` | `dev` | |
| `positive_pair_sentence1_column` / `positive_pair_sentence2_column` | `anchor` / `positive` | |
| `dtype` / `attn_implementation` | `None` / `None` | 両方とも未指定にするか、`bfloat16` と `flash_attention_2` または `sdpa` を指定します。それ以外の値はエラーになります。 |

`dtype` と `attn_implementation` を指定した場合は、読み込んだモデルが実際にその設定になっているかを検査します。モデルが 8192 位置に対応していれば `max_seq_length` を 8192 にし、対応していなければモデル本来の長さで計測します。

## 出力

結果は `<output_dir>/alignment_and_uniformity/<model_name_or_path>/` に保存します。モデル名の `/` は `_` に置き換えます。

- `main` → `result.json`（両方の指標）
- `alignment` → `alignment.json`
- `uniformity` → `uniformity.json`

各ファイルには解決済みの設定、モデル名、実際に使ったペア数、タイムスタンプも記録するので、JSON だけから可視化を作り直せます。

出力例（`result.json`）:

```json
{
  "model_name_or_path": "cl-nagoya/ruri-v3-30m",
  "config": { "...": "resolved CLIConfig の全フィールド" },
  "n_positive_pairs": 100,
  "n_random_pairs": 100,
  "meta": { "timestamp": 1752969600, "source": "isotropic_eval" },
  "alignment": 0.1234,
  "alignment_sq_distances": [0.1, 0.15, "..."],
  "uniformity": -1.2345,
  "uniformity_sq_distance_histogram": { "counts": [2, 10, "..."], "bin_edges": [0.0, 0.04, "..."] }
}
```

`alignment_sq_distances` は正例ペアごとの二乗 L2 距離です。`uniformity_sq_distance_histogram` は、全埋め込みの順序付き off-diagonal ペア（非順序ペアを 2 回ずつ数える）の二乗距離を 100 bin に分けたヒストグラムです。
