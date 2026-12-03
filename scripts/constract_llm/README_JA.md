# 言語モデル構築スクリプト

[English](README.md) / 日本語

言語モデルを構築し、文埋め込みモデルへ学習・評価するためのスクリプトです。

## ディレクトリ

- [`dataset/`](dataset/README_JA.md) – データセットの準備。
  - [`cleanse/`](dataset/cleanse/README_JA.md) – クレンジングとヒューリスティックなフィルタリング。
  - [`preprocess/`](dataset/preprocess/README_JA.md) – 前処理と正規化。
  - [`split/`](dataset/split/README_JA.md) – 学習・検証・テストへの分割。
  - `hard_negative_mine/` – 検索データ向けのハードネガティブマイニング。
  - `prepare_english_embedding_data.py` – `train/ft/` で使う英語の WSL/FT データを作成。
- [`tokenizer/`](tokenizer/README_JA.md) – トークナイザーの学習・マージ・拡張。
- [`model/`](model/README_JA.md) – `init_model.py` でモデルを初期化し、`save_custom_model.py` でカスタム（双方向化）モデルを保存。Hub へのプッシュにも対応。
- [`train/`](train/README_JA.md) – 学習。
  - [`pt/`](train/pt/README_JA.md) – MLM・CLM・MNTP による事前学習。
  - [`ft/`](train/ft/README_JA.md) – Sentence Transformer の対照学習（WSL 段と FT 段）。
  - `tools/` – DeepSpeed ZeRO チェックポイントを Universal Checkpoint へ変換。
- [`eval/`](eval/README_JA.md) – 評価。
  - `pt/` – 事前学習モデルを GLUE/JGLUE、SQuAD/JSQuAD、CommonsenseQA/JCommonsenseQA で FT して評価。
  - `ft/` – 文埋め込みモデル向けの JMTEB 実行コマンド。
  - `embedding/` – MTEB 評価と埋め込み速度ベンチマーク。
  - [`isotropic/`](eval/isotropic/README_JA.md) – アライメントとユニフォーミティ。
  - [`analysis/`](eval/analysis/README_JA.md) – attention と埋め込み幾何の解析。

## 作業の流れ

1. **データ**: クレンジング、前処理、分割を行い、必要ならハードネガティブを抽出します。
2. **トークナイザー**: SentencePiece モデルを学習するか、既存のトークナイザーをマージ・拡張します。
3. **モデル**: `model/init_model.py` でモデルを初期化します。
4. **事前学習**: `train/pt/` を実行します（エンコーダは MLM、デコーダは CLM）。
5. **双方向化**: デコーダのチェックポイントを `model/save_custom_model.py` で双方向モデルとして保存します。
6. **埋め込み学習**: `train/ft/run_st.py` で WSL 段（`pt.json`）、続けて FT 段（`ft.json`）を実行します。
7. **評価**: `eval/` 配下のスクリプトを実行します。

オプションや設定例は各ディレクトリの README を参照してください。
