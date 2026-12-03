<h1 align="center">MIREI</h1>

<p align="center">
  <b>What Makes Decoder-Based Sentence Embeddings Strong? Rethinking Encoder and Decoder Architectures for Sentence Embeddings</b>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.41554"><img alt="arXiv: 2611.41554" src="https://img.shields.io/badge/arXiv-2611.41554-b31b1b"></a>
  <a href="https://www.anlp.jp/proceedings/annual_meeting/2026/pdf_dir/C9-1.pdf"><img alt="Paper: NLP2026 C9-1" src="https://img.shields.io/badge/Paper-NLP2026%20C9--1-blue"></a>
  <a href="https://huggingface.co/collections/iamtatsuki05/mirei"><img alt="Hugging Face collection" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-MIREI%20collection-yellow"></a>
</p>
<p align="center">
  <a href="https://github.com/iamtatsuki05/MIREI/actions/workflows/test_uv.yml"><img alt="test-uv" src="https://github.com/iamtatsuki05/MIREI/actions/workflows/test_uv.yml/badge.svg?event=pull_request"></a>
  <a href="https://github.com/iamtatsuki05/MIREI/actions/workflows/test_docker.yml"><img alt="test-docker" src="https://github.com/iamtatsuki05/MIREI/actions/workflows/test_docker.yml/badge.svg?event=pull_request"></a>
  <img alt="Python 3.12+" src="https://img.shields.io/badge/Python-3.12%2B-3776ab?logo=python&logoColor=white">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-yellow.svg"></a>
</p>

<p align="center">
  <a href="README.md">English</a> / 日本語
</p>

<p align="center">
  <img alt="MIREI の概要図" src="docs/concept.jpg">
</p>

MIREI は、エンコーダ型とデコーダ型の文埋め込みモデルを同じ条件で構築し、共通の学習パイプラインと評価で性能差を比べる研究用のコードです。コーパスの前処理、トークナイザの学習、モデルの初期化、事前学習(MLM・CLM・MNTP)、Sentence Transformers でのファインチューニング、評価までの各段階のコードがあります。

## 公開モデル

[MIREI コレクション](https://huggingface.co/collections/iamtatsuki05/mirei)に、日本語と英語の 0.5B・1B のモデルと、途中段階のチェックポイント(`-init`、`-PT-stage1`、`-PT-stage2`、`-PT`)を置いています。

日本語 0.5B の文埋め込みモデルの JMTEB v2 でのスコアは次のとおりです。

| モデル | アーキテクチャ | パラメータ数 | JMTEB 平均 | Retrieval | STS | Classification | Reranking | Clustering |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| [Sentence-ModernBERT-JP-0.5B](https://huggingface.co/iamtatsuki05/Sentence-ModernBERT-JP-0.5B) | ModernBERT | 679M | 62.07 | **61.11** | 80.61 | 55.38 | 65.11 | 48.15 |
| [Sentence-Llama-Bi-JP-0.5B](https://huggingface.co/iamtatsuki05/Sentence-Llama-Bi-JP-0.5B) | Llama | 661M | 57.13 | 50.17 | 77.67 | 52.96 | 56.99 | 47.85 |
| [Sentence-Sarashina-Bi-0.5B](https://huggingface.co/iamtatsuki05/Sentence-Sarashina-Bi-0.5B) | Llama | 661M | **62.81** | 55.47 | **83.44** | **58.50** | **66.82** | **49.80** |

各タスクのスコアは、そのタスク群に含まれる全データセットの平均です。JMTEB 平均は 5 つのタスク群のマクロ平均です。

## 公開モデルの使い方

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("iamtatsuki05/Sentence-ModernBERT-JP-0.5B")

queries = ["ハチワレはどのようなキャラクターですか？"]
docs = [
    "ハチワレは、『ちいかわ』に登場する猫風のキャラクターで、明るく社交的、前向きな性格が特徴。",
    "うさぎは、天真爛漫でマイペースな性格が特徴のキャラクターです。",
]
q_emb = model.encode(queries, normalize_embeddings=True)
d_emb = model.encode(docs, normalize_embeddings=True)
print(model.similarity(q_emb, d_emb))
```

必要なライブラリと、推奨する `torch_dtype`・`attn_implementation` の設定は、各モデルカードに書いてあります。

## セットアップ

Python 3.12 以上、[uv](https://docs.astral.sh/uv/)、MeCab が必要です(Ubuntu では `mecab libmecab-dev mecab-ipadic-utf8`)。

```bash
git clone https://github.com/iamtatsuki05/MIREI.git
cd MIREI
uv sync                 # CPU
uv sync --group cuda    # GPU 学習用に flash-attn・triton・DeepSpeed を追加
uv run python scripts/...
```

### Docker

`compose.yml` には `python-cpu` と `python-gpu` の 2 つのサービスがあり、どちらも http://localhost:8888/lab で JupyterLab が開きます。`python-gpu` では、TensorBoard 用の 6006 番ポートも使えます。

```bash
docker compose up -d --build python-gpu
docker compose exec python-gpu bash    # 抜けるときは `exit`
docker compose stop                    # 再開は `docker compose start`
```

### テストと lint

```bash
uv run tox    # pytest、ruff check、ruff format --check
```

## ディレクトリ構成

| パス | 内容 |
|---|---|
| `src/mirei/` | ライブラリ本体(データセット、トークナイザ、双方向化したカスタムモデル、Trainer、評価) |
| `scripts/` | 各段階を実行するスクリプト([一覧](scripts/README_JA.md)) |
| `config/` | 各段階の YAML・JSON 設定 |
| `tests/` | pytest のテスト |
| `docker/` | CPU 用と GPU 用の Dockerfile |
| `notebooks/` | 分析用のノートブック |
| `data/` | ローカルのデータセット・モデル・出力(中身は git の管理外) |

## パイプラインのスクリプト

- [スクリプト一覧](scripts/README_JA.md)
- [言語モデルの構築](scripts/constract_llm/README_JA.md)
  - [データセットの準備](scripts/constract_llm/dataset/README_JA.md)
  - [トークナイザ](scripts/constract_llm/tokenizer/README_JA.md)
  - [モデルの初期化](scripts/constract_llm/model/README_JA.md)
  - [学習](scripts/constract_llm/train/README_JA.md): [事前学習](scripts/constract_llm/train/pt/README_JA.md)、[ファインチューニング](scripts/constract_llm/train/ft/README_JA.md)
  - [評価](scripts/constract_llm/eval/README_JA.md)

## 引用

```bibtex
@inproceedings{MIREI,
  title={同一条件下における Encoder/Decoder アーキテクチャによる文埋め込みの性能分析},
  author={岡田 龍樹 and 杉本 徹},
  booktitle={言語処理学会第 32 回年次大会 (NLP2026)},
  year={2026}
}

@misc{okada2026decoder,
  title={What Makes Decoder-Based Sentence Embeddings Strong? Rethinking Encoder and Decoder Architectures for Sentence Embeddings},
  author={Tatsuki Okada and Toru Sugimoto and Yusuke Sakai and Taro Watanabe},
  year={2026},
  eprint={2611.41554},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2611.41554}
}
```

## ライセンス

[MIT](LICENSE)
