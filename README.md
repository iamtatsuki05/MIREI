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
  English / <a href="README_JA.md">日本語</a>
</p>

<p align="center">
  <img alt="MIREI concept overview" src="docs/concept.jpg">
</p>

MIREI builds encoder and decoder sentence-embedding models under matched conditions and compares them with a shared training pipeline and evaluation. This repository holds the code for each stage: corpus preparation, tokenizer training, model initialization, pre-training (MLM, CLM, MNTP), Sentence Transformers fine-tuning, and evaluation.

## Released models

The [MIREI collection](https://huggingface.co/collections/iamtatsuki05/mirei) holds the Japanese and English models at 0.5B and 1B, along with intermediate checkpoints (`-init`, `-PT-stage1`, `-PT-stage2`, `-PT`).

The Japanese 0.5B sentence encoders score as follows on JMTEB v2:

| Model | Architecture | Params | JMTEB Avg | Retrieval | STS | Classification | Reranking | Clustering |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| [Sentence-ModernBERT-JP-0.5B](https://huggingface.co/iamtatsuki05/Sentence-ModernBERT-JP-0.5B) | ModernBERT | 679M | 62.07 | **61.11** | 80.61 | 55.38 | 65.11 | 48.15 |
| [Sentence-Llama-Bi-JP-0.5B](https://huggingface.co/iamtatsuki05/Sentence-Llama-Bi-JP-0.5B) | Llama | 661M | 57.13 | 50.17 | 77.67 | 52.96 | 56.99 | 47.85 |
| [Sentence-Sarashina-Bi-0.5B](https://huggingface.co/iamtatsuki05/Sentence-Sarashina-Bi-0.5B) | Llama | 661M | **62.81** | 55.47 | **83.44** | **58.50** | **66.82** | **49.80** |

Each task score averages all datasets in that task family. JMTEB Avg is the macro average over the five families.

## Using a released model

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

Each model card lists its requirements and the recommended `torch_dtype` / `attn_implementation` settings.

## Setup

Requires Python 3.12+, [uv](https://docs.astral.sh/uv/), and MeCab (`mecab libmecab-dev mecab-ipadic-utf8` on Ubuntu).

```bash
git clone https://github.com/iamtatsuki05/MIREI.git
cd MIREI
uv sync                 # CPU
uv sync --group cuda    # adds flash-attn, triton, and DeepSpeed for GPU training
uv run python scripts/...
```

### Docker

`compose.yml` defines two services, `python-cpu` and `python-gpu`. Both start JupyterLab on http://localhost:8888/lab, and `python-gpu` also exposes port 6006 for TensorBoard.

```bash
docker compose up -d --build python-gpu
docker compose exec python-gpu bash    # leave with `exit`
docker compose stop                    # `docker compose start` brings it back
```

### Tests and lint

```bash
uv run tox    # pytest + ruff check + ruff format --check
```

## Repository layout

| Path | Contents |
|---|---|
| `src/mirei/` | Library code: datasets, tokenizers, custom bidirectional models, trainers, evaluation |
| `scripts/` | Command-line entry points for each pipeline stage ([overview](scripts/README.md)) |
| `config/` | YAML/JSON configs for each stage |
| `tests/` | pytest suite |
| `docker/` | CPU and GPU Dockerfiles |
| `notebooks/` | Exploratory notebooks |
| `data/` | Local datasets, models, and outputs (contents are git-ignored) |

## Pipeline scripts

- [Scripts overview](scripts/README.md)
- [Language model construction](scripts/constract_llm/README.md)
  - [Dataset preparation](scripts/constract_llm/dataset/README.md)
  - [Tokenizer](scripts/constract_llm/tokenizer/README.md)
  - [Model initialization](scripts/constract_llm/model/README.md)
  - [Training](scripts/constract_llm/train/README.md): [pre-training](scripts/constract_llm/train/pt/README.md) and [fine-tuning](scripts/constract_llm/train/ft/README.md)
  - [Evaluation](scripts/constract_llm/eval/README.md)

## Citation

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

## License

[MIT](LICENSE)
