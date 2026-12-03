# Language Model Construction Scripts

English / [日本語](README_JA.md)

Scripts for building language models, turning them into sentence embedding models, and evaluating them.

## Directories

- [`dataset/`](dataset/README.md) – Dataset preparation.
  - [`cleanse/`](dataset/cleanse/README.md) – Cleansing and heuristic filtering.
  - [`preprocess/`](dataset/preprocess/README.md) – Preprocessing and normalisation.
  - [`split/`](dataset/split/README.md) – Train/validation/test split.
  - `hard_negative_mine/` – Hard negative mining for retrieval data.
  - `prepare_english_embedding_data.py` – Builds the English WSL/FT data for `train/ft/`.
- [`tokenizer/`](tokenizer/README.md) – Train, merge, and extend tokenizers.
- [`model/`](model/README.md) – `init_model.py` initialises models; `save_custom_model.py` saves custom (bidirectional) models and can push them to the Hub.
- [`train/`](train/README.md) – Training.
  - [`pt/`](train/pt/README.md) – Pre-training with MLM, CLM, or MNTP.
  - [`ft/`](train/ft/README.md) – Sentence Transformer contrastive training (WSL and FT stages).
  - `tools/` – DeepSpeed ZeRO to Universal Checkpoint conversion.
- [`eval/`](eval/README.md) – Evaluation.
  - `pt/` – Fine-tuning evaluation of pre-trained models on GLUE/JGLUE, SQuAD/JSQuAD, and CommonsenseQA/JCommonsenseQA.
  - `ft/` – JMTEB commands for sentence embedding models.
  - `embedding/` – MTEB evaluation and an embedding speed benchmark.
  - [`isotropic/`](eval/isotropic/README.md) – Alignment and uniformity.
  - [`analysis/`](eval/analysis/README.md) – Attention and embedding geometry analysis.

## Workflow

1. **Data**: cleanse, preprocess, and split the data; mine hard negatives if needed.
2. **Tokenizer**: train a SentencePiece model, or merge/extend an existing tokenizer.
3. **Model**: initialise the model with `model/init_model.py`.
4. **Pre-training**: run `train/pt/` (MLM for encoders, CLM for decoders).
5. **Bidirectional conversion**: save decoder checkpoints as bidirectional models with `model/save_custom_model.py`.
6. **Embedding training**: run `train/ft/run_st.py` for the WSL stage (`pt.json`) and then the FT stage (`ft.json`).
7. **Evaluation**: run the scripts under `eval/`.

See each directory's README for options and config examples.
