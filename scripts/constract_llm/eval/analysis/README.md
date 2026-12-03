# Embedding Geometry and Attention Analysis (inference-only follow-up analysis)

English / [日本語](README_JA.md)

Code for the follow-up analysis of the MIREI paper (encoder vs decoder sentence embeddings). It trains nothing: trained models and intermediate checkpoints are analysed with inference only. The goal is to explain, from both attention and the embedding space, why and how pre-trained decoders improve during adaptation.

## What it measures

`run_geometry_analysis.py` computes the following in a single model load and writes them to `analysis.json`.

| Analysis | Metrics | Purpose |
| --- | --- | --- |
| Attention summary | Backward mass (attention share on future tokens), normalised entropy, mean attention distance, sink mass (concentration on the first token), diagonal mass; per layer and per head | How far bidirectionalisation (causal → bidirectional) has progressed, by layer, along the checkpoints |
| Position contribution | Cosine contribution and norm ratio to mean pooling per relative-position bin (10 bins) | Tests whether decoders depend on later positions |
| Pooling variants | STS Spearman with mean / last / first / position-weighted mean pooling | Decomposes the effect of the pooling choice |
| Outlier dimensions | Top-k per-dimension variance, variance share, kurtosis; kill test that zeroes the top-k dimensions (recomputing STS and alignment/uniformity) | Checks for the rogue-dimension pathology (Timkey & van Schijndel 2021, Rudman+ 2023) |
| Geometry (per layer) | Alignment / uniformity (same formula as the isotropic evaluation, but uniformity uses a different sentence set; see below), RankMe, participation ratio (spectrum) | Geometric change of the embedding space during contrastive training |
| Per-layer STS | STS Spearman of mean pooling at each layer | At which layer sentence meaning emerges |
| Token frequency bias | Spearman between log frequency and final-layer token representation norm (averaged over occurrences) | Frequency-dependent anisotropy (encoder vs decoder) |
| Prefix robustness | Cosine between embeddings with and without a fixed prefix | Stability against surface position shifts |
| Per-layer embedding dump | npz of per-layer mean-pooled embeddings (final/base points only) | Input for later linear CKA and mutual-kNN overlap between models |

## Code layout

| File | Contents |
| --- | --- |
| `scripts/constract_llm/eval/analysis/run_geometry_analysis.py` | CLI. pydantic config + `load_cli_config` + fire (same structure as `eval/isotropic/eval.py`) |
| `src/mirei/constract_llm/eval/analysis/metrics.py` | Pure metric functions (torch/numpy only, independent of models and I/O) |
| `src/mirei/constract_llm/eval/analysis/loader.py` | Model loading. Uses SentenceTransformer if the local directory has `modules.json`, otherwise `AutoModel` (`trust_remote_code=True`). Forces `attn_implementation='eager'` to obtain attention |
| `tests/mirei/constract_llm/eval/analysis/test_metrics.py` | 15 unit tests on synthetic tensors (backward≈0 for causal, entropy≈1 for uniform, RankMe≈1 for rank 1, etc.) |
| `scripts/constract_llm/eval/analysis/aggregate_results.py` | Aggregates every point's `analysis.json` into `aggregate/{scalars,layers}.tsv`. Missing points, unparsable names, and a point-count mismatch raise by default (partial aggregation only with `--allow_partial=True`) |
| `scripts/constract_llm/eval/analysis/compute_pairwise_cka.py` | Computes per-layer linear CKA and final-layer mutual-kNN overlap (default `--knn_num_points=1000`, recorded as a TSV column) from `layer_embeddings.npz` of final/base points and writes `aggregate/cka.tsv` (pairs are the `PAIRS` constant in the script). A missing npz for a pair raises by default (allowed only with `--allow_partial=True`) |
| `tests/mirei/constract_llm/eval/analysis/test_bidirectional_mask.py` | Regression tests for the 4D mask path (builds a tiny LlamaBiModel on CPU) |
| `config/constract_llm/eval/analysis/example.json` | Example config |

## Design decisions

1. **Explicit 4D mask for Llama-family Bi decoders** (`metrics.bidirectional_forward_mask` / `metrics.build_model_inputs`; applicability is decided in `loader.load_backbone`). The bidirectional hooks of `LlamaBiModel` (Llama family, including sarashina2.2-Bi), namely the `_update_causal_mask` override and `self_attn.is_causal=False`, only take effect on the FlashAttention-2 path in transformers 4.56. Under eager, the inherited `LlamaModel.forward` rebuilds a causal mask (training and the existing evaluations use FA2 and are unaffected; this only concerns the analysis). The analysis therefore passes a padding-only 4D additive mask `(B, 1, 1, T)` **for `LlamaBiModel` only** to guarantee bidirectional attention (transformers passes 4D masks through as-is). The Qwen2/Mistral Bi implementations build the bidirectional mask in their own `forward` and are out of scope (all Bi models analysed here are Llama-family). By policy, the custom modeling code supports only the FA2 path, and the analysis side handles the difference. The regression test `test_bidirectional_mask.py` covers this path (future-token attention mass is exactly 0 with eager + 2D mask and positive with the 4D mask).
2. **Attention is renormalised over valid tokens** before aggregation (removes padding effects). Backward mass and distance are defined by rank among valid tokens.
3. **Same data sources as the existing evaluation, but a different sentence set for uniformity.** Geometry sentences come from the same sources as the isotropic evaluation (JA: miracl/miracl + wikimedia/wikipedia 20231101.ja; EN: sentence-transformers/all-nli (triplet) + google/wiki40b; 2,000 pairs, seed 42). The isotropic evaluation computes uniformity on **both sides of the wiki random pairs (4,000 sentences)**, whereas this analysis, for per-layer computation, uses **the anchor side of the positive pairs (2,000 sentences)**. The formula is the same but the sentence sets differ, so **do not compare this analysis's uniformity directly with the absolute values in paper Figures 5/6** (comparisons across checkpoints and models within this analysis use identical conditions). Alignment uses positive pairs with the same definition in both. With `geometry_source=wiki`, the geometry, attention, and dump sentences switch to the wiki random pairs, and alignment then measures the distance between random pairs. STS uses the first 1,500 pairs of GLUE stsb validation (EN) or JGLUE JSTS validation (JA). Attention and position contribution use 32 sentences × up to 128 tokens.
4. **Non-finite values raise** (`_assert_finite`). NaN is never written silently.

## Usage

```bash
uv run python scripts/constract_llm/eval/analysis/run_geometry_analysis.py \
  --config_file_path=config/constract_llm/eval/analysis/example.json

# Override arguments (point directly at a checkpoint)
uv run python scripts/constract_llm/eval/analysis/run_geometry_analysis.py \
  --output_dir=output/ \
  --model_name_or_path=/path/to/run/checkpoint-100 \
  --language=ja \
  --dump_layer_embeddings=True
```

Main config keys (defaults are in `CLIConfig` in `run_geometry_analysis.py`):

- `language` (`ja` / `en`, required), `geometry_source` (`pairs` / `wiki`, default `pairs`)
- `num_examples` (default 2000), `num_attention_examples` (default 32), `attention_max_tokens` (default 128), `sts_max_pairs` (default 1500)
- `with_attention`, `with_layer_sts`, `with_kill_test` (all default `True`)
- `dump_layer_embeddings` (`layer_embeddings.npz`), `dump_sts_pair_cos` (saves per-pair STS cosines for each pooling variant to `sts_pair_cos.npz`), `dump_attention_per_sentence` (adds per-sentence, per-layer attention summaries to `analysis.json`, for confidence intervals); all default `False`

Runs on one GPU with bf16 + eager (2–6 minutes per point on an A100). After all points finish, aggregation needs only a CPU.

```bash
uv run python scripts/constract_llm/eval/analysis/aggregate_results.py \
  --results_root=/path/to/geometry-analysis/<ts> --expected_points=375
uv run python scripts/constract_llm/eval/analysis/compute_pairwise_cka.py \
  --results_root=/path/to/geometry-analysis/<ts>
```

Before comparing, CKA requires that both points' `analysis.json` settings (language / num_examples / seed / max_seq_length) match and that the **ordered SHA-256 of the encoded sentence set** (`text_sha256`) stored in `layer_embeddings.npz` matches. The npz files from the 2026-07-27 run are legacy dumps from before the hash was introduced and have no hash. Since all points were confirmed to come from the same manifest and job with the same settings and data path, this result is run with an explicit `--allow_unverified_text=True` (new dumps do not need the flag). Whether verification succeeded is recorded per pair in the `text_verified` column of `cka.tsv`, so the provenance stays with the output.

## Run record (2026-07-27)

- 375 points analysed = **339** training checkpoints (**18 runs** that kept a checkpoint series, counting the WSL stage `Sentence-X-PT` and the FT stage `Sentence-X` as separate runs, every 100 steps) + **24** run finals (including 6 JP 0.5B runs that saved no checkpoints and only have the final model) + **12** pre-bidirectionalisation bases (10 models; sarashina2.2-Bi measured in both EN and JA). The manifest (`points.tsv`) and the sbatch with sha verification are in the run directory `runs/20260727-013310-r1/` of the cluster job `mirei-geo-20260727` (not included in this repository).
- **375/375 points COMPLETED**. Outputs are in `<output root>/mirei-eval/geometry-analysis/20260727-013310/<point>/analysis.json`, aggregates in `aggregate/{scalars,layers,cka}.tsv` under the same directory.
- Issues handled during the run:
  - The run-root `model.safetensors` of `Sentence-Sarashina-Bi-{EN,JP}-1B-PT` was corrupted (truncated on save) → analysed the identical model on HF instead (the checkpoints and the HF copy were intact).
  - The checkpoints of `Sentence-Llama-Bi-JP-1B-bs1024` (FT stage) reference `auto_map` locally but did not include `modeling_bidirectional_llama.py` → copied it from the source.

## Verification status

- Unit tests pass (pure metric functions + 3 regression tests for the 4D mask path; the latter build a tiny `LlamaBiModel` on CPU and directly check that future attention mass is exactly 0 with eager + 2D mask and positive with the 4D mask). ruff check / format applied. An end-to-end run with a fake model confirmed every JSON section.
- A cluster smoke run (reduced samples) on three points (encoder final, Bi decoder checkpoint, Bi base) confirmed the expected directions (encoder: backward≈0.45; Bi after the fix: backward>0; low STS for the base). The before/after numbers (backward 0.000→0.52, STS 0.45→0.77) were observed in smoke jobs 536384 (before) / 536410 (after); the pre-fix output artifacts were deleted and cannot be reconstructed. The effect of the fix itself is covered reproducibly by the regression tests above.
- Known limitations: single seed and single data condition. Attention is estimated from 32 sentences. Some WSL-stage runs lost their early checkpoints to `save_total_limit`, so the first half of the trajectory is missing (EN 0.5B; JP 1B ModernBERT/Sarashina). JP 0.5B saved no checkpoints, so only the final model (HF) is available.

## Preliminary findings (observations under a single seed and data condition; hypotheses, not conclusions)

- Backward mass of pre-trained decoders increases monotonically during adaptation (0.46→0.61), while no increase was observed for the scratch decoder (0.47→0.43). The difference in how much bidirectional attention is used is consistent with the presence or absence of pre-training.
- STS jumps within the first 100 WSL steps (0.39→0.76), on a different time scale from the (gradual) attention reorganisation.
- EN 1B scratch vs pre-trained decoder: final-layer CKA is 0.98 but kNN neighbourhood overlap is 0.23 (computed on the first 1,000 geometry sentences, k=10). Under this condition, the effect of pre-training shows up in the neighbourhood structure rather than the global geometry.
- Position contribution is nearly flat after adaptation; the final models gave no support for "decoders depend on later positions". For decoders, mean pooling clearly outperformed last-token pooling (0.82 vs 0.41).
- No rogue-dimension pathology was observed (top-1 variance share ≤0.4%, kill test ±0.02). Attention sink decreased after adaptation (0.06→0.02). The frequency–norm correlation remains only in the encoder (≈0.25 vs ≈0).
