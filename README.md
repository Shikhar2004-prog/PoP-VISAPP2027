# Pixels over Priors (PoP): Debiasing Vision-Language Readers of Degraded Devanagari Words

Code, data splits, cached model scores, paper (review + camera-ready) and poster for the VISAPP 2027 submission
by **Shikhar Dubey** (IIT Mandi).

**Paper:** [camera-ready PDF](https://shikhar2004-prog.github.io/portfolio/papers/pixels-over-priors-visapp2027.pdf) · **DOI:** [10.5281/zenodo.25422719](https://doi.org/10.5281/zenodo.25422719)

> VLMs read degraded Devanagari fluently but not faithfully: when pixels are ambiguous, the language prior substitutes a
> familiar, valid word. Subtracting the prior (contrastive decoding) does not help. **PoP** rescores a small candidate set
> with a gated log-linear product of four experts (image evidence, the VLM's generic prior, the document prior, and a
> confusion-channel likelihood of Tesseract) and cuts word error from **39.2% to 24.4%** (44.0% to 19.5% at 4x
> down-sampling) for Qwen2.5-VL-7B, without fine-tuning any reader.

| Reader | greedy WER | shallow fusion | **PoP** | greedy @4x | **PoP @4x** |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-VL-7B | 39.2 | 32.9 | **24.4** | 44.0 | **19.5** |
| Qwen2.5-VL-3B | 56.5 | 47.4 | **32.2** | 66.5 | **30.8** |
| Qwen2-VL-2B | 42.7 | 32.5 | **23.9** | 46.2 | **19.9** |

All numbers: 2,400 page-disjoint Mozhi-Hindi test words x 5 degradation levels (12,000 images); 95% CIs and paired tests by
page-clustered bootstrap. Every number in the paper is produced by `code/13_tables.py` into `paper/numbers.tex`.

## Repository layout
| Path | Contents |
|---|---|
| `paper/` | LaTeX source (SCITEPRESS template), figures, generated tables (`tables/`), generated numbers (`numbers.tex`), Devanagari glyph PDFs (`dev/`) |
| `submission/` | `PoP_VISAPP2027_review.pdf` (anonymous), `PoP_VISAPP2027_camera_ready.pdf`, and the two self-contained Overleaf projects (`overleaf_*.zip`) |
| `poster/` | A0 poster (`poster.pdf`, `poster.tex`; tikzposter, pdfLaTeX) |
| `code/` | full pipeline (see below) |
| `data/` | page-disjoint resplit (`words.csv`), training-page lexicon, Tesseract outputs, degraded images `img/s{1,2,3,4,6}/`, pseudo-word probe renders |
| `results/` | VLM generations, candidate sets, teacher-forced scores, reranking/PoP metrics, ablations, diagnosis, probe |
| `logs/` | run logs |

## Pipeline (`code/`, Python = conda env with transformers 4.56, torch 2.7)
| Step | Script | Output |
|---|---|---|
| 1 | `01_build_data.py` | page-disjoint resplit of pooled Mozhi-Hindi (seed 2027), lexicon, degraded images, Tesseract 5 |
| 2 | `02_generate.py MODEL k K` | VLM greedy + 8-beam n-best |
| 3 | `03_candidates.py MODEL` | learned confusion channel (training pages) + candidate sets |
| 4 | `04_score.py MODEL img k K` / `fixed` | teacher-forced log-probs under x, nulls, and the K=8 bank (prefix KV cache) |
| 5 | `05_rerank.py MODEL` | prior-subtraction / contrastive baselines (lambda on validation) |
| 6 | `06_probe.py render/read/score` | pseudo-word probe (`render` needs PIL with raqm) |
| 7 | `07_diag.py MODEL` | prior-pull diagnosis (real-word share, FPC, model-prior PPR) |
| 8 | `08_ablate.py MODEL` | lambda curves for pure subtraction (negative result) |
| 10 | `10_pop.py MODEL` | **PoP**: 4-expert gated log-linear model, ablations, paired tests, label efficiency |
| 11 | `11_qual.py MODEL` | qualitative figures + decision analysis |
| 12 | `12_pop_extra.py MODEL` | candidate-source and channel ablations |
| 14 | `14_theory.py MODEL` | empirical check of Proposition 2 |
| 15 | `15_arch_panel.py` | real per-expert contributions shown in the architecture figure |
| 9, 13 | `09_figs.py`, `13_tables.py` | figures, LaTeX tables, `paper/numbers.tex` |

Orchestration used on the server: `run_model.sh MODEL GPU_A GPU_B`, `queue_rest.sh`, `finalize.sh` (tmux session `pop`).

Build the paper: `cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main`.
Build the poster: `cd poster && pdflatex arch_standalone && pdflatex poster`.

## Protocol
- Lexicon, unigram counts, confusion channel and E2 bank crops come from **training pages only**.
- lambda, mu, PoP weights, l2, gate bins: **validation pages only**; test labels are read only at evaluation.
- Data: the public Mozhi Indic word-crop release (Mathew, Mondal, Jawahar, ICPR 2024); official splits share pages, so we re-split by page.
