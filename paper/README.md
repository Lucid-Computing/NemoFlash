# NemoFlash Standalone Academic Paper

**Title:** *NemoFlash: Formally Verified Zero-Knowledge and Public-Weight Inference Proofs for a 550B-Parameter Hybrid Mamba-2 and Mixture-of-Experts Model in Native BF16*  
**Author:** Lucid Computing (`https://lucidcomputing.ai`)  
**Date:** 28 December 2026  
**License:** Apache-2.0 (paper text, LaTeX sources, scripts, and figures; NVIDIA Nemotron 3 Ultra weights and tokenizer under NVIDIA OpenMDW-1.1)

## Contents

| Path | Description |
| --- | --- |
| [`nemoflash.pdf`](nemoflash.pdf) | Publication-grade two-column PDF compiled from `nemoflash.tex` and `references.bib` via `tectonic` (26 pages, 4 vector PDF figures, 17 tables, 47 verified references). |
| [`nemoflash.tex`](nemoflash.tex) | Complete LaTeX source (`article`, 10pt two-column, `newtxtext`/`newtxmath`, `Inconsolata`, `tcolorbox`, `IEEEtran` BibTeX). |
| [`nemoflash.md`](nemoflash.md) | Frozen Stage 4.5-verified Markdown manuscript source of record. |
| [`references.bib`](references.bib) | All 47 live-verified BibTeX entries (Crossref, DataCite, arXiv, USENIX, and primary web records). |
| [`figures/`](figures/) | Vector PDF figures embedded in the paper: [`fig1_landscape_scaling.pdf`](figures/fig1_landscape_scaling.pdf), [`fig2_architecture_tcb.pdf`](figures/fig2_architecture_tcb.pdf), [`fig3_rescaling_dynamics.pdf`](figures/fig3_rescaling_dynamics.pdf), [`fig4_overhead_and_memory.pdf`](figures/fig4_overhead_and_memory.pdf). |
| [`scripts/generate_figures.py`](scripts/generate_figures.py) | Reproducible figure-generation script parsing archived proof bundle logs and pinned checkpoint records. |
| [`PROCESS_RECORD.md`](PROCESS_RECORD.md) | End-to-end editorial, peer-review, integrity-verification, collaboration-depth, and AI self-reflection audit log. |

## Reproducing the PDF

Compile [`nemoflash.pdf`](nemoflash.pdf) cleanly with [Tectonic](https://tectonic-typesetting.github.io/) (XeTeX + BibTeX):

```sh
cd paper && tectonic nemoflash.tex
```

## Regenerating the Figures

To regenerate the four vector PDF figures in [`figures/`](figures/) from an extracted copy of the public proof archive (`nemoflash-ultra-proofs.tar.gz`, [Discussion #71](https://github.com/Lucid-Computing/NemoFlash/discussions/71)):

```sh
uv run --with matplotlib --with numpy python3 paper/scripts/generate_figures.py \
  --bundle-dir /path/to/nemoflash-ultra-proofs \
  --out-dir paper/figures
```
