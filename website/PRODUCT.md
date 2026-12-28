# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

delegated: Astro 5 static site with TypeScript build-time Markdown/RFC ingestion (`unified`, `remark-gfm`, `remark-math`, `rehype-katex`, `shiki`), bespoke inline SVG diagrams and data charts, zero-JS default pages with progressive enhancement, deployed to GitHub Pages with configurable `BASE_PATH`.

## Users

1. **Cryptographers, ZK engineers, and ML systems researchers** evaluating Lucid Computing's verification claims for NVIDIA Nemotron 3 Ultra 550B-A55B under modified FlashProve — checking exact numbers, cryptographic caveats, Lean proof deltas, and squared-ReLU gauge rescaling.
2. **Independent verifiers and open-source contributors** reproducing the Docker quick-check or full x86-64 Linux + Lean verification from the split proof archives on GitHub Discussions.
3. **Engineering leads and infrastructure architects** reading the 19 RFCs, technical specification, research spikes, overhead measurements, and hardware roadmap (8×H200 today, Blackwell/multi-node next).

## Product Purpose

Publish a publication-grade technical documentation, research monograph, and verification portal for **NemoFlash** (`Lucid-Computing/NemoFlash`) that stays strictly synchronized with the repository's live `docs/` and `rfcs/` files, surfaces every cryptographic guarantee alongside its exact limits and caveats, and gives readers a frictionless path from overview to independent cryptographic verification.

## Positioning

Unlike generic ML announcement pages or boilerplate documentation themes, NemoFlash's site treats every number as an auditable claim tied to a SHA-256 digest, log file, or evidence tag (`[measured]`, `[ours]`, `[up]`, `[hf]`, `[est]`), pairing an editorial research reading experience with a live build-time RFC/Spec explorer and copy-ready cryptographic verification runbooks.

## Operating Context

- Static site built from `website/` in the `Lucid-Computing/NemoFlash` repository and deployed via GitHub Actions to GitHub Pages (`https://lucid-computing.github.io/NemoFlash/`, custom-domain ready).
- Build-time ingestion reads `../docs/SPEC.md`, `../docs/ROADMAP.md`, `../docs/research/*.md`, and `../rfcs/*.md` directly from the parent repo so documentation never drifts.
- Companion proof bundle hosted via GitHub Discussions (`one-reply` and `eight-replies`, 18.4 MB batch proofs, `START-HERE.md`, `claims.json`, `SHA256SUMS`, `verify/recheck.py`).
- All Markdown files inside the repo are linted by `python3 tools/check_docs.py`, which checks relative Markdown links across the tree.

## Capabilities and Constraints

- **Pages required**: Home / Overview, Technical Blog Post (wired to ingest final repo blog Markdown once delivered), Verify It Yourself (quick Docker + full Lean + overhead recomputation), Architecture & RFCs Explorer (Spec, Roadmap, 6 Research Notes, 19 RFCs with status badges, dependency metadata, search/filter, cross-links), and Benchmarks & Overhead (measured cold-load vs steady-state throughput, proof sizes, verification timings, logit equivalence, Blackwell/future regime).
- **Evidence discipline (inferred from brief & repo AGENTS.md)**: Never invent numbers; keep all explicit limits from `claims.json` and `START-HERE.md`; avoid superlative "largest model" phrasing until `researcher` confirms verified dossier; include a clean configurable Discussions URL placeholder ready for `discussions-ops` handoff.
- **Boundary**: Only `website/` and `.github/workflows/docs-site.yml` are owned by this workstream.

## Brand Commitments

- **Editorial technical restraint** (inferred from brief): Trail of Bits / Anthropic Research / Paradigm / Stripe Docs standard of clarity, authority, and visual calm.
- **Crisp light and dark themes**, high-contrast typography, bespoke SVG geometry diagrams and data charts, zero SaaS marketing clichés.

## Evidence on Hand

- Verified proof records from `/Users/abdel/Downloads/nemoflash-ultra-proofs/` (`claims.json`, `manifest.json`, `START-HERE.md`, `overhead/report-output.txt`, `records/quick-check-arm64.log`, `records/recheck-both-machine-C.log`, `records/one-reply/report.json`).
- Repository specification, roadmap, 6 research notes, and 19 RFCs (`rfcs/0001`–`rfcs/0019`, including RFC 0018 squared-ReLU rescaling and RFC 0019 direct BF16 views).
- Pending handoffs (explicitly absent for now): `researcher` superlative milestone check, `blog-author` final flagship Markdown post, `discussions-ops` final GitHub Discussions URL.

## Product Principles

1. **Verifiable over promotional**: Every headline figure pairs with its exact scope, hardware, digest, and caveats.
2. **Single source of truth**: RFCs, Spec, Roadmap, and Research notes are ingested directly at build time — zero forked copies.
3. **Calm reading, crisp reference**: Long-form technical prose gets generous reading measure and margin TOC; tables, hashes, and shell blocks get tabular precision and one-click copy.
4. **Zero broken links or regressions**: Must pass both Astro production build and upstream repo CI (`unittest` + `check_docs.py`).

## Accessibility & Inclusion

WCAG AA contrast (≥ 4.5:1 body, ≥ 3:1 large text) across both light and dark themes, semantic landmarks, skip-to-content link, keyboard-navigable filter/search and theme toggle, reduced-motion respect (`prefers-reduced-motion`).
