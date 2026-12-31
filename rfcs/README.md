# RFCs

An RFC says **how** NemoFlash implements one part of [the spec](../docs/SPEC.md), precisely enough that an engineer or an agent can build it without asking. The spec says **what** and **why**; when an accepted RFC changes a decision, the spec is updated in the same change.

## Process

1. **Draft.** Copy [0000-template.md](0000-template.md) to `NNNN-kebab-title.md` with the next free number. Fill in every section; "None" needs a reason. Add a row to the index below.
2. **Evidence.** Each claim carries its tag: `[up]` cites upstream FlashProve as `upstream:path:line` at the commit in `upstream-pin`; `[hf]` a Hugging Face file of the pinned revision; `[ours]` a tool or test here; `[est]` an estimate whose assumptions are written down. An estimate is never written as a fact.
3. **Review.** Set `status: review`. Every RFC that touches soundness, hiding, a Lean predicate or the protocol needs a review by someone who has read the cited upstream lines. The `rfc-review` workflow (`.claude/workflows/rfc-review.js`; run it by name with the RFC's path as `args`) gives an independent, multi-lens agent review. Its findings are input, not approval.
4. **Accept.** A human maintainer sets `status: accepted`, and updates the spec if a decision moved.
5. **Implement.** Code lands in the FlashProve fork as the patch series named in the RFC. When its acceptance plan passes, set `status: implemented` and link the run logs.
6. **Supersede.** Never delete an RFC. Set `superseded`, and name the successor in its `supersedes` field.

`python3 tools/check_docs.py` checks front matter, this index and links. CI runs it.

## Index

| RFC | Title | Status | Milestone | Depends on |
|---|---|---|---|---|
| [0001](0001-project-scope-and-target-model.md) | Project scope and target model | draft | M0 | — |
| [0002](0002-upstream-fork-and-patch-queue.md) | Upstream fork, pinning and patch queue | draft | M0 | 0001 |
| [0003](0003-hardware-platform.md) | Hardware platform and capacity plan | draft | M0 | 0001 |
| [0004](0004-checkpoint-ingestion-and-source-text.md) | Ultra checkpoint ingestion and source text | draft | M1 | 0002 |
| [0005](0005-mamba2-wide-heads.md) | Mamba-2 at 256 heads and 32 heads a group | draft | M2 | 0002, 0004 |
| [0006](0006-latent-moe-at-ultra-widths.md) | Latent MoE at Ultra widths | draft | M2 | 0002, 0004 |
| [0007](0007-depth-beyond-48.md) | Depth beyond 48 layers | draft | M1 | 0004 |
| [0008](0008-numerics-calibration.md) | Numerics calibration on Ultra activations | draft | M1 | 0004 |
| [0009](0009-prover-memory-plan.md) | Prover memory plan on H200 | draft | M1 | 0003, 0007 |
| [0010](0010-ultra-specs-and-keys.md) | Ultra specs, parameters and keys | draft | M3 | 0005, 0006, 0007, 0008, 0009 |
| [0011](0011-lean-keep-listing-and-trust.md) | Lean keep, listing and trust distribution | draft | M3 | 0002, 0010 |
| [0012](0012-serving-with-vllm.md) | Serving Ultra with the vLLM writer | draft | M3 | 0003, 0009 |
| [0013](0013-score-calibration-and-adversarial-evaluation.md) | Score calibration and adversarial evaluation | draft | M4 | 0010, 0012 |
| [0014](0014-test-strategy.md) | Test strategy and the test ladder | draft | M0 | 0002 |
| [0015](0015-performance-targets.md) | Performance targets and measurement protocol | draft | M4 | 0010 |
| [0016](0016-operations-and-provenance.md) | Operations, runbooks and provenance | draft | M0 | 0003 |
| [0017](0017-beyond-phase-one.md) | Beyond phase 1: classes, integers, Blackwell, multi-node and Kimi K3 | draft | M6 | 0001 |
| [0018](0018-reversible-ultra-ingest.md) | Ingest a reversible representation of Ultra experts | draft | M3 | 0004, 0008, 0010, 0011 |
| [0019](0019-ultra-weight-files.md) | Store direct Ultra BF16 views as full files | draft | M3 | 0003, 0010, 0011, 0018 |
| [0020](0020-published-ultra-lock-key.md) | Commit to Ultra under the published key | draft | M3 | 0011, 0018, 0019 |

## Dependency graph

```
0001 ─┬─ 0002 ─┬─ 0004 ─┬─ 0005 ─┐
      │        │        ├─ 0006 ─┤
      │        │        ├─ 0007 ─┼─ 0009 ─┐
      │        │        └─ 0008 ─┤        │
      │        ├─ 0014           └────────┴─ 0010 ─┬─ 0011
      │        └──────────────────────────────────┘ ├─ 0013 (also 0012)
      ├─ 0003 ─┬─ 0009                              └─ 0015
      │        ├─ 0012
      │        └─ 0016
      └─ 0017

0004, 0008, 0010, 0011 ── 0018
0003, 0010, 0011, 0018 ── 0019
      0011, 0018, 0019 ── 0020
```

The critical path is **0004 → 0005/0006 (Lean re-proofs) → 0010 → first light**.
