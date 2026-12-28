---
rfc: 0002
title: Upstream fork, pinning and patch queue
status: draft
authors: [NemoFlash maintainers]
created: 2026-12-20
updated: 2026-12-20
depends-on: [0001]
supersedes: []
milestone: M0
upstream-pin: c0b901329435f3060a9b98720529ef1d5575ae69
---

# RFC 0002: Upstream fork, pinning and patch queue

## Summary

Upstream FlashProve "isn't maintained, and takes no contributions" [up] `upstream:README.md:3`, so NemoFlash keeps its code changes in a **fork**, `flashprove-ultra`. The fork carries one **patch series per RFC** on top of a pinned upstream commit, in branches named `ultra/<upstream-version>`. This repository mounts the fork as a git submodule at `third_party/flashprove`.

A move to a new upstream version is deliberate:
- a new branch, the patch queue replayed, the test ladder re-run;
- and, because keys never carry across versions, new keys and new Lean runs.

The fork's client lists name our keys (RFC 0011). Its NOTICE keeps every upstream notice and adds Nemotron 3 Ultra's.

## Motivation

- **Upstream releases replace formats.** "FlashProve 0.16.0 has another protocol … Its keys, commitments and proofs don't verify here" [up] `upstream:README.md:148`. A pin, and a disciplined way to move it, is the only way our keys stay meaningful.
- **Changes span every layer.** They touch Python (`functions/hybrid/takes.py`), Lean (`lean/KL/Mix*.lean`), CUDA (`functions/hybrid/*.cu`), the planner and the client lists, often several in one RFC. A per-RFC patch series keeps review, bisection and rebasing tractable.
- **Clients must run our verifier and lists.** Unlisted keys give a client `NO VERDICT` unless it keeps them with Lean or passes `--unkept` [up] `upstream:README.md:126` and `upstream:AGENTS.md:34`. Our fork is the client our users build.
- **Upstream's agent rules forbid editing sources to change results** [up] `upstream:AGENTS.md:29`. Every change must therefore be a reviewed design change, traceable to an RFC, never an expedient patch.

## Goals / Non-goals

**Goals.**
- Every line we change in upstream is attributable to one RFC and one patch.
- A new upstream version can be adopted in days, with a written impact map, not weeks of archaeology.
- The fork's Rust client builds stay byte-reproducible, as upstream's are (`SUMS`; `./build.sh sums` [up] `upstream:build.sh:81-85`).
- License obligations of upstream and of Ultra are met in every artefact we publish.

**Non-goals.**
- Contributing back. Upstream takes none. If upstream later accepts contributions, a new RFC decides what to offer.
- Maintaining upstream's listed keys or specs that we do not use. The fork keeps them byte-identical, but can't use the verifier programs that upstream ships for them (risk 6).

## Design

### 1. Repositories

| Repository | Holds | Mounted as |
|---|---|---|
| `NemoFlash` (this one) | spec, RFCs, research, tools, CI, agent context, run manifests (not run data) | — |
| `flashprove-ultra` (fork of `anthropics/FlashProve`) | upstream tree + our patch queue | `third_party/flashprove` (git submodule, pinned by commit) |

The submodule is added once RFC 0002 is accepted:

```
git submodule add -b ultra/0.20.0 <fork-url> third_party/flashprove
git -C third_party/flashprove checkout <fork-commit>
git add .gitmodules third_party/flashprove
```

The submodule's commit is the **fork pin**. `configs/flashprove-limits.json` keeps the **upstream pin** (`upstream_commit`). CI checks that the fork branch's merge base with upstream equals the upstream pin (§6).

### 2. Branches and tags in the fork

| Name | Meaning |
|---|---|
| `upstream/main` | a mirror of `anthropics/FlashProve` main, fast-forward only, never committed to |
| `upstream/v0.20.0` | a tag on the pinned commit `c0b90132…` |
| `ultra/0.20.0` | **our working branch**: the upstream pin plus the patch queue, linear history |
| `ultra/0.20.0-rfcNNNN-<topic>` | a short-lived topic branch for one RFC's series, rebased onto `ultra/0.20.0` before merge |
| `nemoflash-v<semver>+fp0.20.0` | a release tag on `ultra/0.20.0`, the version a client builds |

**History is linear.** Merges are fast-forward after rebase. A patch series that lands is never rewritten on `ultra/<version>`. Corrections are new patches.

### 3. The patch queue

Each RFC that changes upstream owns one **series**: a contiguous run of commits on `ultra/<version>`. Every commit message begins with a tag:

```
[rfc0005 2/4] hybrid: widen Scan.ok to heads <= 512, members <= 32

Why: Ultra's Mamba-2 has 256 heads in 8 groups (32 a group); Scan.ok
requires heads < 256 (lean/KL/MixScanRules.lean:22) and the text walk 16 a
group (lean/KL/DslWalkFloats.lean:109). Re-proves MixScanTop.members_lt.
Touches: lean/KL/MixScanRules.lean, MixScanTop.lean, DslWalkFloats.lean
Tests: lean/tools/check.sh (134 min); tests/takes.py; tests/hybrid_shapes.py
NemoFlash-RFC: 0005
```

Rules:
1. **One concern per commit.** Lean, Python and CUDA changes to the same bound may share a commit only if splitting them would leave a commit that fails `start.py test`.
2. **Every commit builds and passes `python3 start.py test`** (30 min on 12 cores [up] `upstream:README.md:97`). Lean commits also pass `bash lean/tools/check.sh` before the series merges (134 min [up] `upstream:lean/RUNS.md:222`), not necessarily per commit.
3. **Versions are raised.** A change to a function or its rules raises the numbers `functions/versions.py` names. Upstream requires this: "functions/versions.py says which numbers to raise, among them the tag of digests" [up] `upstream:ARCHITECTURE.md:62`. This keeps our keys from colliding with upstream's under the same digest tags.
4. **Upstream's "where to change what" is followed in full** [up] `upstream:ARCHITECTURE.md:61-65`. A model change touches `functions/`, `statement/`, `spec/semantics/`, `reference/` and Lean eval/rules together, or not at all.
5. **The series index.** A file `NEMOFLASH.md` at the fork's root lists, for each series, its RFC, its commit range, the upstream files it touches and the tests it adds. It is the fork's only top-level addition besides NOTICE changes.
6. **No change to listed upstream keys or their files** (`client/kits.txt` entries, `run/plans.sums`, `run/lean.sums`, `readable/Sets`). Our keys are *added* beside them (RFC 0011).

Planned series, in landing order:

| Series | RFC | Areas |
|---|---|---|
| 1 | 0002 | `NEMOFLASH.md`, NOTICE, CI config |
| 2 | 0004 | `statement/source.py`, `functions/menu/look.py`, `run/convert.py` LISTED, `examples/nemotron-ultra.model` |
| 3 | 0007 | `functions/hybrid/takes.py`, `spec/TAKEN.md`, planner checks |
| 4 | 0005 | `lean/KL/MixScan*.lean`, `DslWalkFloats.lean`, `functions/hybrid/takes.py`, `scan*.cu` audit |
| 5 | 0006 | `lean/KL/MixExperts.lean`, `functions/hybrid/takes.py`, `experts*.py`/`.cu` |
| 6 | 0009 | `prover/program.cpp` room, `functions/exact/takes.py` ROOM, `start.py`, `run/setup.py`, `run/long/fit.py` |
| 7 | 0008 | `functions/hybrid/experts_frame.py` gains and clamps (if needed) |
| 8 | 0012 | `run/write.py` settings for Ultra |
| 9 | 0010 | `examples/ultra-bf16*.{model,constraints,par}` |
| 10 | 0011 | client lists, `readable/` sets for our keys |

### 4. Moving to a new upstream version

1. **Detect.** `upstream/main` gains commits. The `upstream-sync` workflow (`.claude/workflows/`) diffs the old and new upstream and writes an impact map:
   - files changed per area;
   - our series that touch them;
   - limits in `configs/flashprove-limits.json` whose cited lines moved or changed;
   - RFC citations that went stale.
2. **Decide.** A maintainer decides whether to move. **Default: move only at a milestone boundary** (SPEC §9), never during M2–M3, so that one keep campaign is not invalidated mid-flight.
3. **Branch.** Create `ultra/<new-version>` from the new upstream commit.
4. **Replay.** Replay the queue series by series (`git rebase --onto` or `git am` from `format-patch`). Conflicts are resolved in the series' own commits, with the commit message updated.
5. **Re-verify citations.** Every `upstream:path:line` in `configs/flashprove-limits.json` and in the RFCs is re-checked against the new tree. Moved lines are updated; changed meaning reopens the RFC.
6. **Re-run the test ladder** (RFC 0014) to the rung the previous version reached.
7. **New keys.** Re-plan, re-keep and re-commit. Old keys, commitments and proofs **are not carried over**; they stay valid only under the old fork tag (§5).
8. **Bump pins.** Update `upstream-pin` in every RFC touched, `upstream_commit` in the limits file, and the submodule.

### 5. What never carries across versions

| Artefact | Carries? | Why |
|---|---|---|
| Verifier keys, prover keys, index records | **no** | programs and digests are tagged by versions [up] `upstream:ARCHITECTURE.md:62` |
| Commitments, commit proofs, links | **no** | the commit key names the generator's number and the layout digest [up] `upstream:ARCHITECTURE.md:16` |
| Lean keeps and seals | **no** | they are of a key's files |
| Proofs | **no** | of a key |
| Our patch series | yes, replayed | |
| Calibration data (RFC 0008), evaluation data (RFC 0013) | yes, if the function's arithmetic is unchanged; otherwise re-measured | |

Each release tag therefore names one upstream version, one fork commit and one set of keys. Clients pin all three.

### 6. CI for the fork

| Job | Trigger | Runs | Budget |
|---|---|---|---|
| `lint` | every push | `NEMOFLASH.md` series index matches `git log`; commit-message tags; merge base equals the upstream pin | 1 min |
| `quick` | every push to `ultra/*` | `python3 start.py test` | 30 min on 12 cores [up] `upstream:README.md:97` |
| `sums` | release tags | `./build.sh sums`, compared with the fork's `SUMS` | ~20 min |
| `lean` | series touching `lean/` | `bash lean/tools/check.sh` on P2 | 134 min, 38 GB [up] |
| `slow` | weekly on `ultra/*`, P2, job by job | `tests/slow.sh` | ~16 h, 64 GB [up] `upstream:tests/README.md:6`; upstream says it "has not ended whole in one run" [up] `upstream:spec/LIMITS.md:122`, so we run and record it job by job |
| `gpu` | by hand | `tests/suite/run.sh short\|cards` on P3, then P1 | RFC 0014 |

This repository's own CI (`.github/workflows/docs.yml`) checks docs and tools only. It does not build the fork.

### 7. Licenses and notices

Upstream is "Apache 2.0, with exceptions" [up] `upstream:README.md:3`. The exceptions are third-party material that "stays under its makers' terms: THIRD_PARTY.md and NOTICE say what, and licenses/ prints them" [up] `upstream:README.md:152`. Among them:
- values from Llama 4 Maverick, under the Llama 4 Community License;
- values from Nemotron 3 Super, under the NVIDIA Nemotron Model License;
- adapted code (BLAKE2, CUTLASS, CPython parts, and others) [up] `upstream:NOTICE`, `upstream:licenses/`.

Rules for the fork:
1. **Keep every upstream notice unchanged.** Our fork redistributes Maverick-derived values, so the Llama 4 Community License's attribution ("Built with Llama" [up] `upstream:README.md:5`) continues to apply to the fork as distributed. We remove none of it.
2. **Our patches are Apache-2.0**, copyright their authors, with an `SPDX-License-Identifier: Apache-2.0` head on new files, as upstream does [up] `upstream:functions/hybrid/model.py:2`. Changes to files under `third_party/` stay under that work's licence, whatever a head says [up] `upstream:NOTICE:11`.
3. **Complete Nemotron 3 Ultra's attribution.** Upstream already lists "Nemotron 3 Ultra (NVIDIA; OpenMDW-1.1)" in `THIRD_PARTY.md`, for 17 constants that may depend on it [up] `upstream:THIRD_PARTY.md:18`. Its `NOTICE` has entries for Llama 4 Maverick, Nemotron 3 Super and Gemma 4 only, and `licenses/` has no OpenMDW text [up] `upstream:NOTICE:18-28`, `upstream:licenses/`. When the first series that depends on Ultra's values lands (series 2), the fork:
   - widens the `THIRD_PARTY.md` row to name what now depends on Ultra: its sizes and names, the source text, and fitted gains (RFC 0008);
   - adds a `NOTICE` entry for Nemotron 3 Ultra under OpenMDW-1.1;
   - adds `licenses/OpenMDW-1.1.LICENSE` with its source in `licenses/SOURCES.tsv`.
4. **No weights, tokenizers or configs in the fork.** Upstream: "No weight, tokenizer, template or configuration file is here. The user fetches these" [up] `upstream:THIRD_PARTY.md:12`. Our pinned config copies live in this repository's `configs/`, with their source and license named in `configs/README.md`.
5. **Published artefacts** (commitments, verifier keys, fitted constants) are derived from Ultra's weights. Before the first public release, a license review confirms that OpenMDW-1.1 permits publishing them with attribution. Risk 3 below.

### 8. The fork's client lists

Upstream clients take Anthropic's listed keys. Ours take **upstream's listed keys plus ours**, by the same mechanism. A client built from a `nemoflash-v*` tag therefore:
- trusts our list, signed by our release key, in addition to upstream's;
- prints in `--version` both the upstream version and the NemoFlash release;
- is meant to behave byte-for-byte as upstream's on upstream keys. Today it refuses the verifier programs shipped for them (risk 6). The `sums` job checks that the fork's builds are reproducible.

RFC 0011 specifies the lists and the trust statement.

## Soundness, hiding and trust impact

- **No protocol change.** This RFC only organises change.
- **It adds one trusted party:** whoever signs the fork's release tags and lists. Clients that build from our fork trust our list as upstream clients trust Anthropic's [up] `upstream:ARCHITECTURE.md:24` ("they rest on readable/, emit and our lists"). RFC 0011 states this to users.
- **Rebasing is a soundness-relevant act.** A replay conflict in `lean/` or `plan/` may silently change meaning. This is why §4 step 6 re-runs the ladder, and why Lean keep is never skipped on a new version.

## Resource impact

- **Storage.** The fork is about 221 MB with history, 168 MB without (the upstream clone [ours]), plus Lean build caches (24 GB + 13 GB Mathlib [up] `upstream:lean/README.md:46`) on P2.
- **CI per push to `ultra/*`.** About 30 CPU-minutes. A Lean series costs about 2.5 h on P2.
- **An upstream move.** About 1–3 engineer-days for replay and citations [est], plus the full key and keep campaign: RFC 0010 and 0011 budgets, ~1 day of P1 and P2 [est].

## Test and acceptance plan

Accepted when:
1. The fork exists, with `upstream/main`, `upstream/v0.20.0` and `ultra/0.20.0` at the upstream pin. Series 1 (`NEMOFLASH.md`, NOTICE, CI) has landed.
2. `third_party/flashprove` is a submodule at the fork's `ultra/0.20.0`, and CI's merge-base check passes.
3. `python3 start.py test` passes on the fork unchanged. This proves the mirror is faithful.
4. A dry run of §4 on a synthetic "new version" (an upstream commit with a trivial doc change) completes in under one day and leaves a correct impact map.

Implemented when the first RFC series (0004) lands through this process.

**Interim: the queue in this repository (2026-12-20).** The fork repository does not exist yet; creating it, and choosing its name and owner (risk 4), is the maintainers' call. Until then the queue lives here, as `git format-patch` files in `fork/patches/`, with `fork/README.md` describing it. This is alternative 3 below, used as transport only. The fork stays the intended source of truth, and on creation `git am --keep-non-patch fork/patches/*.patch` on `ultra/0.20.0` moves the queue unchanged, after which `fork/patches/` is removed.
- `tools/fork.py materialize DIR` replays the queue on the pin. `tools/fork.py check` replays it and lints it: tags, `NemoFlash-RFC:` lines, contiguous series, the `NEMOFLASH.md` index, listed-key files untouched, no weights or configs added, and every changed Python file compiles. CI runs the check on every push. It covers this RFC's `lint` job; `quick` needs the fork's machine.
- `git am` drops every bracketed prefix of a subject unless given `--keep-non-patch`, which would strip the `[rfcNNNN k/n]` tags. The lint found it [ours].
- Series written: 1 (this RFC: `NEMOFLASH.md`), 2 (RFC 0004) and 3 (RFC 0007). None has run; see each RFC.
- Patches are authored as `NemoFlash maintainers <maintainers@nemoflash.invalid>`, a name that implies no one's endorsement.

## Alternatives considered

1. **Vendoring a snapshot into this repository.** Simple, but it mixes 6,000 upstream files with our docs, loses upstream history, and makes rebases manual diffs. Rejected.
2. **One long-lived fork branch with merges from upstream.** Merge commits hide which of our changes conflicted. Bisection across our series becomes hard. Rejected in favour of a linear queue.
3. **Patches as files (quilt / `git format-patch` directory) in this repository**, applied at build time. Reviewable, but it doubles the source of truth, and tools such as Lean's `lake` and `cargo` want a real tree. Rejected. `format-patch` is still used to replay (§4).
4. **Upstreaming instead of forking.** Impossible: upstream takes no contributions [up] `upstream:README.md:3`.

## Risks and open questions

1. **Upstream moves fast.** v0.20.0 was released two days before this RFC. A move mid-M2 would void keeps in progress. *Mitigation:* move only at milestone boundaries (§4.2).
2. **Upstream renames or re-numbers lines we cite.** *Mitigation:* the `upstream-sync` workflow re-checks every citation, and CI lints the limits file.
3. **OpenMDW-1.1 and published derived artefacts.** *Action:* a license review before M6. Owner: maintainers. Until it is done, publish nothing derived from Ultra's weights.
4. **The fork's name and hosting.** `flashprove-ultra` is a placeholder. *Action:* maintainers choose an organisation and a name before acceptance. The name must not imply Anthropic's endorsement.
5. **Lean build reproducibility across machines** (Mathlib cache). *Action:* pin the `lake` manifest and the Mathlib cache hash in `NEMOFLASH.md`.
6. **The fork can't use the verifier programs that upstream ships for its listed keys.** [ours] Its wider Lean definitions change the tag of the verifier's sources (patch 0025: `FV_SOURCES` from `e53536e0…` to `4b8eff7f…`), and the bundled verifier programs in `proved/programs.sums` carry upstream's tag. So the client says that no program is listed for the key and these sources, and refuses. A client that lowers a program itself with the fork's Lean can still check such a key. It fails closed, and `tests/lowered.py` fails for the same reason. *Action:* write the programs for upstream's keys again from the fork's sources, or limit the fork's client to our keys and say so. Until then, use FlashProve itself for upstream's keys.

## Implementation status

Written; not run in a fork, since the fork repository does not exist yet (#11).
- The queue holds series 1 to 9, 23 commits, in `fork/patches/`. `python3 tools/fork.py check` replays the queue on the pin: 23 commits on c0b9013294, 0 problem(s) [ours].
- `[rfc0002 2/2]` adds the fork's own CI under `.github/` alone: `lint`, `quick`, `sums`, `lean`, `slow` and `gpu` workflows, and `.github/nemoflash/lint.py`, a stdlib copy of `tools/fork.py lint`. The YAML parses and every `run` block passes `bash -n` [ours]. No workflow has run, and the runner labels (`nemoflash-p1`, `-p2`, `-p3`) are ours, to be registered.
- `python3 tools/fork.py submodule` checks a mounted `third_party/flashprove`: its recorded commit, its merge base with the pin, and the lint. Here it prints `MISSING` and exits 3, since the submodule does not exist yet [ours: `tests/test_fork.py`].
- Found while implementing: §3 rule 5 lets the fork add only `NEMOFLASH.md` at the top level, so the lint script lives under `.github/`, not `tools/`.

## References

- Upstream: `README.md` (lines 3, 148, 152), `ARCHITECTURE.md` (lines 16, 24, 61–65), `AGENTS.md`, `NOTICE`, `THIRD_PARTY.md`, `build.sh`, `lean/README.md`, `lean/RUNS.md`
- [docs/SPEC.md](../docs/SPEC.md) §6.1
- [RFC 0011](0011-lean-keep-listing-and-trust.md), [RFC 0014](0014-test-strategy.md)
