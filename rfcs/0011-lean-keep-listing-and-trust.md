---
rfc: 0011
title: Lean keep, listing and trust distribution
status: draft
authors: [NemoFlash maintainers]
created: 2026-12-20
updated: 2026-12-20
depends-on: [0002, 0010]
supersedes: []
milestone: M3
upstream-pin: c0b901329435f3060a9b98720529ef1d5575ae69
---
# RFC 0011: Lean keep, listing and trust distribution

## Summary

Each Ultra key (`ultra-bf16`, and the four length keys of `ultra-bf16-8K`) gets the same treatment upstream gives its listed keys:
- Lean's verifier `klv` keeps the key's schedules and index records, with `--hiding`;
- the three seals pass;
- `klq` (or `klr` for a set) checks the prover's plans;
- `run/kit.py make` audits the PK;
- the key is entered in the eight files through which an upstream client recognises a listed key.

A client built from our fork then gives verdicts "with Lean" on our keys without keeping them itself. A client that does not want to trust our lists can make and keep the key itself, or run `--unkept` and get a marked verdict. Releases are signed: one signed manifest binds the fork commit, the VK digest, both commitments, the TEXT digest and the Lean digests. The manifest names a voucher for the weights, because no proof names the model [up: `README.md:18`].

## Motivation

- **An unlisted key gets no verdict by default.** Upstream refuses keys that are neither listed in `client/kits.txt` nor kept by Lean [up: `client/src/road/unkept.txt:1-2`, `run/README.md:145`]. "Checks give NO VERDICT on such a key unless you made and kept all of it yourself … --unkept goes on with a mark" [up: `run/README.md:145`]. S2 (`docs/SPEC.md` §3.3) needs our keys kept by Lean, and the release (M6) needs a client to reach a verdict without a day of keeping.
- **Trust in the key's maker.** Lean's keep is what moves the planner, Derive and Index out of trust for soundness. Upstream excludes Derive and Index from the keep and says "Clients' listed files pass no keep; they rest on readable/, emit and our lists" [up: `ARCHITECTURE.md:24`]. Listing our keys therefore makes **us** the party whose lists a client trusts, in the place Anthropic holds for upstream keys. This RFC writes down exactly what that trust covers.

## Goals / Non-goals

**Goals**
1. A procedure, step by step with commands, that takes one Ultra PK to "kept, sealed, made, listed" on P2 (and P1 where cards are needed).
2. The exact set of upstream files our fork changes to list a key, and what each one means.
3. A signed release format and a client verification procedure, both for clients with our fork and for clients without it.
4. A threat analysis of the new trust we introduce.

**Non-goals**
- Widening Lean predicates. That is RFCs 0005, 0006 and 0007, and the `lean-bound-change` skill.
- Changing what `klv` proves. We add no axiom and no `sorry` (AGENTS.md).
- Listing keys in upstream's tree. Upstream listing is a later conversation with the maintainers (RFC 0017).

## Design

### 1. The Lean programs and what each one checks

| Program | Checks | Source |
|---|---|---|
| `klv keep` | The schedules and index records of a PK. It ties them to spec and parameters; `--hiding` checks Lean's prover for completeness and zero knowledge | [up: `lean/README.md:59`, `run/README.md:145,150-155,171`] |
| seals (`klv seal`, and `klo seal` for the weights' commit proof) | The seals of the indexes | [up: `lean/README.md:59,62`] |
| `klq` | The prover's plans, for completeness and zero knowledge | [up: `lean/README.md:60`] |
| `klr` | That several lengths stand on one commitment (needed for `ultra-bf16-8K`) | [up: `lean/README.md:61`] |
| `spec-check` (lean-spec) | The validity checks of a description. Clients do not call it | [up: `lean-spec/README.md:15`] |
| `lean.py beside` | What the theorems ask of texts and counts for the sites of a group; setup calls it before commitments, up to 30 min per lone PK | [up: `run/README.md:170`] |

Each length key, total program and twin has its own schedule digest and kept file [up: `run/README.md:164`]. So `ultra-bf16-8K` is four keeps and one `klr`, not one keep.

### 2. Procedure for one key

All steps run under `nohup` with a log and a manifest (RFC 0016), one heavy run at a time [up: `AGENTS.md:16-25`].

| # | Machine | Command | Upstream cost | Ultra budget [est] |
|---|---|---|---|---|
| 0 | P2 | `python3 run/lean.py build` (once per fork commit that touches `lean/` or `readable/`) | 3 h on 46 cores, 38 GB, 45 GB disk; run nothing beside it [up: `run/README.md:154`] | same; independent of model size |
| 1 | P2 | `./fp index MODEL CONSTRAINTS PAR KEYS --cards` (or `--from SITE/public` on CPUs) | — | planning per RFC 0010: 1.5–2.5 h, 150–300 GB |
| 2 | P2 | `python3 run/lean.py keep PK --own --hiding` (ahead of `make`) | hidden-bf16 on Super: keep 1,710 s, 52 GiB; three seals 158 s, 19 GiB [up: `lean/RUNS.md:116`] | ≤ 3 h, ≤ 200 GiB per call |
| 3 | P2 | `klq` on the plans (for the 8K set, `klr` with plans) | hidden-bf16: 3,401 s, 79 GiB [up: `lean/RUNS.md:116`]; 8K hidden length keys `klr` 2,422–2,536 s, 67–69 GiB [up: `lean/RUNS.md:102-107`] | ≤ 3 h, ≤ 200 GiB |
| 4 | P1 | `python3 run/setup.py CHECKPOINT PK SITE` (commit, index records) | — | RFC 0016 runbook |
| 5 | P2 | `python3 run/lean.py keep PK --own --index-records SITE/public/keep --hiding` (behind the index records) | keep stops without records; a later call goes on [up: `run/README.md:145,164`] | ≤ 1 h |
| 6 | P1 or P2 | `python3 run/kit.py make PK SITE/public VK` | audits programs, tests proof size, compares verifier programs, checks each index record [up: `run/README.md:146`] | ≤ 1 h |
| 7 | P2 | `spec-check` and `extra-check` on the key's description (optional at M3, required at M6) | ran upstream on the listed pins, not on all; no client calls it [up: `lean/RUNS.md:46,139`] | up to 600 GiB at 8K (`docs/SPEC.md` §6.8) |
| 8 | P2 | `readable/` emit for the key (`keep --text`, behind `build --checked`) | 20–60 min, 20–100 GB per key; hidden 90–150 min, 120–200 GB [up: `run/README.md:156`]; emit takes up to 200 GB and adds 20–150 min per key [up: `guide/performance.md:55`] | 2–4 h, ≤ 250 GB |

The budgets for steps 2–3 and 8 scale upstream's hidden-bf16 figures by Ultra's larger program at 60 layers. They are estimates; RFC 0009 and the first M2 toy keeps measure them. P2's 1.5 TB of RAM holds any one of these calls with room to spare, and the rule of one heavy run at a time holds on P2 too.

**Gate.** A key is "kept" when steps 2, 3, 5 and 6 end with exit 0 and their last lines name the key. Step 7 joins the gate at M6. RFC 0016's manifest records each last line verbatim.

### 3. Listing: the files our fork changes

To list a key, upstream names `readable/` and the three lists [up: `ARCHITECTURE.md:65`]; the client and run code read five more files. Our fork adds our lines to all of them, in one patch per key named `list-<key>` in the patch queue (RFC 0002):

| File | Line we add | Who reads it |
|---|---|---|
| `client/kits.txt` | `<published.folder_sum of VK> ultra-bf16 for Nemotron 3 Ultra` (form: digest, name; not a SHA-256) [up: `client/kits.txt:1-8`] | `run/ask.py:178`, `run/call.py:484`, `run/index.py:178` [up] |
| `plan/pinned.py` | `PINS["ultra-bf16"] = (<pin>,)`, and four pins for `ultra-bf16-8K`: the pin of each batch program once klv keep has passed it [up: `plan/pinned.py:3-5`] | `run/lean.py build` prints the pin and whether it is listed [up: `RESULTS.md:46`] |
| `run/plans.sums` | the PK's `plan` line (sums of programs and schedules, kit, name, auditing-code sum, bits, pins), written by `run/published.py` [up: `run/plans.sums:1`] | `make`, `setup` [up: `run/README.md:145,148`] |
| `run/lean.sums` | the digests `keep --text` and `offer` write for the plan (kept, own, seal, small) [up: `run/lean.sums:1-5`] | `take`, `accept` [up: `run/README.md:157-158`] |
| `plan/compiled.txt` | the schedule head digest and set, key and role whose circuit emit compiles [up: `plan/compiled.txt:1`] | emit |
| `plan/written.txt` | the verifier program's digest and emit's labels [up: `plan/written.txt:1`] | `keep --text` [up: `run/README.md:150`] |
| `client/src/road/labelled.txt` | `digest index <label>`, as `python3 -m plan.written PK` prints [up: `client/src/road/labelled.txt:1`] | the client road |
| `client/src/road/edges.txt` | `1024 score 1 null <text digest> # ultra-bf16`; for 8K only after RFC 0013 has calibrated bars past 1K | the client: an unlisted text has bars up to 1,024 tokens alone, marked unread [up: `client/src/road/main.rs:416-417`, `guide/scores.md:9`] |

`edges.txt` is not in `docs/SPEC.md` §6.8's list. It is needed: without a line there, inexact replies past 1K have no bars, so only exact replies pass [up: `run/README.md:122`, `guide/your-model.md:57`].

The upstream lines stay byte-identical. Our lines are appended in a block that a comment `# NemoFlash keys` marks (not in `plan/written.txt` and `client/src/road/labelled.txt`, which take no comments), so `upstream-sync` merges stay mechanical.

**`readable/` and `readable/check.sh`.** Emit writes the clients' listed files from `readable/` [up: `run/README.md:150`]. The check of `readable/` itself takes "over a day, 1 TB" and upstream has **never run** it [up: `run/README.md:156`].
- Our fork changes `readable/` only where RFCs 0005–0007 widen a bound.
- At M6 we run `bash readable/check.sh` once on P2 (≥ 1.5 TB RAM), on a clean tree without builds, as it requires [up: `run/README.md:156`], and publish its log.
- If it does not finish in 72 h or exceeds RAM, the release says so in its trust statement, and clients rely on `keep` (§5, path B) for the same assurance.

### 4. Release signing

A release is the tag `nemoflash-vX.Y.Z` on the fork. It carries `RELEASE.json`:
- the fork commit and the upstream pin;
- the model id and revision (`nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16@77df655d5e9f8362164ed14dd8b48f8bce657498`);
- for each key: the VK digest (FlashProve's own sum, not a SHA-256), the PK `plans.sums` line, the `lean.sums` lines and the pins;
- for each site: the weights commitment, the safeguard commitment, the TEXT digest and the index-record seals;
- the voucher statement (below);
- the `readable/check.sh` outcome.

The file is signed with `ssh-keygen -Y sign -n nemoflash-release` by a release key held offline. The tag is signed with the same key. The public key is published in three independent places: the fork README, this repository's `SECURITY.md`, and the release notes.

Nothing in `SITE/private` and no PK is published. The PK holds the provider's prover key, and a client never needs it [up: `run/README.md:55`].

**Vouching for weights.** "Someone trusted who sees them committed must vouch for the weights, since crafted ones pass any greedy reply at a score above 0" [up: `README.md:18`]. A voucher:
1. checks the checkpoint's file digests against the Hugging Face revision;
2. watches `run/setup.py` commit those files on P1, or re-runs the commit from the same files and compares commitments;
3. re-derives TEXT with `run/ask.py HOME --remake CHECKPOINT` [up: `run/README.md:98`];
4. signs a statement that names the commitment, the TEXT and the revision.

At M6 the voucher is a named maintainer. An independent party is a goal, not a gate. Clients who trust no voucher open their HOME with `--vouched nobody` and pass only exact replies [up: `guide/scores.md:73`].

### 5. How a client verifies

**Path A: with our fork (default).**
1. Fetch the tag, check its signature, build the client.
2. Take VK, commitments and digests from `RELEASE.json`, never from the provider [up: `run/README.md:98`, `AGENTS.md:29-34`].
3. `run/call.py HOME open URL TOKEN WEIGHTS SAFEGUARD VK TEXT [--vouched WHO]`.
4. Build Lean with `run/lean.py build --klv` (accept, 0.9 MB fetched; bf16 9.5 MB) [up: `run/README.md:150,158`].
5. `check.py HOME HOME/got/clients/NAME --show`.

The last line says "with Lean" because the key is listed.

**Path B: without our lists, self-kept.** Build the fork from upstream at the pin and the reviewed patch queue. Stock upstream refuses Ultra's sizes, so it can't make this key.
1. Make the VK digest again from the public texts: `./fp index MODEL CONSTRAINTS PAR KEYS --from SITE/public` on CPUs [up: `run/README.md:140`].
2. Compare it with `RELEASE.json`.
3. Run `run/lean.py keep PK --own --index-records … --hiding` on the PK made in step 1.
4. Open the HOME as in path A.

This costs planning (1.5–2.5 h, 150–300 GB) plus keep (≤ 3 h, ≤ 200 GiB) per key [est], on a ≥ 1.5 TB CPU machine. The client then trusts no list of ours, only Lean, the texts it read and the voucher.

**Path C: `--unkept`.** The verdict carries a mark. It needs explicit consent (AGENTS.md); we document it and never default to it.

## Soundness, hiding and trust impact

- **Soundness.** Keeping does not weaken soundness; it is the step that makes the planner untrusted for soundness in the ROM (`docs/SPEC.md` §7). The listing makes a client skip its own keep. A false line in our lists could make a client accept an unsound key without noticing. That is the central new trust.
- **Hiding.** `--hiding` checks Lean's prover, not the GPU code [up: `run/README.md:171`]. Our claim for a listed key would be "weights hidden, not model kind", and it needs a recorded pass for that key. RFC 0018 has one for the eight-slot key (`docs/SPEC.md` §7).
- **Trust delta.** A client of our fork trusts:
  - (a) our lists, in place of Anthropic's;
  - (b) Lean's kernel and compiler [up: `run/README.md:154`];
  - (c) the `readable/` sources, with or without `check.sh`;
  - (d) the voucher for weights;
  - (e) the release signing key.

  Path B removes (a) and (e) for soundness.

### Threat analysis

| # | Threat | Effect | Mitigation |
|---|---|---|---|
| T1 | We list a VK whose keep never ran or failed | Clients accept proofs from unsound schedules | Gate §2 with logged last lines in the release; path B lets anyone re-keep; CI checks that each listed digest has a manifest |
| T2 | Release key stolen | Attacker ships a fork with a false list | Offline key; signed tag; key published in three places; revocation note in `SECURITY.md` |
| T3 | Provider hands a client VK or commitments | False VK passes any proof [up: `run/README.md:138`] | Clients take them from `RELEASE.json` only (path A step 2) |
| T4 | Provider commits crafted weights | Any greedy reply passes [up: `README.md:18`] | Voucher; `--vouched nobody` fallback |
| T5 | Handed PK proves without masks | Weights leak (provider's loss) | We only take PKs we made [up: `run/README.md:55`]; `own.py PK` after a move |
| T6 | Taken `lean.sums` file is false | "A false one passes any proof" [up: `run/README.md:157`] | `take` only by digests of our signed `lean.sums`; path B avoids `take` |
| T7 | `readable/` differs from what Lean states | Clients' listed files rest on `readable/` [up: `ARCHITECTURE.md:24`] | `check.sh` at M6; if it is not run, the statement says so |
| T8 | Our `edges.txt` bars are set too loose | Dishonest servers pass more often; soundness itself is untouched | Bars only from RFC 0013's pre-registered results; published with their data |

## Resource impact

On P2, per key [est]: build 3 h (once); keep + klq ≈ 4–6 h; emit 2–4 h; spec-check up to 600 GiB peak at 8K. For `ultra-bf16` plus the four 8K length keys, that is ≈ 35–55 P2-hours, plus one `readable/check.sh` of more than 24 h at 1 TB [up: `run/README.md:156`]. Disk ≈ 1 TB on P2 for PKs, emit output and the Lean build. P1 is needed only for step 4.

## Test and acceptance plan

1. **M2.** Keep, seals and klq pass on mini-Ultra toy keys at the bound edges (RFC 0014 rung 4).
2. **M3.** Steps 2–6 pass for `ultra-bf16`. A client built from the fork with the `list-ultra-bf16` patch ends a 30-reply check with "PASSED … with Lean". The same client without the patch ends NO VERDICT.
3. **M3.** Path B is rehearsed once from a clean upstream checkout with the patch queue by a maintainer who did not plan the key. It reproduces the VK digest bit for bit.
4. **M5.** The same for the four 8K length keys, with `klr`.
5. **M6.**
   - `spec-check` passes.
   - `readable/check.sh` is run (or its non-run is stated).
   - `RELEASE.json` verifies with `ssh-keygen -Y verify`.
   - A CI job checks that every NemoFlash line in the eight files matches `RELEASE.json`.

## Alternatives considered

- **Ship unlisted keys and require every client to keep.** This is safer in trust terms, but each client needs ≥ 1.5 TB and hours, which few have. We keep it as path B, not the default.
- **Default to `--unkept`.** This gives a marked verdict and no Lean assurance. Rejected.
- **Sign with GPG or Sigstore.** Both would work. `ssh-keygen -Y` needs no extra infrastructure and is reproducible offline. Open to change at review.

## Risks and open questions

- **Q1.** Does `keep --hiding` finish within 200 GiB at 60 layers? Upstream's hidden-128K/to128K keep peaked at 90 GiB, its klr at 102 GiB [up: `lean/RUNS.md:114`]. To be measured on toys in M2.
- **Q2.** Does `readable/check.sh` fit in 1.5 TB? Upstream only states "1 TB" and never ran it [up: `run/README.md:156`].
- **Q3.** Can bars past 1K be listed for our 8K text from our own calibration, or only exact replies pass at 8K? This depends on RFC 0013's sample sizes.
- **R.** Upstream changes the list formats in a version bump; the `upstream-sync` workflow catches it.

## Implementation status

**No Ultra key is listed.** The proof of 2026-12-24 rests on a key of our own that Lean kept, and clients get "an unlisted verifier key" in the last line.

Tools written, not run on a key.
- `tools/release.py` builds `RELEASE.json` (`schemas/release.schema.json`) from §2's gate manifests. It refuses a key whose keep, klq, keep with records or make run is missing, failed, or of another pin or model.
- It prints each list file's lines in upstream's format at the pin, and `check-lists` checks that a fork's list files are upstream's bytes followed by exactly ours [ours: `tests/test_release.py`].
- `sign` and `verify` wrap `ssh-keygen -Y`; ssh-keygen was absent here, so they have not run.
- Patch 0025 binds the lowerer to the fork's Lean definitions and records the fork's own source sums. It changes no list of keys.
- Found while implementing:
  - `client/kits.txt` lists `published.folder_sum`, a BLAKE2b-tagged sum, not a SHA-256 of the VK [up: `run/kit.py:181`].
  - A comment line would break upstream's own tests in `plan/written.txt` and `client/src/road/labelled.txt` [up: `tests/labels.py:9-10,16`], so those two files get no marker.
  - §3 omits `proved/programs.sums`, which clients need for a verdict under a key they do not keep [up: `spec/PROTOCOL.md:168`]; the tool supports it.
  - `run/lean.sums` is tied to one klv build [up: `run/lean.py:122`]. Since series 4 and 5 change `lean/`, our lines need our build named; this is undecided.

## References

- [docs/SPEC.md](../docs/SPEC.md) §6.8, §7
- [RFC 0002](0002-upstream-fork-and-patch-queue.md), [RFC 0010](0010-ultra-specs-and-keys.md), [RFC 0013](0013-score-calibration-and-adversarial-evaluation.md), [RFC 0016](0016-operations-and-provenance.md)
- upstream: `run/README.md` (Client, The verifier key, Lean), `ARCHITECTURE.md:22-33,65`, `lean/README.md:59-62`, `lean/RUNS.md`, `lean-spec/README.md`, `guide/scores.md`
