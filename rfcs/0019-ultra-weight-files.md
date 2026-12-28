---
rfc: 0019
title: Store direct Ultra BF16 views as full files
status: draft
authors: [NemoFlash maintainers]
created: 2026-12-22
updated: 2026-12-23
depends-on: [0003, 0010, 0011, 0018]
supersedes: []
milestone: M3
upstream-pin: c0b901329435f3060a9b98720529ef1d5575ae69
---

# RFC 0019: Store direct Ultra BF16 views as full files

## Summary

[ours] Let setup write the remaining BF16 views as ordinary files beside the transposed experts. The prover can then read the complete weight tree without also caching every source shard. Keep the entire release and the separately pinned checkpoint from [RFC 0018](0018-reversible-ultra-ingest.md) on disk. This opt-in provider layout leaves [SPEC](../docs/SPEC.md) unchanged.

## Motivation

[up] Setup fills the frame, runs the guard and links `weights/checkpoint` for the cache walker. It attaches two program links separately. See `upstream:run/setup.py:303–325` and `upstream:run/setup.py:332–342`. With `--pin`, the wrapper runs the cache program before starting the prover. A failure stops the launch. The walk follows links, adds files named in the descriptor and resolves paths. It refuses when the sum of allocated file blocks exceeds available host memory. See `upstream:faults.py:155–161,221–228` and `upstream:run/cache.py:40–45,53–69`.

[measured] The following operator receipts come from fork `8910397ad2566173c7a865a3eed2a2d7f176113d`. All paths refer to their respective run directories. The measurements describe inputs to the change.

| Run | Receipt | Observation |
|---|---|---|
| `20261222T084017Z-P2-natconvert-2-job-14102` | `natconvert-14102/transfer.json`, `derived/identity.json` and `conversion.json` | The original and derived sets each span 1,121,078,233,729 logical bytes. They share 217 unchanged files. The 714 local binaries total 1,040,442,245,072 bytes. |
| `20261222T151727Z-P2-natfit-3-job-15031` | `natfit-15031/direct-layout.json` | 949 remaining views of 709 source tensors in 58 shards |
| `15773.8` during `20261222T175451Z-P2-natfeed-2-job-15773` | `natviewref-15773-8/reference.json` | Read and hashed all 60,309,569,536 bytes in those 949 ranges in 23.50 seconds. The substep passed. The parent job later failed in monitoring. |
| `15773.6` in the same job | `natlay-15773-6/verify-layout.log` | Checked the writer links to 225 shards and the configuration file. |
| `20261222T191601Z-P1-natexact-2-job-16134` | `natexact-16134/baseline.log` | The writer allocation had a 2,130,303,778,816-byte (1,984 GiB) memory limit. |

[measured] The independent inventory digest from `15773.8` was `aa5d841df7ba9a0d9818b26eb854452d52c2954cb58803ede41539ee286afb70`.

[est] Counting just the linked checkpoint and the existing binaries gives 2,161,520,478,801 logical bytes. With full allocation this exceeds a 1,984 GiB job by 31,216,699,985 bytes before the layout, tapes and other consumers. This comparison predicts a problem. The stock cache walk decides admission on a live provider.

## Goals / Non-goals

[ours] Preserve every weight bit after RFC 0018 conversion, keep the full input available to the writer, and check the same program and text. This proposal covers only the pinned eight-card, 1,024-position hybrid program. It offers no compression, alternate quantization, new safeguard, new protocol, public weights mode or shorter proof.

## Design

[ours] Series `[rfc0019 1/1]` adds `run/ultra_files.py` and calls it from `run/setup.py`. Default invocations keep their linked layout. Begin with a fresh site. The following is the timed setup command with illustrative absolute paths. The operator must first provide the actual mount layout and private off-machine log.

```sh
python3 run/setup.py /source/derived/checkpoint /operator/keys/prover /site/ultra \
  --pinned /source/derived/derived.sha256 --ultra-files \
  --mark /state/marks --log /external/release.log
```

[ours] Use separate values for every path. For a diagnostic run, pass `--ahead` on **both** the initial call and every resume. Repeat the exact command, including `--pinned`, `--ultra-files`, the same checkpoint and any external `--served` path. Omitting `--ahead` can advance setup into commitments. Keep that diagnostic site separate from the timed setup, which installs its own writer. This profile supports only the stock stand-in safeguard. Both the flag list and the binary inventory exclude a custom safeguard. The source and derived manifest pins are `SOURCE` and `DERIVED` in `run/ultra_ingest.py`.

[ours] In the one-request tools use `--weights converted` for all six manifests and `--rescaled-ultra` for all six captures. Add `--ultra-files` before the command separator for setup capture only. Supply both flags to `one_request.py report` and neither to `one_request.py inputs`. The timing audit requires a fresh setup, absolute `--mark` and `--log` paths and the direct command above. It excludes `--served` and `--ahead`.

[up] The existing `put` writes a contiguous view when its storage has no registered source file or its final stride exceeds one. Transposing an expert stack later registers its own file. The frame records byte offsets, gaps, rooms and block order. See `upstream:functions/exact/frame.py:90–110` and `upstream:functions/hybrid/experts_frame.py:39–51`.

[ours] Validate the three program files, derived file list, checkpoint profile, effective frame, all 225 mappings and each tensor's storage pointer. Clear only the filler's initial source lookup before calling its ordinary `fill`. The tensors retain their storage. Subsequent expert registrations stay in place. Run the existing guard. Require the exact descriptor, roster, lengths and three ordered SHA-256 inventories for direct views, existing binaries and text. The direct inventory hashes ASCII rows `<lowercase digest>  weights/<view name>\n` in ascending name order. The pins are `PROGRAMS`, `PROFILE`, `DESCRIPTOR`, `NAMES`, `DIRECT_PIN`, `BINARY_PIN` and `TEXT_PIN` in `run/ultra_files.py`. Require regular payload files with one link, nonzero length and `st_blocks * 512 >= st_size`. These checks cannot establish separate physical extents. Only a complete tree passes without a checkpoint link.

[ours] Require a matching site record, lock the opt-in site before updating marks or logs, and reject partial step markers. Validate any separate writer's ownership, executable and 226 checkpoint links. Reread completed weights on resume. Recheck the copied `proof.jsonl`, `0/setup.jsonl` and `0/guard.setup.jsonl` and resolve both tape links. The operator separately compares the tape contents. An observer must validate the original release, including the 15 originals whose derived counterparts were rewritten. The setup's derived pin alone cannot do this.

## Soundness, hiding and trust impact

[ours] **The protocol, constraint system, Lean definitions and theorems are unchanged.** No new Fiat–Shamir input or error allowance is proposed. The representation affects provider completeness and which files feed the prover. Byte equality and the absence of an external reference are test obligations. The layout check is additional provider code. No client trusts it as a substitute for a kept verifier or witnessed commitment.

[ours] Repeat planning and compare the model, parameters, constraints, executable fingerprints, spec check, lowering, Lean keep and hiding checks. Reconstruct the public kit independently from public index records and compare all files and seals. Each fresh site needs its own native weight and safeguard commitments and their proofs. Establish both identities independently before asking. Retain the release and derived identities in the operator record. Keep the private tree, marks and raw output on the provider. A matching file digest proves neither a reply nor the association of a remote commitment with NVIDIA's release.

## Resource impact

[est] Before the tapes the expected input tree contains 1,663 binaries totaling 1,100,751,814,608 bytes plus a 525,883-byte descriptor. With 4 KiB rounding per file the allocation estimate is 1,100,754,100,224 bytes. This is a cache input estimate. It excludes the writer, working memory, runtime allocations, commitment trees and transient copies. The extra 949 writes, full reads and resume checks cost time. Their live wall times are unknown.

[up] The stock hybrid disk check uses a 225 GiB conversion allowance. It also accounts for the writer, index and plan-dependent keep, skipping applicable completed or supplied components. See `upstream:run/setup.py:92–97`, `upstream:run/setup.py:345–348` and `upstream:run/setup.py:1360–1370`.

[ours] The 714 existing files already exceed 225 GiB. Storing the remaining views adds 60,309,569,536 bytes. Raise the conversion allowance to at least 1,026 GiB while `private/weights` is absent. On resume with finished weights preserve the existing 225 GiB check. The fork's hybrid keep allowance is `20 + (1230 * n // 2**34)` GiB without the upstream cap. See `run/setup.py` at `23533063368f5e9a627ba44c50f2dce65a63660d`, functions `kept_gib` and `linked`, and the final `due` calculation.

[measured] Run `20261222T124947Z-P1-natindex-1-job-14638`, `natindex-14638/plan-receipts/result.json`, recorded 260 commit instructions and a largest domain of 2³⁴ in `0/setup.jsonl`. A separate read of the three exact programs in step `16316.3` confirmed those counts and the absence of `0/twin.jsonl`. Its receipt is `natfloor-16316-3/floor.json`, SHA-256 `875ea8dc62139238acf231e32a0cd69fd379668c98eeabfb2fa02c8ef59ecd7d`. Both plans used the parent revision `8910397`.

[est] The formula gives 1,250 GiB of keep for that domain. A fresh site with no `0/twin.jsonl`, a fresh index and a local writer needs at least 1,026 + 1,250 + 210 + 730 = 3,216 GiB (3,453,153,705,984 bytes) free at the check. Linked plans can add another 625 GiB at this size. Linking here means a relationship between programs, independent of how the weight files are stored. Provision room beyond the floor and separately for the original, revised shards, tools and marks. A diagnostic `--ahead --served` run omits the keep, index and writer charges. Its measured space cannot establish the peak of full setup.

[up] The dry loader counts reads by canonical path and byte range. The pinner can register a shared read-only mapping directly. See `upstream:prover/long/needs.cpp:71–77,115–127`, `upstream:prover/pinners.cpp:48–74` and `upstream:prover/files.h:112`. [ours] Compare the weight walk and proof load against their respective live memory checks. Adding every file to a fit that already counts weight pages can double count memory. Disk capacity, the allocation's RAM limit and available RAM at launch are different quantities.

[up] Keep the site and marks on distinct local disks that honor sync, exclude them from backups and snapshots, use encrypted storage and keep the release log off the machine. See `upstream:guide/provider.md:18–21` and `upstream:faults.py:90–96`.

## Test and acceptance plan

[ours] Follow [RFC 0014](0014-test-strategy.md). Run `python3 tools/check_docs.py`, `python3 -m unittest discover -s tests -v` and `python3 tools/fork.py check <checkout>`. In the fork run `python3 -I -B tests/ultra_files.py` and `python3 -I -B tests/ultra_ingest.py`. Require unchanged default behavior, except for the site-record checks below, and refusal of miniature, altered, aliased or incomplete inputs. Keep the upstream ladder including `python3 start.py test` separate from this targeted test. No bound is widened here.

[ours] One default does change. The site record is now also read without `--ultra-files`, so an ordinary setup refuses a `site.json` that is a symbolic link, and finished weights without a site record.

[ours] For the full-size rung, complete the following in order.

1. Reproduce the release hashes, reversible conversion, program and frame. Pass `--ahead` twice on the same recorded site. Require equal contents on fresh setup and resume. Independently compare every materialized range, all existing binaries and text, actual tape targets and program copies. Check actual allocated blocks and stock cache membership. No checkpoint shard may appear in that weight walk.
2. Keep the normal and slow fits, guard, swap, storage, memory and card checks. Measure the live cache walk and the writer on the intended filesystem. Test small read-only file mappings on H200. Record setup and padding separately.
3. On the durable provider run fresh setup with the normal writer and the required marks and release log. Prove one real request, verify independently with the kept client and report proof validity, reply score and exact client verdict separately. Retain proof bytes, wall times and an unproved control on the same request, site, member and layout. The single request is a demonstration. [RFC 0014](0014-test-strategy.md) rung 6 and SPEC S1 still require the separate 30-reply evaluation and its other acceptance checks.

## Alternatives considered

[ours] The default linked tree retains source dependencies and remains the compatibility control. Limiting the walk to selected ranges would change the cache policy and still require precise page accounting for shared mappings. This design retains the stock walk. Shortening a file, changing a numerical check or removing a referenced input would invalidate the comparison.

## Risks and open questions

1. **Provider engineer.** Measure live RAM with the setup, cache and writer active. A smaller file list cannot establish that the prover fits.
2. **Storage operator.** Confirm usable encrypted local capacity, independent marks, sync and retention before creating a live site. [up] The filesystem check in `upstream:faults.py:90–96` rejects named network filesystems. It does not reject tmpfs. [ours] Limit any tmpfs setup to a disposable `--ahead` diagnostic. Check swap and the kept plan separately before that run. Record whether the cache walker sees the real job memory limit. A result in job memory cannot establish disk-backed feasibility.
3. **Verifier engineer.** Compare all program digests and kept verifier files across the two builds. Stop and investigate any difference before using a new release identity.

## Implementation status

[measured] The 27th patch makes fork commit `23533063368f5e9a627ba44c50f2dce65a63660d` on parent `8910397ad2566173c7a865a3eed2a2d7f176113d`. The child tree is `2c5cfee58cfa3f1f63b626e98c81454be6913895`. In allocation `20261222T194126Z-P2-natahead-4-job-16316`, the main job used the parent. Separate Linux step `16316.2` ran the child's `tests/ultra_files.py` (18 tests) and `tests/ultra_ingest.py` (7 tests). The log is `natuflinux-2-first.log`. Step `16316.1` lacked the test output directory, recorded in `natuflinux-1-first.log`. Both steps used the same child source. The targeted checks establish neither full conversion in this layout nor end-to-end proving.

[measured] CPU run `20261222T202419Z-P3-natpredense-1-job-16613` matched all 9,650 tracked files of the child and rechecked the model, constraints, parameters and verifier binaries. See `natpredense-16613/child-identity.log`, `child-check.log` and the sealed `results.sha256`. That preflight ends before the full weight transfer.

[measured] CPU run `20261222T222520Z-P2-natdense-1-job-17438` used the child on mi355x-02 with 128 logical CPUs, 2,816 GiB of RAM and no GPU. For the 1K, eight-slot key, `--ahead --ultra-files` took 36 min 41.91 s on a fresh site and 3 min 6.06 s on the same site. The two payload audits took 5 min 59.25 s and 5 min 58.49 s. Both rehashed 232 original files and 15 derived shards, compared the 949 direct files against BF16 ranges in 58 shards, and matched 714 converted binaries and three text files. See `natdense-17438/native-ahead-{fresh,resume}.time`, `bind-{fresh,resume}.time`, `payload-{fresh,resume}.json` and `bound{,-resume}.json`.

[measured] In the same run, `natdense-17438/cache-{fresh,resume}.json` counted 1,670 files occupying 1,100,981,129,216 allocated bytes on both passes. Compared with the 2,161,749,893,120 bytes in `natahead-16316/cache-measure.log` from `20261222T194126Z-P2-natahead-4-job-16316`, that saves 1,060,768,763,904 bytes. Both tests used tmpfs. With the checkpoint and site resident there, the new walk still exceeded the available memory reported in the CPU job. The six separate dry runs in `natdense-17438/report-*.log` estimate placement only. Live admission on disks, a commitment and a reply proof remain separate checks.

[measured] Slurm marked job 17438 **FAILED**. The CPU command exited 0 and the resource sampler exited 1 when the home directory reached its quota. Treat its process peak as incomplete. See `natdense-1-17438.log`, the terminal line of the run manifest, `natdense-17438/call.exit` and `counters.jsonl`. All 472 files matched `natdense-17438/results.sha256`, whose SHA-256 is `c9e6c8f2eb95ce94e00d27fec07530915ddb0cf1fc7ff6bdb84695317ed96ad8`.

## References

- [RFC 0003 on hardware](0003-hardware-platform.md), [RFC 0010 on keys](0010-ultra-specs-and-keys.md), [RFC 0011 on trust](0011-lean-keep-listing-and-trust.md), [RFC 0018 on ingest](0018-reversible-ultra-ingest.md).
- [FlashProve at the pinned revision](https://github.com/anthropics/FlashProve/tree/c0b901329435f3060a9b98720529ef1d5575ae69).
- [Pinned NVIDIA release](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16/tree/77df655d5e9f8362164ed14dd8b48f8bce657498).
