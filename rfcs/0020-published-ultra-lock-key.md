---
rfc: 0020
title: Commit to Ultra under the published key
status: draft
authors: [NemoFlash maintainers]
created: 2026-12-28
updated: 2026-12-31
depends-on: [0011, 0018, 0019]
supersedes: []
milestone: M3
upstream-pin: c0b901329435f3060a9b98720529ef1d5575ae69
---

# RFC 0020: Commit to Ultra under the published key

## Summary

[ours] Let the full-file layout of [RFC 0019](0019-ultra-weight-files.md) take upstream's `--published`. The weights are then committed under a key that everybody knows, so anyone with the same converted files and prover key should get the same model commitment. It is off unless asked for. The price is that the weights aren't hidden, and that upstream's theorems then cover soundness only. None says that the safeguard or clients' texts stay hidden.

## Motivation

[up] "Two setups of the same files give different commitments, so nobody can make a provider's again from the public files" (`upstream:guide/model.md:31`). A client must trust somebody who saw the commitment being made, or who made it again with the provider's secret key, and upstream has no tool for the second.

[ours] The first proof ([RFC 0018](0018-reversible-ultra-ingest.md#the-first-proof-and-the-comparison-with-the-release)) has that gap. Anybody can redo the rescaling from NVIDIA's files, but not the commitment. That the commitment belongs to those files rests on our run records.

[up] `--published` "commits to public weights under a PRF key that all know, so anyone can make the commitment again. It then hides them no more. The safeguard keeps a secret key" (`upstream:run/setup.py:26`). [ours] RFC 0019's `--ultra-files` refuses every option that isn't on its list, and `--published` wasn't on it.

## Goals / Non-goals

[ours] Allow the two flags together, on the pinned Ultra program only. The default stays the secret key. No new key, program or listed commitment.

## Design

[ours] Series `[rfc0020 1/1]` adds `--published` to the options that `admit` in `run/ultra_files.py` accepts. Upstream's code does the rest. Give the flag on every call for a site:

```sh
python3 run/setup.py /source/derived/checkpoint /operator/keys/prover /site/ultra \
  --pinned /source/derived/derived.sha256 --ultra-files --published \
  --mark /state/marks --log /external/release.log
```

[ours] Two cases are refused:
- **A linked plan** (`0/twin.jsonl`). There setup gives the public key to the root and keeps a secret one for the model's own commitment (`upstream:run/setup.py:793–795,966`), so the model's couldn't be made again.
- **A site that was begun with the other key.** Upstream refuses it too, but only after it may have changed the site's marks and logs. With `--ultra-files` it is now refused before that. This also holds when a site that was begun with `--published` is called again without it.

[ours] The audit of one request (`tools/one_request.py`) and the timing of one stage (`tools/time_stage.py`) still expect RFC 0019's command, and refuse this flag.

## Soundness, hiding and trust impact

- **Hiding, weights:** [up] gone. "The commit proof and links then show the weights and the model's kind" (`upstream:guide/model.md:33`). [ours] Ultra's weights and our rescaling are public. Upstream's rule stands: "Never use --published on secret weights" (`upstream:guide/provider.md:16`).
- **Hiding, safeguard and clients' texts:** [up] "The safeguard, copies and batches keep secret PRF keys for the clients' texts, but no theorem has this case" (`upstream:guide/model.md:33`). [ours] The advice there is plain: "Never use `--published`: it hides no weights, and no theorem hides the safeguard or clients' requests under it" (`upstream:guide/weight-hiding.md:60`) [up]. [ours] So whoever needs a proved statement that prompts, replies or the safeguard stay hidden must not use this flag. The secret key doesn't give one for our proofs either: upstream's theorem is about a prover defined in Lean, and real BF16 provers follow a plan "which isn't shown to hide" (`upstream:guide/what-is-proved.md:149`) [up]. We have only sent public prompts through it.
- **Completeness:** [up] upstream's theorem speaks "of a provider's own commitment under secret PRF keys, so for the published ones only soundness holds" (`upstream:guide/what-is-proved.md:51`).
- **Soundness and binding:** [ours] no change. The programs, the verifier key and what the verifier checks in a proof are the same. Lean's definition ranges over every committer and prover, and doesn't assume a secret key (`upstream:lean/KL/RequestGame.lean:32–40`). The theorem is `upstream:lean/KL/FinalTop.lean:341` [up]. What [RFC 0018](0018-reversible-ultra-ingest.md) says about our key still holds: it isn't listed, so upstream's theorem for the Rust verifier isn't claimed for it.
- **Trust:** [ours] the aim is that a commitment made again replaces our word. That holds only once somebody has made it again. The safeguard's commitment, the verifier key and the digest of the text aren't covered, and a client still needs them from a source it trusts.

## Resource impact

[ours] None by design. The files, the programs and the format of the proofs are the same.

## Test and acceptance plan

1. [ours] In the fork, `python3 -I -B tests/ultra_files.py` on Linux. With the code of the queue through 0027, three of these tests fail.
2. [ours] `python3 tools/fork.py check` and `python3 tools/check_docs.py`.
3. [ours] Done means that a second setup on another machine gives the same model commitment, starting from NVIDIA's files: the rescaling of RFC 0018, the conversion, and the same prover key. [up] Conversion on other cards, libraries or hosts "may give other files" (`upstream:guide/model.md:40`).

## Alternatives considered

[ours] Keep the secret key and publish it afterwards. That would hide no more than this does. [up] There is no tool that makes a commitment again from a handed key (`upstream:guide/model.md:31`).

## Risks and open questions

1. [ours] **Operator:** make the commitment a second time and compare. Nobody has done this yet for Ultra.
2. [ours] **Maintainers:** decide which of the two keys a released commitment uses. This RFC only makes the choice possible.
3. [ours] **Verifier engineer:** find out whether upstream's hiding theorem can be stated for batches over a published commitment.

## Implementation status

[ours] Written as patch 0028. The 20 tests of `tests/ultra_files.py` pass on Linux with Python 3.12 and torch 2.9.1 for CPUs, and three of them fail without the change. The patch as it stands hasn't run on cards.

[ours] The flag itself has run at full size, on 2026-12-27 on eight H200s, before it was a patch: fork commit `23533063368f5e9a627ba44c50f2dce65a63660d` with only the list of admitted options changed, and without the two refusals. The setup finished. It started from weights that were already converted. One proof of eight requests with public texts then passed the client's full check with Lean, all eight exact, with the verdict "PASSED (an unlisted verifier key, the safeguard on trust, state space drops old tokens, and floors and clamps go untold, with Lean, with the proved verifier on all proofs, one by one)". The model commitment was `49179085a94e097b3df0190eb04613770d2c122b2c2561690ede80a385595b5a`. The run's logs are in the public proof archive ([Discussion #71](https://github.com/Lucid-Computing/NemoFlash/discussions/71), `records/eight-replies/`), but it has no RFC 0016 manifest, so it isn't tagged as measured. It made the commitment once.

## References

- [RFC 0011 on trust](0011-lean-keep-listing-and-trust.md), [RFC 0018 on the rescaling](0018-reversible-ultra-ingest.md), [RFC 0019 on the files](0019-ultra-weight-files.md).
- [FlashProve at the pin, `guide/model.md`](https://github.com/anthropics/FlashProve/blob/c0b901329435f3060a9b98720529ef1d5575ae69/guide/model.md).
