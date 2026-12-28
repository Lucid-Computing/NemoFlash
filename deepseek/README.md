# DeepSeek-V4.1-Flash, one proof per answer

One FlashProve proof covers the routed experts' gate, up and down matrix
products across all 40 layers. The Mac checks those products against public
rows, a weight pin, rounding profiles and weight rows from a trusted checker
run on GPUs. The Mac alone cannot verify the answer.

The checker uses the same kind of card and software as the prover. Its walk
through the text recomputes attention, routing, shared experts, activations,
FP8 rounding and scores. It refuses unless every reply token is the model's
own top choice and the choice after the last one is the end token. It writes
`answer.json` with the request, the answer and the digests of the claims that
the proof was made for.

The prover lists sums near rounding boundaries. The checker recomputes
them from weight rows. The closing step checks that each unlisted sum is
farther from a boundary than the assumed float32 error bound.

## Results

The Mac accepted all four proofs on 28 December 2026. The same day the
checker's run was repeated on another machine of ours than the one that made
the proofs, with the same kind of card and driver. It gave the same bits for
all four, and each time the model's choice after the last token was the end
token. The repeat refused a haiku cut after its first line, that cut with the
whole one's claims, and the haiku shown for another request.

| Request | Answer | Reply tokens | Proving on 8 H200s | Mac replay |
|---|---|---:|---:|---:|
| prompt0 · Snow haiku | White flakes drift and fall, / Silence blankets all the earth, / World turns soft and still. | 19 | 413 s | 626 s |
| prompt1 · Is 91 prime? | No, 91 is not a prime number because it equals 7 × 13. | 18 | 245 s | 345 s |
| prompt2 · Who wrote Hamlet? | William Shakespeare wrote Hamlet. | 5 | 203 s | 359 s |
| prompt3 · Capital of Sweden | Stockholm | 2 | 216 s | 350 s |

Proving times exclude writing the answer, both walks and the reused trials,
setup and weight pin. All four Mac checks reused the plan. A fresh replay
of Stockholm took 578 s.

## Make and check one

From the repository root, set `FP` to a clean [FlashProve](https://github.com/anthropics/FlashProve)
clone at `c0b901329435f3060a9b98720529ef1d5575ae69`. The Mac needs only
the first package.

```sh
python3 deepseek/package.py "$FP" out/one
python3 deepseek/package.py --say "$FP" out/say
```

On eight H200s, use the FlashProve build environment and DeepSeek's GPU
software. Set `MODEL` to the authenticated DeepSeek-V4.1-Flash-1214 release
and `WORK` to private scratch space. Use absolute paths. Check the
[space and memory limits](#limits) first.

```sh
export MODEL="${MODEL:?}" WORK="${WORK:?}"
OUT="$PWD/out/said" bash out/say/say.sh
cat out/said/prompt3/said.json
```

The writer compares both walks and numbers the first four answers that
ended on their own. Read `said.json` before setting
`walk="$PWD/out/said/prompt3"` for Stockholm. Use the matching directory.

`say.sh` rejects an answer that is cut off and goes on with the others. Now
run the walk again on a matching card that you control, with authenticated
weights and tokenizer. The last check on the Mac needs this run's files. Set
`prompt` to the exact prompt and `SAID` to the `reply` list in `said.json`.
Do not let the claims change meanwhile. Stop if either command fails.

```sh
KERNELS=theirs LENGTH=42 SAID="${SAID:?}" python3 out/say/walk.py check \
  "$MODEL" "$walk/claims" "$WORK/check" "${prompt:?}"
(cd "$WORK/check" && find . -type f ! -name reads.json | LC_ALL=C sort | xargs sha256sum) \
  > "$WORK/check.sha256"
```

From that card, bring `answer.json`, `scores.npy` and `tokens.npy` from `$WORK/check` and
`$WORK/check.sha256` to the Mac, in one folder `out/repeated`.
For our four stored answers, use `end.sh` instead. It also tries the refusals
above. `SAID_CLAIMS` is the folder with their `promptN/claims` and
`promptN/check.sha256`.

```sh
SAID_CLAIMS="${SAID_CLAIMS:?}" OUT="$PWD/out/ended" bash out/say/end.sh
```

Copy `out/ended/promptN` to the Mac as `out/repeated` and skip `one.sh`. The
walk is `$SAID_CLAIMS/promptN`, and the bundle is the stored proof's folder with
its own receipt. A repeated walk makes no new weight pin or receipt.

For a new answer, run `one.sh` yourself with that walk and a fresh bundle. Ignore the writer's
old `READY FOR closed.sh` message. Keep the claims and printed `ONE_RECEIPT`
with that exact request. For Slurm, submit each script from its own package
directory.

```sh
bundle="$PWD/out/stockholm"
PROMPT="$walk" RETURN="$bundle" bash out/one/one.sh run
```

On the Mac, copy `proofs/` and `checker/` into `out/stockholm/` and the matching
`check.sha256` and `claims/` into `out/walk/`. Set `ONE_RECEIPT` from the trusted
run. Use Python 3.12, NumPy, a C++20 compiler and FlashProve's Rust toolchain.

```sh
bundle="$PWD/out/stockholm"
walk="$PWD/out/walk"
export CARGO_TARGET_DIR="$PWD/out/verify-build"
(cd out/one/flashprove/verifier && cargo build --locked --offline --release)
VERIFIER="$CARGO_TARGET_DIR/release/verifier" ONE_RECEIPT="${ONE_RECEIPT:?}" \
  bash out/one/check-one.sh "$bundle" "$walk"
```

Look for `YES TOY (test keys)`. Then tie the repeated run to that proof.
Set `prompt` again to the exact prompt:

```sh
python3 deepseek/say/check_answer.py out/repeated "$walk" "$bundle/checker" "${prompt:?}"
```

It must print `WHOLE ANSWER to` with your request and the answer. It compares
the bits of both runs, checks that the proof was made for the same claims, and
takes every token and the end from the scores.

## Limits

- The Mac takes the scores, the request's tokens and the answer's text from the
  repeated run. `ONE_RECEIPT` does not cover these files. If somebody else made
  them, they could show another request or text. So make that run yourself, or
  get the digest of its `check.sha256` from somebody you trust and compare it
  first. `check_answer.py` does not do that.
- `check-one.sh` alone says nothing about the request or the answer. It only
  compares two labels. `check_answer.py` ties them to the proof's claims.
- The checker computes the weight pin from local expanded files. Protect
  that cache. The release check uses the index digest, paths, sizes and
  modification times. It does not hash the shards. Authenticate them separately.
- A fresh setup asks for 1,089 GB of free disk and 1,121 GB of available
  host RAM to expand all 40 layers.
- The three proof files total 42.0 MB. With public files, `proofs/` takes
  about 1.4 GB per answer. The total reaches 2.10 GB with `checker/` and
  2.36 GB with the walk. Allow another 6 GB of free scratch space, 31 GB of
  memory and 6–10 minutes offline for a fresh Mac replay.
- The prompt and answer together fit at most 42 tokens. Every pass is padded
  to 42. Reading a different number at once can change the sums and the answer.
- The keys are test keys. Real use would require fresh keys. No Lean check ran.
- The closing step's error bound was argued and tested against deliberate
  omissions. It has no formal proof.
- The checker sees the activations. This requires public weights.
- Nine single changes or swaps were tried on the haiku alone. The Rust
  verifier refused six and the package refused three before verification.
  These tests were not an exhaustive search.

## Source files

`package.py` checks `one-code.sha256` against the original manifest minus six unused
scripts (`check40.py`, `check_layer.py`, `real.py`, `toy_linear.py`,
`large_linear.py`, `hides.py`). The writer has its own `code.sha256`.
[DeepSeek's code](say/next/capture/deepseek/) carries its [MIT license](say/next/capture/deepseek/LICENSE).
