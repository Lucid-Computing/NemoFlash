# DeepSeek-V4.1-Flash, one proof per answer

One FlashProve proof covers the routed experts' gate, up and down matrix
products across all 40 layers. The Mac checks those products against public
rows, a weight pin, rounding profiles and weight rows from a trusted checker
run on GPUs. The Mac alone cannot verify the answer.

The checker uses the same kind of card and software as the prover. Its walk
through the text recomputes attention, routing, shared experts, activations,
FP8 rounding and scores. It checks each reply token against the top choice.

The prover lists sums near rounding boundaries. The checker recomputes
them from weight rows. The closing step checks that each unlisted sum is
farther from a boundary than the assumed float32 error bound.

## Results

`say.py` recorded that the model chose the end token after each answer.
The Mac accepted all four proofs on 28 December 2026.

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

The proving machine also produced the stored receipts. If you do not trust
that run, repeat the walk on matching cards with authenticated weights and
tokenizer. Set `prompt` to the exact prompt and `SAID` to the reply token IDs
as a JSON array. Stop if either command fails.

```sh
KERNELS=theirs LENGTH=42 SAID="${SAID:?}" python3 out/say/walk.py check \
  "$MODEL" "$walk/claims" "$WORK/check" "${prompt:?}"
(cd "$WORK/check" && find . -type f ! -name reads.json | LC_ALL=C sort | xargs sha256sum) \
  | cmp - "$walk/check.sha256"
```

Run `one.sh` yourself with that walk and a fresh bundle. Ignore the writer's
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

Look for `YES TOY (test keys)`.

## Limits

- The Mac checks only that the `request` labels in `proofs/` and `checker/`
  match. The proof ignores the request. The receipt excludes it and hashes
  only `pin.txt` and `checked.json`.
- The Mac checks six of eight walk digests per layer. It skips `mix` and
  `streams`, and the digests of `tokens.npy` and `scores.npy`.
- `walk.py check` only prints the choice after the reply. It does not
  require the end token.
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
