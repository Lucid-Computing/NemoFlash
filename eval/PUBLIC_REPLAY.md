# Check an Ultra first token

[The launcher](public_replay.py) runs an external CPU verifier against the [operator's release manifest](../configs/ultra-checkpoint.sha256). It checks a public calculation of one greedy token per prompt. Anyone with these records can see intermediate values. The verifier evaluates all 108 blocks and the classifier. There is no hiding, hardware attestation or sublinear verification.

This experiment is separate from the [FlashProve client](rule.py) and [RFC 0013](../rfcs/0013-score-calibration-and-adversarial-evaluation.md). It makes no claim about committed weights, native proofs, client acceptance or the accuracy of complete replies. A verified choice can be a wrong answer to its question.

## Inputs

Obtain the archive and verifier source from the experiment owner. The answer key is optional. These files are external to this repository. Use a reviewed copy of this Git revision and independently authenticate the checkpoint manifest. Each row of `SUITES` pins the verifier, archive, reader source, prompt roster and answer key. Treat the programs, compiler and numerical libraries as trusted code. Inspect the sources and compare the pins before running anything. A digest that comes only from the sender cannot authenticate the sender's code.

| Suite | Selection | Program | Archive | Optional key |
|---|---|---|---|---|
| `original` | `q0001` through `q0512` | `verify.py` | `ultra-512.tar` | `cases.json` |
| `holdout` | `q0513` through `q1024` | `kit.py` | `ultra-transfer-512.tar` | `cases.jsonl` |

The first grid has 30 input positions per case. The second grid has 26 to 34. Both use batch one, no padding, and the same public numerical profile. Treat the two sets separately. Neither is a random sample of general chat.

## Inspect without weights

From the repository root, set `KIT` to the absolute path of the distribution directory. Use ordinary files and physical paths. The verifier checks framing and digests for every record, even when selecting a single question. Inspection runs no model equations. Both the verdict and the grade stay null.

~~~bash
python3 -I -B eval/public_replay.py original --inspect --one q0129 \
  --verifier "$KIT/verify.py" --archive "$KIT/ultra-512.tar"
~~~

## Run the numerical check

Use an unprivileged 64-bit Linux environment with Python 3.11 or later, NumPy, tokenizers 0.22.2, Bash, GCC with C++20 and OpenMP, and the MPFR and GMP development libraries. The Python launcher has no third-party imports. The external verifier compiles its numerical code locally. Use an isolated environment with a trusted toolchain, no network and no other data mounted. Check that Python's isolated mode can see the dependencies.

Set `CHECKPOINT` to a read-only directory containing the 232 pinned files. The check reads approximately 1.12 TB even for one token. Allow for file caches and working memory. Choose a new output directory outside the checkpoint. The three replay segments can run concurrently with 16 threads each by default. Change `--workers` to fit the allocation. The launcher does not acquire compute or download files.

~~~bash
python3 -I -B eval/public_replay.py original --one q0129 \
  --verifier "$KIT/verify.py" --archive "$KIT/ultra-512.tar" \
  --checkpoint "$CHECKPOINT" --out "$OUT" --answers "$KIT/cases.json"
~~~

Use a fresh `OUT` and the corresponding `KIT` for each invocation. A whole-set check requires an explicit `--all`.

~~~bash
python3 -I -B eval/public_replay.py holdout --all \
  --verifier "$KIT/kit.py" --archive "$KIT/ultra-transfer-512.tar" \
  --checkpoint "$CHECKPOINT" --out "$OUT" --answers "$KIT/cases.jsonl"
~~~

## Interpret the result

- Require exit zero and `public_replay_verified` equal to true for the requested selection. A file left after a failed run is insufficient. The command accepts no saved verdicts. It checks the newly returned receipt against the reader summary and per-question records.
- `verified_tokens` counts the checked selection. `proof_bytes` sums those compact records, excluding packaging. `verification_s` and `verification_cpu_s` sum the per-request elapsed and process CPU times. `release_check_and_load_s` records separate model setup. `wrapper_wall_s` is the enclosing verifier elapsed time, which already includes setup and replay.
- `task_grade` stays null without an answer key. The key stays outside the numerical command. The first grid reports literal text, exact token ID, and literal text or a predeclared alternative after trimming outer whitespace. The second grid has no alternatives. These counts apply to the first token only.
- Read `receipt.json`, `check/summary.json` and `check/results.jsonl` under `OUT` for the verifier's own evidence. The reported probability describes the chosen token. It measures neither the correctness of the answer nor a FlashProve score.
