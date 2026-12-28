#!/bin/bash
#SBATCH --job-name=ds-end
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=%x-%j.log
# MODEL=/released/files SAID_CLAIMS=/.../ds-one-said [OUT=...] [WORK=/tmp] bash end.sh      best on another machine than the one that made the proofs
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"; ROOT=$PWD; : "${MODEL:?}" "${SAID_CLAIMS:?the folder ds-one-said}"
if command -v sha256sum >/dev/null; then sha256sum --quiet -c code.sha256 || exit 2; fi
OUT=${OUT:-$ROOT/ended}; mkdir "$OUT" || exit 2
mkdir -p "${WORK:-/tmp}"; W=$(mktemp -d "${WORK:-/tmp}/ds-end.XXXXXXXX"); trap 'rm -rf -- "${W:?}"' EXIT
export TMPDIR=$W PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 DEVICE=${DEVICE:-cuda} NVIDIA_TF32_OVERRIDE=0 PYTHONUNBUFFERED=1 KERNELS=theirs LENGTH=${LENGTH:-42}
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TILELANG_CACHE_DIR=$W/tilelang
echo "on $(hostname -s)"; nvidia-smi --query-gpu=name,uuid,driver_version --format=csv,noheader 2>/dev/null || true
prompts=("Write a haiku about snow." "Is 91 a prime number? Answer in one short sentence." "Who wrote Hamlet? Answer in one short sentence." "Name the capital of Sweden in one word.")
replies=("${REPLY0:-[29140,82673,32118,305,4608,989,35335,677,68176,710,270,7634,989,21133,13738,4500,305,2413,16]}" "${REPLY1:-[4484,14,223,6207,344,554,260,4309,1167,1754,436,9615,223,25,2863,223,907,16]}" "${REPLY2:-[30786,28429,8398,66982,16]}" "${REPLY3:-[33504,34754]}")
bad=0; say() { echo "$SECONDS s: $*"; }
sums() { (cd "$1" && find . -type f ! -name reads.json | LC_ALL=C sort | xargs sha256sum); }
for p in 0 1 2 3; do  # the checker's run once more, on the claims that the proofs were made for
  n=$OUT/prompt$p; mkdir "$n"
  if SAID=${replies[p]} python3 walk.py check "$MODEL" "$SAID_CLAIMS/prompt$p/claims" "$W/c$p" "${prompts[p]}" > "$n/check.log" 2>&1; then
    sums "$W/c$p" > "$n/check.sha256"; cp "$W/c$p"/{answer.json,scores.npy,tokens.npy} "$n/"
    if diff <(grep -v answer.json "$n/check.sha256") "$SAID_CLAIMS/prompt$p/check.sha256" > /dev/null; then say "answer $p: $(tail -1 "$n/check.log"). Same bits as the run that the proof was checked against"; else say "answer $p: OTHER BITS"; bad=1; fi
  else say "answer $p: FAILED: $(tail -1 "$n/check.log" | cut -c1-300)"; bad=1; fi
  rm -rf -- "${W:?}/c$p"
done
# a provider who cuts the haiku after its first line and proves that instead: its claims are honest, only the end is missing
cut=$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])[:int(sys.argv[2])])' "${replies[0]}" "${CUT:-6}")
SAID=$cut python3 walk.py prove "$MODEL" "$W/cut" "$W/p" "${prompts[0]}" > "$OUT/cut-prove.log" 2>&1 || { say "cut: the provider's run FAILED: $(tail -1 "$OUT/cut-prove.log" | cut -c1-200)"; bad=1; }
if SAID=$cut python3 walk.py check "$MODEL" "$W/cut" "$W/q" "${prompts[0]}" > "$OUT/cut-check.log" 2>&1; then say "cut: ACCEPTED, that is wrong"; bad=1; else say "cut: $(tail -1 "$OUT/cut-check.log" | cut -c1-300)"; grep -q "REFUSED: the answer is cut off" "$OUT/cut-check.log" || bad=1; fi
# the same cut shown with the whole answer's claims, and the whole answer shown for another request
if SAID=$cut python3 walk.py check "$MODEL" "$SAID_CLAIMS/prompt0/claims" "$W/r" "${prompts[0]}" > "$OUT/cut-other-claims.log" 2>&1; then say "cut with the whole answer's claims: ACCEPTED, that is wrong"; bad=1; else say "cut with the whole answer's claims: refused: $(tail -1 "$OUT/cut-other-claims.log" | cut -c1-200)"; fi
if SAID=${replies[0]} python3 walk.py check "$MODEL" "$SAID_CLAIMS/prompt0/claims" "$W/s" "Write a haiku about rain." > "$OUT/other-request.log" 2>&1; then say "another request: ACCEPTED, that is wrong"; bad=1; else say "another request: refused: $(tail -1 "$OUT/other-request.log" | cut -c1-200)"; fi
[ $bad = 0 ] && echo "FOUR WHOLE ANSWERS CONFIRMED, CUT AND SWAPPED ONES REFUSED" || { echo "NOT ALL AS IT SHOULD BE"; exit 1; }
