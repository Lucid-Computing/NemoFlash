#!/bin/bash
#SBATCH --job-name=ds-one
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=192
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=10:00:00
#SBATCH --no-requeue
#SBATCH --output=%x-%j.log
# MODEL=/release WORK=/tmp PROMPT=/owned/prompt2 bash one.sh [toy2|toy8|trial|setup|run]
# RETURN defaults to WORK/ds-one/return/<request>. Bring both checker/ and proofs/ home.
# LIMIT_GB caps this job's private WORK/ds-one. Keep at least 250 GB of machine RAM available (page cache counts as available).
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
ROOT=$PWD
if command -v sha256sum >/dev/null; then sha256sum --quiet -c one-code.sha256; else shasum -a 256 --quiet -c one-code.sha256; fi
action=${1:-run}
case $action in toy2|toy8|trial|setup|run) ;; *) echo "Use toy2, toy8, trial, setup or run" >&2; exit 2 ;; esac
WORK=${WORK:-/tmp}
mkdir -p "$WORK"
ONE_STATE=$(cd "$WORK" && pwd -P)/ds-one
if ! mkdir -m 700 "$ONE_STATE" 2>/dev/null; then
  [[ -O $ONE_STATE && -d $ONE_STATE && ! -L $ONE_STATE && -f $ONE_STATE/.scratch ]] || { echo "Use a private WORK" >&2; exit 2; }
  chmod 700 "$ONE_STATE"
fi
touch "$ONE_STATE/.scratch"
ONE_CODE=$(python3 -c 'import hashlib; print(hashlib.sha256(open("one-code.sha256","rb").read()).hexdigest())')
export ONE_STATE ONE_CODE PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export LIMIT_GB=${LIMIT_GB-1300} TMPDIR="$ONE_STATE/tmp" EDGE_PROFILES="$ONE_STATE/profiles" EXPANDED="$ONE_STATE/expanded"
mkdir -p "$TMPDIR"
export PACKED=${PACKED:-1} PROFILE_THREADS=8 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=${OMP_NUM_THREADS:-32}
[[ $PACKED == [01] ]] || { echo "PACKED must be 0 or 1" >&2; exit 2; }
unset EDGE_ROWS MOVES PROVE_BESIDE PIN00 VERIFIER
if [[ $action == toy* ]]; then
  ONE_REQUEST=$action
else
  PROMPT=${2:-${PROMPT:?Set PROMPT to a walk folder containing claims and check.sha256}}
  MODEL=$(cd "${MODEL:?Set MODEL to the release}" && pwd -P)
  WALKED=$(cd "$PROMPT" && pwd -P)
  export MODEL WALKED
  ONE_REQUEST=$(python3 - "$WALKED" "$PACKED" <<'PY'
from pathlib import Path
import hashlib, sys
p=Path(sys.argv[1])
h=hashlib.sha256(sys.argv[2].encode())
for file in [p/"check.sha256", *[p/f"claims/layer{i:02}.npz" for i in range(40)]]:
    h.update(hashlib.sha256(file.read_bytes()).digest())
print(h.hexdigest())
PY
)
fi
RETURN=${RETURN:-$ONE_STATE/return/$ONE_REQUEST}
BACK=${BACK:-$RETURN/proofs}
CHECKER=${CHECKER:-${CHECKED:-$RETURN/checker}}
[[ $BACK == /* ]] || BACK="$ROOT/$BACK"
[[ $CHECKER == /* ]] || CHECKER="$ROOT/$CHECKER"
[[ $BACK != "$CHECKER" ]] || exit 2
export BACK CHECKER ONE_REQUEST
cd flashprove
exec python3 -u -m split.one "$action"
