#!/bin/bash
#SBATCH --job-name=ds-say
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=400G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=%x-%j.log
# MODEL=/released/files [OUT=...] [WORK=/tmp] bash say.sh      with 1 to 8 cards visible
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"; ROOT=$PWD; : "${MODEL:?}"
if command -v sha256sum >/dev/null; then sha256sum --quiet -c code.sha256 || exit 2; fi
OUT=${OUT:-$ROOT/said}; mkdir -p "$OUT/all"
mkdir -p "${WORK:-/tmp}"; W=$(mktemp -d "${WORK:-/tmp}/ds-say.XXXXXXXX"); trap 'rm -rf -- "${W:?}"' EXIT
export TMPDIR=$W PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 DEVICE=${DEVICE:-cuda} NVIDIA_TF32_OVERRIDE=0 PYTHONUNBUFFERED=1 KERNELS=theirs
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
prompts=("Write a haiku about snow." "Is 91 a prime number? Answer in one short sentence." "Who wrote Hamlet? Answer in one short sentence." "Name the capital of Sweden in one word."
  "What is 17 * 23? Reply with just the number." "Translate 'good morning' to Swedish." "Why is the sky blue? Answer in ten words." "What is 2 + 2? Reply with just the digit.")
IFS=, read -ra cards <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
one() {  # the answer, then the prover's and the checker's runs over the whole text
  local p=$1 d=$W/$1 n=$OUT/all/$1 who
  export TILELANG_CACHE_DIR=$W/tilelang$1
  [ -s "$n/done" ] && { echo "answer $p is there"; return 0; }
  mkdir -p "$d" "$n"
  python3 say.py "$MODEL" "$n/said.json" "${prompts[p]}" 2>&1 | grep "tokens," || { echo "answer $p FAILED"; return 1; }
  export SAID LENGTH; LENGTH=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["length"])' "$n/said.json"); SAID=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["reply"])' "$n/said.json")
  for who in prove check; do
    python3 walk.py $who "$MODEL" "$d/claims" "$d/$who" "${prompts[p]}" > "$n/$who.log" 2>&1 || { echo "answer $p $who FAILED: $(tail -1 "$n/$who.log" | cut -c1-300)"; return 1; }
    (cd "$d/$who" && find . -type f ! -name reads.json | LC_ALL=C sort | xargs sha256sum) > "$n/$who.sha256"
  done
  cmp "$n/prove.sha256" "$n/check.sha256" || { echo "answer $p: OTHER bits"; return 1; }
  rm -rf -- "${n:?}/claims"; cp -R "$d/claims" "$n/"; cp "$d/check/scores.npy" "$d/check/tokens.npy" "$d/check/reads.json" "$n/"
  tail -1 "$n/check.log"; rm -rf -- "${d:?}"; touch "$n/done"; echo ok > "$n/done"
}
# LOOK=1: only where runs of another length part
if [ "${LOOK:-0}" = 1 ]; then CUDA_VISIBLE_DEVICES=${cards[0]} TILELANG_CACHE_DIR=$W/look python3 where.py "$MODEL" 2>&1 | grep -v Warning | tee "$OUT/where.txt"; exit; fi
lane() { local k; for ((k=$1; k<${#prompts[@]}; k+=${#cards[@]})); do CUDA_VISIBLE_DEVICES=${cards[$1]} one "$k"; done; }
for ((i=0; i<${#cards[@]} && i<${#prompts[@]}; i++)); do lane "$i" & done; wait
# the first four that ended by themselves become prompt0 to prompt3 for closed.sh
python3 - "$OUT" <<'P'
import json, shutil, sys; from pathlib import Path
out = Path(sys.argv[1]); good = [p for p in sorted((out / "all").iterdir()) if (p / "done").exists() and json.loads((p / "said.json").read_text())["ended"]]
for i, p in enumerate(good[:4]):
    d = out / f"prompt{i}"; d.exists() and shutil.rmtree(d); shutil.copytree(p, d); s = json.loads((p / "said.json").read_text()); print(f"prompt{i}: {s['prompt']!r} -> {s['text']!r}")
print("READY FOR closed.sh" if len(good) >= 4 else f"ONLY {len(good)} WHOLE ANSWERS"); sys.exit(len(good) < 4)
P
