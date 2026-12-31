#!/bin/bash
# Run from the FlashProve root against a prepared test site. TOOLS is this folder.
# bash TOOLS/timed.sh SITE PROGRAM INDEX WEIGHTS OUT SLOTS MARK [FIT]
#
# The 112-slot run reused the eight-slot site's commitments. Before starting it:
# 1. Run python3 path/to/same.py PLAN8 PLAN112 from the fork root. Both plans
#    must commit the same weight and safeguard rows under the same frames.
# 2. Use PLAN112/proof.jsonl and its FIT. The WEIGHTS overlay uses PLAN112/0's
#    tape and tapes. Every file named by private.json must resolve to the site's
#    own file under both WEIGHTS and SITE/private/weights (os.path.samefile).
# 3. Build a new INDEX for PLAN112. Check INDEX/index.seal against
#    PLAN112/index.jsonl and PLAN112/0/tapes with plan.first_visit.checked.
set -euo pipefail
site=$1 program=$2 index=$3 weights=$4 out=$5 slots=$6 mark=$7 fit=${8:-}
here=$(dirname "$0")
private=$site/private
for flag in "$private/HALTED" "$private/keep/HALTED"; do
    if [[ -e "$flag" ]]; then echo "Inspect $flag before starting" >&2; exit 75; fi
done
python3 "$here/cards.py" 1500
mkdir -m 700 "$out"
python3 "$here/texts.py" "$site" "$program" 15 "$slots" "$out/requests" "$out/asks" | tee "$out/log"
digest=$(sha256sum < "$program")
echo "PROGRAM ${digest%% *}" >> "$out/log"
python3 batches.py "$program" "$out/requests" "$out/batches" >> "$out/log"

if [[ -n "$fit" ]]; then
    options=(--check --defer --pin --searchers 8 --padding skip --fit "$fit")
else
    prover=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["prover"])' "$private/site.json")
    read -r -a options <<< "$prover"
fi

start=$SECONDS
python3 serve.py "$program" "$out/proofs" "$out"/batches/{0..14} \
    --weights "$weights" --keep "$private/keep" --index "$index" --mark "$mark" --halt "${options[@]}" \
    </dev/null 2>&1 | tee -a "$out/log"
echo "whole command $((SECONDS-start)) s" >> "$out/log"
