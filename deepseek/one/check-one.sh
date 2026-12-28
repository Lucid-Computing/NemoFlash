#!/bin/bash
# bash check-one.sh /trusted/return [/owned/promptN]  OR  BACK=... CHECKER=... PROMPT=... bash check-one.sh
# Run from a trusted copy of one.tar.gz. Keep CHECK_WORK private to this local checker if reusing the streamed head.
# Authenticate checker/ separately or set ONE_RECEIPT to the trusted digest printed by the cluster check.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
if command -v sha256sum >/dev/null; then sha256sum --quiet -c one-code.sha256; else shasum -a 256 --quiet -c one-code.sha256; fi
if [[ $(uname -s) == Darwin ]]; then
  if [[ -x ../../.venv/bin/python3 ]]; then export PATH="$PWD/../../.venv/bin:$PATH"; fi
  VERIFIER=${VERIFIER:-../../upstream/verifier/target/release/verifier}
fi
VERIFIER=${VERIFIER:-flashprove/verifier/target/release/verifier}
RETURN=${1:-${RETURN:-}}
BACK=${BACK:-${RETURN:?Set RETURN or BACK}/proofs}
CHECKER=${CHECKER:-${CHECKED:-${RETURN:?Set RETURN or CHECKER}/checker}}
WALKED=${2:-${PROMPT:-}}
for key in BACK CHECKER WALKED VERIFIER; do
  [[ -n ${!key} ]] || continue
  [[ ${!key} == /* ]] || printf -v "$key" '%s/%s' "$PWD" "${!key}"
  export "$key"
done
if [[ -z $WALKED ]]; then unset WALKED; fi
[[ -x $VERIFIER ]] || { echo "Set VERIFIER to the trusted Rust executable" >&2; exit 2; }
if [[ -z ${CHECK_WORK:-} ]]; then
  CHECK_WORK=$(mktemp -d "${TMPDIR:-/tmp}/check-one.XXXXXXXX")
  trap 'rm -rf -- "${CHECK_WORK:?}"' EXIT
else
  CHECK_WORK=$CHECK_WORK/check-one
  mkdir -p "$CHECK_WORK"
  [[ -O $CHECK_WORK && ! -L $CHECK_WORK ]] || exit 2
  chmod 700 "$CHECK_WORK"
fi
CHECK_WORK=$(cd "$CHECK_WORK" && pwd -P)
touch "$CHECK_WORK/.scratch"
export CHECK_WORK TMPDIR="$CHECK_WORK" PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONPATH=. EDGE_PROFILES=portable
unset MODEL EDGE_ROWS
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
PACKED=$(python3 -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["packed"]))' "$CHECKER/checked.json")
export PACKED
cd flashprove
python3 -u -m split.one_check
