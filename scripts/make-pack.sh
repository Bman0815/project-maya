#!/usr/bin/env bash
# make-pack.sh - turn a Maya GGUF into the pack directory the engine loads.
#
#   ./scripts/make-pack.sh --gguf /path/GLM-5.3-Flash-Maya-M-IQ2_S-00001-of-00003.gguf \
#                         --out  /mnt/ram/Maya-M-pack
#
# The engine consumes the model as a "pack": index.txt + dense.bin + native_experts.txt
# (+ experts.bin for non-native layouts).  tools/iq_pack.py builds it straight from the
# GGUF, reading every shard beside the first one (-0000N-of-0000M).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GGUF=""; OUT=""; BASE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --gguf) GGUF="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --base) BASE="$2"; shift 2 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
[ -n "$GGUF" ] && [ -n "$OUT" ] || { echo "need --gguf <shard1.gguf> --out <dir>" >&2; exit 2; }
[ -f "$GGUF" ] || { echo "no such file: $GGUF" >&2; exit 2; }
command -v python3 >/dev/null || { echo "python3 missing" >&2; exit 2; }

mkdir -p "$OUT"
args=(--gguf "$GGUF" --out "$OUT")
[ -n "$BASE" ] && args+=(--base "$BASE")
echo "== python3 $HERE/tools/iq_pack.py ${args[*]}"
exec python3 "$HERE/tools/iq_pack.py" "${args[@]}"
