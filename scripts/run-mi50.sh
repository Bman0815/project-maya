#!/usr/bin/env bash
# run-mi50.sh — start the gfx906 engine with the productive switch set.
#
#   ./scripts/run-mi50.sh --pack /mnt/ram/Maya-M-pack --ctx 262144 [--cards 3] [--kv int8]
#                         [--split 15,30] [--dflash /path/to/drafter.dfly2] [--port 8081]
#
# The engine binary is what `cmake --build build-gfx906` produces (see MI50-GFX906.md).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

PACK=""; CTX=262144; CARDS=3; KV=int8; SPLIT="15,30"; DFLASH=""; PORT=8081; PARALLEL=1
while [ $# -gt 0 ]; do
  case "$1" in
    --pack) PACK="$2"; shift 2 ;;
    --ctx) CTX="$2"; shift 2 ;;
    --cards) CARDS="$2"; shift 2 ;;
    --kv) KV="$2"; shift 2 ;;
    --split) SPLIT="$2"; shift 2 ;;
    --dflash) DFLASH="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --parallel) PARALLEL="$2"; shift 2 ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
[ -n "$PACK" ] || { echo "need --pack <dir or file of the IQ2_S build>" >&2; exit 2; }

EXE="${MAYA_EXE:-$HERE/build-gfx906/maya}"
[ -x "$EXE" ] || { echo "engine not built: $EXE" >&2; exit 2; }

# cards
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-$(seq -s, 0 $((CARDS-1)))}"
export ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES:-$HIP_VISIBLE_DEVICES}"
# power/clocks: DPM high; the 125 W cap service is host-specific (see MI50-GFX906.md)
sudo -n true 2>/dev/null && sudo -n rocm-smi --setperflevel high >/dev/null 2>&1 || true

PROFILE="$HERE/profiles/mi50-${CARDS}x32gb.env"
[ -f "$PROFILE" ] || { echo "no profile: $PROFILE" >&2; exit 2; }
set -a; . "$PROFILE"; set +a

args=(--serve --glm-pack "$PACK" --max-context "$CTX" --kv "$KV" --prefill "${PREFILL:-2048}"
      --layer-split "$SPLIT" --spec "${SPEC:-4}" --spec-min-p "${SPEC_MIN_P:-0.5}"
      --parallel "$PARALLEL" --port "$PORT")
[ -n "$DFLASH" ] && args+=(--dflash "$DFLASH")
[ -n "${EXPERT_PROFILE:-}" ] && args+=(--expert-profile "$EXPERT_PROFILE")
[ -n "${PROMPT_CACHE:-}" ] && args+=(--prompt-cache "$PROMPT_CACHE")

echo "== cards $CARDS, profile $(basename "$PROFILE"), kv $KV, spec ${SPEC:-4}, ctx $CTX"
echo "== $EXE ${args[*]}"
exec "$EXE" "${args[@]}"
