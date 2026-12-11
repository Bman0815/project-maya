#!/bin/bash
# One measured prefill request against a local server. Prints, in this order:
#   1. the engine-log delta of exactly this request (all lines, so the driver can take the
#      LAST "glm prefill:" line — the summary)
#   2. "prompt_ms=<timings.prompt_ms>" from the response, so the driver can reject a line that
#      belongs to another request or a prompt that came from the cache
#
# usage: bench-one.sh PREFILL RUN PROMPT_FILE ENGINE_LOG PORT [MAX_TOKENS]
#
# The nonce goes into the FIRST line of the prompt (the body stays byte-identical), which defeats
# the cross-session prompt cache without moving the token count. Mechanism from
# tools/hip/bench_prefill.py@ca102bd (MIT); rebuilt, not pasted.
set -u
PF=${1:?prefill}; RUN=${2:?run}; PROMPT=${3:?prompt file}; LOG=${4:?engine log}
PORT=${5:-8081}; MT=${6:-8}
[ -r "$PROMPT" ] || { echo "no prompt file: $PROMPT" >&2; exit 1; }
[ -r "$LOG" ]     || { echo "no engine log: $LOG" >&2; exit 1; }
OFF=$(stat -c%s "$LOG")

python3 - "$PORT" "$PROMPT" "$RUN" "$MT" <<'PY'
import json, sys, time, urllib.request
port, path, run, mt = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
body = open(path, encoding='utf-8').read()
body = "Session nonce sweep-r%04d. %s" % (run, body.split("\n", 1)[1])
req = {"model": "glm", "messages": [{"role": "user", "content": body}],
       "max_tokens": mt, "temperature": 0, "top_p": 1, "stream": False,
       "reasoning_effort": "none",
       "chat_template_kwargs": {"enable_thinking": False}}
r = urllib.request.Request("http://127.0.0.1:%s/v1/chat/completions" % port,
                           json.dumps(req).encode(), {"Content-Type": "application/json"})
with urllib.request.urlopen(r, timeout=3600) as f:
    resp = json.load(f)
pm = (resp.get("timings") or {}).get("prompt_ms")
print("prompt_ms=%.1f" % (pm if pm is not None else -1.0))
PY
RC=$?
[ $RC -eq 0 ] || exit $RC

# the log line may land a moment after the response
for _ in $(seq 1 250); do
  if tail -c +$((OFF + 1)) "$LOG" | grep -q "glm prefill:"; then break; fi
  sleep 0.02
done
tail -c +$((OFF + 1)) "$LOG" | grep "glm prefill:"
