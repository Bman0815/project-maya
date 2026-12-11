# gfx906 / MI50 — the prefill chunk timeline (A032, 11.12.2026)

A prefill chunk is two lanes: a copy stream that stages the routed experts, and the compute stream that
uses them. The engine already printed four counters per chunk (wall, copies, ring wait, mixer windows) —
but they **overlap**: a mixer window contains the host's plan, a ring wait is the compute stream's work
seen from the copy lane. Adding them up gives a number that is not a wall (7,079 ms of counters beside a
7,399 ms chunk). This document is the missing piece: a per-event timeline and the path computed from it.

## What was built

`MAYA_GLM_PREFILL_TL=<dir>` (empty or `0` = off, the default) makes every prefill chunk write
`trace-cuda<dev>-chunkNN.jsonl` into `<dir>` — one JSON object per event, the schema the critical-path
analyser (A024) reads:

```json
{"id":"L38.copy.3","name":"copy","engine":"copy","start":1900.412,"end":1903.084,"deps":["L38.ring.3"]}
```

* `start`/`end` in ms from the chunk's start (`sev_a`), absolute, so two lanes are on one clock.
* `engine` = `compute` (the compute stream) or `copy` (the staging lane).
* The compute lane is every `S->mark()` the engine already records for `MAYA_GLM_PREFILL_PROF`; a node is
  named by the mark that **ends** it, exactly as the profiler accumulates, so the two tables agree.
* The copy lane is the stage line's own `sev` triples per staging group (`ring_wait`, `copy`, `gap`) plus
  the window between two layers' groups (`mixer_window`, where the lane idles).
* `deps` = the lane's own order (one stream, one chain) plus the **merge edge** per layer: the layer's last
  copy → the compute node the stream waited on (`ev_ready`). That edge is the join; without it the copy
  lane looks like free slack.

The patch is 6 hunks in `src/core/glm_prefill.cu` (struct fields + `tl_dump()`, one line in `mark()`, the
env read, the per-chunk reset, one push next to `sev_layer`, one call in the stage block) and one line in
`start-maya.sh` that carries the env var through to the engine.

**No edge from a compute mark into the lane's head.** Measured: such a "gate" edge produced 15 backward
edges and a dependency bound of 4,460 ms against a 3,310 ms wall. The lane's start is the host's enqueue,
not the end of a compute phase. With the edge removed: 0 violations, bound == makespan == wall.

## Verification (the criterion that was fixed before the measurement)

The timeline is accepted only if `max(end)` over all nodes equals the engine's own `wall` for that chunk
(within 2 % — a timeline that misses a phase ends short of the wall).

```
file                        wall   max_end  dWall%   path_ms  nodes
trace-cuda0-chunk01.jsonl   2900   2899.737   -0.01   2899.7   275
trace-cuda0-chunk02.jsonl   3065   3065.396    0.01   3065.4   257
trace-cuda0-chunk03.jsonl   2842   2842.323    0.01   2842.3   251
trace-cuda1-chunk01.jsonl   3061   3061.361    0.01   3061.4   621
trace-cuda1-chunk02.jsonl   3312   3312.391    0.01   3312.4   609
trace-cuda1-chunk03.jsonl   3082   3082.288    0.01   3082.3   591
trace-cuda2-chunk01.jsonl   3046   3046.056    0.00   3046.1   723
trace-cuda2-chunk02.jsonl   3326   3325.985   -0.00   3326.0   717
trace-cuda2-chunk03.jsonl   3104   3103.503   -0.02   3103.5   696
chunks outside 2 %: 0
```

Run: `/home/bman/run/a105_pf_bench.py a032d 2 3520` against the production configuration (layer split
15,30; DPM high on all three cards; RAM-disk pack). Prompt 3,505 tokens → 3 chunks of 1,216/1,084 tokens
per part.

## Result: where a chunk's wall goes (aggregate of the 9 chunk files, 27,739 ms)

| compute phase (`S->mark()`) | ms | share | per occurrence |
|---|---|---|---|
| `moe_resident` — the resident experts' MMQ product over the layer's pool partition | 10,498 | **37.8 %** | 83.3 ms × 126 |
| `kda_proj` | 5,899 | 21.3 % | 28.9 ms × 204 |
| `dsa_attn` | 2,820 | 10.2 % | 42.7 ms × 66 |
| `moe_staged` — the staged groups' compute | 1,881 | 6.8 % | 14.9 ms × 126 |
| `dsa_proj` | 1,729 | 6.2 % | 26.2 ms × 66 |
| `kda_rec` | 1,341 | 4.8 % | 6.6 ms × 204 |
| `shexp` (shared expert) | 1,302 | 4.7 % | 10.3 ms × 126 |
| `hc` | 761 | 2.7 % | 2.7 ms × 279 |
| `dense_ffn` | 602 | 2.2 % | 66.9 ms × 9 |
| everything else | ~270 | 1.0 % | — |

The compute lane accounts for **100 %** of the wall (the marks are contiguous, nothing unexplained).

The copy lane over the same 9 chunks: `mixer` 15,887 ms (57.3 %), `ring` 6,813 ms (24.6 %), `copy`
2,402 ms (8.7 %), `gap` 7 ms. It looks dominant **only because it is idle**: in **15 of 15** MoE layers of
a chunk the last copy landed 1–3 ms *before* the layer's compute ended:

```
   L    mixer     ring   copies   last_copy  compute_end   tail
  30      0.0     72.5     26.2      186.9       189.0     +2.0
  35    194.7     79.9     20.9     1361.6      1363.1     +1.5
  44     94.4     51.0     41.1     3322.4      3325.6     +3.2
sums over 15 layers: mixer 1729.3  ring 1087.8  copies 415.8 | tail +27.0 (copies last: 0 layers)
```

So for this workload **the wall is compute, not PCIe**: 416 ms of copies against 3,326 ms of chunk, and
never once was a copy the last thing to finish. Cutting copy bytes cannot pay here; the two numbers to
attack are the resident MoE product (37.8 %) and the KDA projection (21.3 %).

## How to reproduce

```bash
./start-maya.sh                                  # or maya-arm.sh, production settings
MAYA_GLM_PREFILL_TL=/tmp/tl ./start-maya.sh      # same, with the timeline on
python3 run/a105_pf_bench.py tag 2 3520           # 3.5k-token prompt -> 3 chunks
python3 a032_check.py /tmp/tl stage-lines.txt     # max(end) vs wall, per chunk
python3 a032_budget.py /tmp/tl/trace-cuda2-chunk02.jsonl   # the phase budget + the lane tails
a024 /tmp/tl/trace-cuda2-chunk02.jsonl            # longest path, slack per node, best single cut
```

Expect `a024`: `violations 0  unknown-dep 0`, `makespan == dependency-bound`, `unexplained 0.000 ms`.
