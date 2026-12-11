# Two instances or one sharded model — the arithmetic for a 4-card Hy4-Flash box

This note answers one deployment question for a small multi-user box (four 16 GB consumer cards,
large host RAM, Hy4-Flash in Maya): **run two independent Maya instances, one per card pair, or one
instance over all four cards with a request router in front?** It gives the memory arithmetic, the
split decision inside an instance, and the router that was built for it. The measurement on the
real box is still open and is named at the end.

## 1. The decision quantity is expert residency, not instance count

Every Maya MoE engine keeps the non-expert weights (attention, norms, router, head, draft block) on
each card group, and puts as many routed experts into the free VRAM as fit. Experts that do not fit
are computed on the CPU from RAM (Hy4-Flash) or read from a RAM tier (GLM). So the topology only
decides **how much VRAM is left for experts per instance**:

```
VRAM for experts = (cards per instance x card size) - non-expert weights - draft block
```

With Hy4-Flash Maya-XS at a 32K context, the non-expert part is about 9.8 GB and the draft block
about 4 GB — the engine's own figure for the whole non-expert footprint is about 13.8 GB at 32K
(`docs/MEMORY.md`, "Hy4-Flash · Maya-XS": about 8.7 / 9.0 / 9.8 GiB free VRAM at 4K / 8K / 32K,
drafting about 13.8 GB in all at 32K). The Maya-XS model file is 44.8 GB, of which the routed
experts are the larger part (about 35 GB) (`docs/MODELS.md`).

| layout (4 x 16 GB = 64 GB VRAM) | VRAM for experts | fraction of the experts resident | consequence |
|---|---:|---:|---|
| one instance over 4 cards | 64.0 - 13.8 = 50.2 GB | 100 % | no expert is computed on the CPU |
| two instances, 2 cards each | 32.0 - 13.8 = 18.2 GB each | about 52 % each | about half of every token's experts run on the CPU |

The second row is the deployment the anecdote recommends, and on this box it is the layout that
loses **on residency**: the fixed cost is paid twice, and the expert pool is what shrinks. The same
mechanism was measured on a 3-card gfx906 box with GLM-5.3 (110 GB working set): one shared
instance 7.32 tok/s system throughput against 2.03 tok/s for three one-card instances at three
concurrent agent requests, because residency was 94 % against 52 % and the one-card instances read
103 experts per token from the disk tier against 0.0 in the shared instance.

The exception, and the only case in which the anecdote holds, is when the model fits one instance:
`model + fixed cost <= card group`, as a ~20 GB Q4 model on a 24 GB card. Maya-XS needs 56-64 GB in
all, so it does not fit a 32 GB card pair.

**But the residency table is not the whole decision on this engine, and this is the part that flips
it:** `maya-hy4` **serves one answer at a time** (`serve/models.py`, the Hy4-Flash entry: "one answer
at a time"; the config's settings are draft, tp, reserve, prefill chunk, cpu threads, kv, images —
there is no `--parallel`). A single instance therefore cannot serve two users concurrently; the
second request waits in the server's queue. So the real comparison is not "same throughput, less
VRAM" but:

```
one instance, 100 % residency, users serialised      aggregate = R(100 %)
two instances,  52 % residency, users parallel       aggregate = 2 x R(52 %)
```

Two instances win exactly when `R(52 %) > R(100 %) / 2` — i.e. when computing about half of the
experts on the CPU costs less than a factor of two in per-token time. That ratio is one measurement
on the box (§4), and it is the only thing that decides this deployment. Note that on this box the
CPU experts come from **RAM**, not from disk (the model is 44.8 GB and the host has far more), which
is the cheap regime — the 13x penalty in the gfx906 measurement was a disk tier.

Note what is **not** duplicated: the n-gram (Engram) table, 63.4 GB, stays on the SSD and is read
page by page (`docs/MEMORY.md`); two processes reading the same file share the operating system's
page cache, so it costs host RAM once, not twice.

## 2. Inside an instance: layer split, not tensor parallel

For two cards there are two ways to shard, and the engine already decides this one:

- `docs/HY4_PP.md` documents the pipelined prefill for **a layer split over exactly two GPUs**, and
  it refuses to run under tensor parallel ("PP runs only when, at the load: `HY4_PP=1`, not tensor
  parallel, exactly two GPUs total"). Measured with `nsys` on a two-card box reading a 14.7k-token
  prompt: in the serial loop GPU 0 is idle 71.5 % of the window and GPU 1 35.4 %; with `HY4_PP=1`,
  GPU 1's idle fell to 10.0 % over a 26.3 s window.
- Tensor parallel adds a collective per layer on top, and on consumer cards that hop is PCIe.

So: layer split, and turn `HY4_PP=1` on for long prompts. Tensor parallel would have to show a
throughput win large enough to pay for losing the prefill pipeline — nothing suggests that.

## 3. The router

`tools/maya_router.py` is a one-file, stdlib-only router for the OpenAI-compatible endpoint. It
implements the least-loaded mechanism of `least-loaded-pool-routing-adapter-affinity`
(score = in-flight / cap, a per-instance cap, a waiting queue, `429` with `Retry-After`), and adds
the three things this deployment needs:

1. **health gate** — an instance takes requests only while `GET /health` answers; two failed probes
   mark it down, two good ones bring it back.
2. **role as a request attribute** — `X-Maya-Role: agent|orchestrator` (or a `"role"` field in the
   body) travels with the request, is forwarded, counted per role, and can restrict the pool with
   `--role-map agent=0+1,orchestrator=1`. Roles are not bound to instances.
3. **failover** — if the upstream connection fails before the first response byte, the request goes
   to the next instance; after bytes have reached the client it is not retried.

```sh
# two instances, one per card pair
HIP_VISIBLE_DEVICES=0,1 <maya start> --port 8081   # and the same on 2,3 -> 8082
python3 tools/maya_router.py --listen 0.0.0.0:8090 \
    --upstream http://127.0.0.1:8081 --upstream http://127.0.0.1:8082 --cap 1
```

Measured against two mock instances on one workstation (`tools/mock_instance.py`,
`tools/router_bench.py`; one decode slot per instance, ~110 ms per request, 24 requests per run,
3 interleaved rounds, median):

| load | static split, no router | through the router |
|---|---|---|
| single request, sequential | 112.8 ms | 113.6 ms (+0.8 ms) |
| 6 clients, equal load, wall | 1.317 s | 1.395 s (+5.9 %) |
| one instance twice as slow, wall | 2.414 s | **1.799 s (-25.5 %)** |
| one instance dead | 36 of 72 requests served | **72 of 72** |

Read that table as the router's job description: it does not create throughput on a balanced pair
(and pays about 1 ms per request for the extra hop), it **keeps the throughput you have** when one
instance is slow or gone. On this box that is the failure mode that matters, because two instances
of the same engine on the same model are never equally fast in practice (page-cache warmth, a
competing process, a card at a lower clock).

A load pattern worth naming: if the imbalance sits **inside one client's serial stream** (one agent
turn with 14 requests, five others with 2), least-loaded routing gains nothing — measured 2.007 s
against 1.956 s — because the tail is one client issuing one request at a time. No router can
parallelise a single conversation.

## 4. What is still open (measured, not assumed)

1. **The residency ratio `R(52 %) / R(100 %)` on this box has not been measured.** It is the one
   number that decides two instances against one. Measure it as one arm per residency level with the
   same requests and the same prompt: one instance on four cards (100 %), one instance on two cards
   (52 %, the same code path as an instance of the pair), report decode tok/s and the engine's
   per-token counters. Then the two-user comparison (agent bench, two concurrent users, same
   requests in each run, decode / read / latency per request plus p50 and p95 of the wait between
   requests) says which deployment the box should run.
2. **Whether the queued request costs anything beyond waiting.** With one answer at a time, the
   second user's TTFT is the first user's remaining decode. That is a latency decision the
   operators make, not a throughput one — but it should be stated with a number, not assumed.
3. **Prefill under two users.** On the gfx906 box the six-request run flipped the ranking purely
   because the prompts arrived together with no prefix reuse. Any comparison here must state whether
   the shared system prompt was cached (`reused` counter in the server records) or not.
4. **`HY4_PP` with two instances.** The prefill pipeline needs exactly two GPUs and a layer split —
   which is exactly one instance of the pair, so it is available in the two-instance layout and not
   in the four-card one. If prefill dominates the agent workload, that weighs in favour of two
   instances, and it belongs in the same measurement (arm 1 with `HY4_PP=1`).

## 5. Where the numbers come from

| number | source |
|---|---|
| 44.8 GB Maya-XS file, 56-64 GB RAM+VRAM, 13.8 GB at 32K with drafting, 63.4 GB n-gram table on SSD | `docs/MODELS.md`, `docs/MEMORY.md` |
| HY4_PP gates, GPU idle 71.5 % / 35.4 %, 10.0 % after | `docs/HY4_PP.md` (nsys, 2x Quadro RTX 5000, 14.7k-token prompt) |
| 7.32 vs 2.03 tok/s, 94 % vs 52 % residency, 103 disk fetches per token | measured, 3-card gfx906 box, GLM-5.3 IQ2_S, agent bench, 600 s window |
| router table | measured, two mock instances, 3 interleaved rounds, median |
