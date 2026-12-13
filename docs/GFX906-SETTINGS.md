# gfx906 / MI50 settings ledger

Every switch this fork sets for AMD MI50, with the number it was measured at and the work item that
measured it — **including the ones that were measured and rejected**, because those are what stops the
next person from trying them again.

Rule behind the whole file (02.12.): *a gain that is proven at the pillar becomes the default, not an
opt-in.* So this is not a menu — it is `start-maya.sh`, and the script carries the same value and the
same number in a comment next to each line.

**How a number is read.** `AR` = the autoregressive anchor: no drafter, one prompt, 200 new tokens,
`temperature=0`, four runs discarded, six measured, the figure taken from the engine's own
`predicted_per_token_ms` and never from wall clock or tokens/s. The AR anchor reproduces to **0.08 %**
run to run. `production` = the same request with the DFlash2 drafter — that path is **not**
deterministic (80 identical requests produced 62 different answers, 17.28 % spread across the answer
texts), so a production A/B is only valid when both arms produced the same `text_md5`. A SYNTH number
is a microbench and never a decision.

---

## 1. What `start-maya.sh` sets, and what it bought

| Setting | Value | Measured | Gate | Work item |
|---|---|---|---|---|
| `GPU` | `[0, 1, 2]` | three cards, layer split 15/15/15 (see `SPLIT`) | — | A435 |
| `SPLIT` | `15,30` → 15/15/15 | five placements measured; every shift away from 15/15/15 costs AR **+0.085…+0.413 %** and prefill +0.70/+1.33 % — the wall just moves to the next card | AR | A435, A114 |
| `CTX` / `KV` | 262144 / `int8` | capacity, not a speed lever on this box | — | start value |
| `PREFILL` | `2048` (not 4096) | equal-length chunks fill the three-stage pipeline: prefill 8,218 tok 31.05 → **29.46 s (−5.1 %)**, 32,818 tok 108.29 → **97.69 s (−9.8 %)**, 12,933 tok −10.9 %; AR decode unchanged (32.562 → 32.374 ms) | AR, prefill wall | A108 |
| `MAYA_GLM_PREFILL_MIN_CHUNKS` | `4,1024` | between 3k and 6k prompt tokens the planner splits into 4 × 1088 instead of 3 × 1408: 4k 18.03 → **17.63 s (−2.3 %)**, 3k **−4.7 %**, 5k **−3.3 %**; outside 3k…6k a no-op | mean KL **3.4e-3** (gate 2e-2), top-1 98.44 % | A324 |
| `MAYA_GLM_PREFILL_SUB` | `2048` | one mixer sub-batch per 2048-token chunk instead of two of 1024 — each dense projection is dequantised once per sub-batch and its weight read once per sub-batch: 8,222 tok 29.18 → **27.18 s (−6.9 %)**, 21,751 tok 68.99 → **66.87 s (−3.1 %, 315 → 325 tok/s)** | AR 29.319/29.342 ms against the 29.458 anchor, same text hash 2/2 | A580 |
| `MAYA_RAMDISK` | `1` | pack from the RAM disk instead of NVMe: load 85.8 → **33.4 s**, AR unchanged (32.27 ms) | AR | A115 |
| `MAYA_GLM_RAM_GB` | `25` | pins the host-RAM tier: deterministic over 3/3 starts, full slot coverage (13,265). Without it the tier wanders by ×1.7 and the engine starts reading from disk | 3/3 starts | A063 |
| `MAYA_GLM_CPU_SHARED` | `1` | one shared CPU pool instead of two: 0.511 → **0.287 ms/expert**, 49.06 → **36.57 ms/token (−25.5 %)** | not measured (time only) | d177 |
| `MAYA_GLM_CPU_LANE` | `16` | 14 threads +30.0 %, 18 +1.7 %, 20 +3.3 %; re-measured 8 = +0.35 %, 32 = +0.17 % (both worse or noise) | AR, 6 rounds × 6 arms | d187, A229 |
| `MAYA_GLM_DEFER_CPU` | `2` | the CPU lane runs in the shadow of the attention: 35.21/34.89 → **33.54 ms (−4.7 %)**; 0 costs +1.05 %, 1 costs +2.03 % (6/6 rounds each) | KL 2.99e-4 (floor 2.05e-4) | d183, A229 |
| `MAYA_GLM_CPU_CONCURRENT` | `1` | 0 measured at −0.02 % = inside the noise, so the engine default stays | AR | A229 |
| `MAYA_GLM_HEADWISE_P2` | `1` | 32.660 against 33.433 ms = **−2.31 % AR** | bit-exact | A060 |
| `MAYA_GLM_KDA_PREP_A` | `1` | 33.036 ms = **−1.19 % AR**; both together 32.184 ms = −3.73 % | bit-exact | A060 |
| `MAYA_GLD_MV_LDS_ACT` | `1` | Q6_K GEMV with the activation in LDS (variant C): −37 % per kernel; **missing from the start chain once cost +11.9 % decode** | bit-exact | d208/d212, d223 |
| `MAYA_GLMD_PF_ATTN`, `PF_PV` | `fdot2` | −18 % attention each against the f32 path (prefill) | — | d186/d189 |
| `MAYA_GLM_TP_HEAD` | `1` | output head (Q6_K, 520 MB) split over the cards: **835.0 → 353.9 µs** per token (−57.6 %) in the engine; pillar probe is inside the fetch noise. Only active on the tensor-parallel path | text bit-exact | A340 |
| `MAYA_GLM_GU_SPLIT` | `1` | `moe_gate_up` without the dead `ei == k` branch: 128 VGPR / 44 B priv / 13 spills → 61 / 0 / 0, two blocks per CU; **27.920 → 27.056 ms/token (−3.10 %)**, 10/10 | bit-exact | A322 |
| `MAYA_GLM_MV_ROWS_FORM` | `1` | two rows per warp in the four-column draft GEMV (`<T,4,2>`): draft 7.317 → **6.443 ms/round (−11.9 %)**, token −1.13 ms (−1.5 %), acceptance unchanged; 118/127 → 83/84 VGPR | text 18/18 byte-identical | A565 |
| `SPEC` | `4` | draft window of four tokens | see below | A386, A359 |
| `SPEC_MIN_P` | `0.5` | with `SPEC=4` and `DFLASH_MIN=1`: **19.73 against 20.18 ms/token (−2.24 %)**, second run −2.10 %, 6/6 interleaved rounds, same text hash. 0.75 **without** a window cap was measured earlier as the better value because there the drafter drafted the whole block and the cut threw it away | production, same `text_md5` | A386, A226 |
| `MAYA_GLM_DFLASH_MIN` | `1` | the cut trims only the tail, never the head: at least one draft is kept, so no round pays 13.3 ms of draft for nothing (32 % of the rounds did) | text bit-exact | A386, A517 |
| `DFLASH` | the model's draft block, on | **19.72 ms/token = 50.7 tok/s** on the production path against 32.2 ms/token AR | production | A387 |
| `EXPERT_PROFILE` | empty by default | a route profile from real traffic: AR 31.749 → **31.547 ms (−0.64 %)**, VRAM hit 98.04 → 98.37 %, load 27.4 → 26.6 s. The file is machine-specific — build it yourself with `tools/make_profile.py --glm --reorder` | AR, 3 rounds × 3 arms | A107 |

The AR anchor is one command away, by design: `DFLASH= ./start-maya.sh` starts without the drafter and
without MTP. It is the reproducible reference (0.08 %) and the arm every kernel change is judged at.

### Why `SPEC_MIN_P` is 0.5 and not 0.75

`SPEC=4` caps the window at four tokens, so `p_min`/`p_cum` are out of work and the whole block is
paid. `MAYA_GLM_DFLASH_T` (the fixed-window switch) stays **empty** on purpose: it owns the window and
makes `SPEC_MIN_P` ineffective, and `T=2` is worse than the cut (23.1 against 21.7 ms). The measured
window curve is flat from T=3 to T=6 (40.6 → 41.6 ms, +0.02 rows per row) while the draft grows
8.4 → 13.7 ms (+1.8 ms per draft) and tokens/round saturate at 2.3–2.5. Never pin below 3 (A359).

---

## 2. Measured and rejected — do not set these

| Setting / idea | Measured | Why it stays off | Work item |
|---|---|---|---|
| `MAYA_GLM_MLA_DOT2` | KL **3.8e-2** (gate 2e-2) | the dot2 form of the MLA path is not accurate enough here | A050/A055 |
| Batched (non-pipelined) verify window, whole `WIN_*` family | **+72.0 %** (39.877 against 23.181 ms/token, 2 rounds, 8 starts) | pipelined is the measured optimum; `WIN_STAGGER/WIN_ONCE/WIN_BATCH/WIN_ALLCPU/WIN_CPU/WIN_THREADS` hang off the batched window and are dead with it | A136 |
| `PROMOTE_SWAP=1 PROMOTE=64` | **+2.66 %** (28.592 → 29.243 ms), 6 starts per arm | it drives both budgets, so the extra went into refills (7.16 → 7.83 fetches/token); the demotion swap it targets never runs (bg_down = 0 in 6/6 starts) | A274 |
| `PROMOTE_FILL=96` | **−4.55 %** (−1.36 ms/token) | the whole win is the fetch counter (8.55 → 7.14) and the placement that comes with it: KL 3.1e-1 (gate 2e-2). Time gain real, quality gate failed | A272 |
| `MAYA_GLM_RAM_RESIDENT=1` | bit-identical (md5 9809bf89 both), 36.79 against 37.10 ms | inside the block spread and +672 pinned slots per card for nothing | A311 |
| Asymmetric split (13/16/16, 11/17/17, 17/17/11, …) | +1.00 / +2.50 / +3.49 / +2.55 %; one arm −0.177 % under one tier and +0.90 % under the other | every shift lowers the VRAM slot count and raises fetches/token, 5–7× larger than the PCIe difference per fetch | A114 |
| `MAYA_GLM_WIN_DSA_PREP_BATCH`, `WIN_DSA_SELALL_WIN` | **−0.16 %** with a 7.5 % order effect | 270 launches fewer per window buy nothing: the window hangs on mv/waits, not on submission | A455 |
| `MAYA_GLM_PREFILL_MIN_CHUNKS` for prompts < 3k | +0.1 … +9.3 % | below 3k tokens the floor is ≥ the plan, so the switch cannot act (443 tokens are indivisible at a 256-token floor) | A297 |
| `MAYA_IQ_MV_NS` (ds4 engine) | +0.39 / +0.14 % at the pillar; the kernel default was switched off again | `ds4_iq.cu` is not linked into the GLM engine `maya` (which runs `glmf::mv_kernel_t`) — a −20.6 % kernel in the wrong engine | A424 |
| `MAYA_GLM_MV_ROWS_FORM=2` | the measured loser of A565 | it builds a form table at runtime; the flat form (`1`) is what bought the 1.5 % | A565 |
| Fusing the draft path's launches | launches 100 → 54 per round, draft **−2.71 %**, pillar +1.28 % (wrong sign) | the draft path is not launch bound — 50 launches are 0.33 ms of 13.1 ms | A139 |
| More rows per block in the down kernel (`NR=2`) | 118.94 → 122.30/123.49 µs (−3.2/−3.6 %) | buys a 4th wave (77 → 64 VGPR), pays +33 % instructions per row | A317 |
| LDS staging of the weights; 16-byte aligned loads; several blocks in flight | each slower, measured, reverted | the quantised matvec here is issue/latency-bound, not load-width-bound | cheat sheet |
| EXL3 weights on gfx906 | ns/weight **2.50** against the 0.63 gate; −7.4 % on the dot product | not competitive on this card, and the quality at equal bit rate is the same (KL 0.0323 IQ4_K_M against 0.0807 EXL3, top-1 89.2 % against 83.1 %) — the bit-rate advantage disappears | A217, A215, A216 |
| Refill during the TP3 verify window (`MAYA_GLM_PROMOTE=8`) | **+13.1 %** (32.892 → 37.197 ms/token, three measured requests; fetches 9.21 → 12.41 a token) | the refill displaces the experts the next token routes to; under tensor parallel it is already off by source default (`bg_n = tp_on() ? 0 : 8`), so this switch is an opt-in loss, not a lever | this ledger |
| Overlapping the demand fetch **inside** the TP3 verify window | the measured ceiling is **23.128 ms** (window width 4) and **23.834 ms** (width 3) — with the fetch removed *completely* | above the 21.667 ms of the same layout without a drafter and above the 20.835 ms the drafter-free TP3 path reaches on the same binary: at zero fetch the window is still 2.3 ms the slower path, so no overlap can pay | this ledger |
| IQ2_S sign table in LDS (`rows_dot_rdna`, `LUT=true`) at the window's gate/up launch | SYNTH, same grid, same process: **+0.92 / +1.98 / +1.98 / +2.13 %** (T=1…4, 290.36 / 525.17 / 747.90 / 980.13 → 293.04 / 535.55 / 762.68 / 1001.05 µs), h and out byte-identical; pillar, production path: pairs +1.30 / −2.96 / −0.43 % = inside the path's own spread | −1.9 % instructions (3610 → 3541, −66 `v_mul`) and 16 more `ds_read_b128` per launch change nothing in a `wait_global`-bound kernel at one block per CU (128 VGPR both arms). The −7.1 % once attributed to this table came from the single-launch arm's grid row, not from the LUT | A431 (A043, A265, A410) |

### The demand fetch costs 0.7–0.85 ms and the verify window cannot pay for it (2026-12-12)

One binary (the production build), one layout family (tensor parallel over three cards, `MAYA_GLM_TP=3
MAYA_GLM_TP_RAM=1`), 200-token requests, `temperature=0`, four requests discarded per process. The
fetch was not modelled: `MAYA_GLM_TRUNK_KEEP=0` leaves every non-resident expert out of the route
(`glm_fast_path.cu`, the trunk-keep block, and `glm_window.cu` for the window), which removes the PCIe
pull, the host round trip and the expert's own compute — an upper bound on any overlap, not a target.

| Arm | ms/token (median) | RAM fetches/token | VRAM hit |
|---|---:|---:|---:|
| TP3 + drafter, refill **on** (`PROMOTE=8`) | 37.197 | 9.02 / 12.41 / 14.38 | 97.0–97.9 % |
| TP3 + drafter, refill **off** (= today's default) | 32.892 | 6.74 / 9.21 / 12.03 | 97.5–98.5 % |
| TP3 + drafter, fetch **ablated** | **23.128** | 0.17–0.33 | 99.8–99.96 % |
| TP3 + drafter, width 3, fetch ablated | 23.834 | 0.12–0.20 | 99.95–99.97 % |
| TP3 **no drafter** (AR) | 20.869 | 5.53 / 4.49 / 3.33 | 98.3–99.0 % |
| TP3 no drafter, fetch **ablated** | **17.911** | 0.12–0.20 | 99.94–99.96 % |

Over all 26 measured requests: `ms/token = 23.938 + 0.837 × fetches/token` (R² 0.88); the two paired
differences are 1.06 and 1.07 ms a fetch. Two conclusions stand:

- **The verify window is closed on this axis.** Even with the fetch entirely gone it decodes at 23.1 ms,
  which is 6.7 % above the same layout without the drafter and 11.0 % above the drafter-free path — the
  window's row price (≈19.4 ms a row) plus two TP collectives a layer is what costs, not the fetch.
- **The drafter-free path is where the same lever is worth work.** Removing the fetch there is −14.2 %
  (20.869 → 17.911 ms; the ablation also drops the experts' own compute, worth 0.19 ms, so the ceiling is
  18.10 ms and still 7.5 % under the anchor), i.e. 0.69 ms a fetch against ~0.46 ms of layer compute:
  the copy fits inside the layer. That is the configuration to build the within-layer overlap in (split the wait from the copy,
  compute the resident experts' gate/up in between, keep the down pass and its plan order untouched so
  the arithmetic stays bit-exact).

`MAYA_GLM_MISS_SKIP_W` does **not** reach the verify window — `fast_moe_window` passes `miss_skip_w =
0.0f` to the routing call, so that switch measures nothing there; `MAYA_GLM_TRUNK_KEEP=0` is the ablation
that works.


### Not a switch — source changes that are in the binary

Some of the gains on this card are not environment variables and cannot be turned on from the start
script. They are listed so nobody looks for a flag:

- `router_shexp_mv` fusion (A171): one grid instead of two, AR 32.165 → 31.666 ms (−1.55 %), bit-exact.
- `hc3` Sinkhorn with DPP/ds-swizzle (A167): hc_attn −6.1 %, hc_ffn −6.7 %, AR −0.686 %, bit-exact.
- `moe_wait` + `moe_fetch` as one launch (A160): −0.074 %, bit-exact.
- One dispatch per TP collective (A333): TP3 AR −0.59 %, bit-exact.
- Refill off under tensor parallel (A369): TP3 AR 26.873 → 21.667 ms (−19.4 %), logits bit-identical.
  It is a source default (`bg_n = tp_on() ? 0 : 8`), not an env value, because the same switch costs
  **+9.7 %** on the layer-split path.

---

## 3. Candidates that are NOT in the start script

Measured in a microbench or in one arm only, not yet at the pillar — they must not become a default:

| Candidate | Status | Work item |
|---|---|---|
| Prefill MMQ A2 | −23 % waits, bit-exact in SYNTH; waits for the engine A/B | A086 |
| `MLA-block` rewritten (144.5 → 59.7 µs per layer) | 2.4× in the kernel, **0.0 % end to end**: that phase window is host-timed and the GPU idles > 2 ms per token there | A128/A206 |
| `WIN_COMMIT_WAIT`, `WIN_LANES` | not part of the batched window, still open | A136 |
| `MALLOC_ARENA_MAX=2` | +6.5 % in a foreign measurement, not reproduced here | A106 |
| `mv_kernel_t` with `MAYA_IQ_MV_NS` semantics | the −20.6 % kernel in the *right* engine; unmeasured | A452 |
| Stream-K over K for the expert gate/up (`moe_gate_up`) | **not measured, geometry closes it for the task shape:** the live grid is `(n_ff/32, k)` = 64 × k blocks (`glm_fast.cu:6940`, `GU_ROWS` 32), i.e. 512 blocks at k=8, 256 at k=4 and 63–84 at TP3 1/3 width (672 rows/card, A322); capacity is 120 resident blocks (60 CU × 2 blocks/CU at 61 VGPR, A322). Variant a fires only while `tiles < slots`, and at 64 tiles the Stream-K plan yields 118 blocks — **the same single wave** (fill 0.53 → 0.98), so zero idle is saved for 720 KB of scratch plus an atomic fixup. The one live shape where it fires is 63–84 blocks (TP3 1/3), and there the ordered float sum makes it a KL-gate change, not a bit-gate one. Prototype planner + kernel + host model: `run/kette/A026/A026/w1/kernel.hip` (compiles, `SELFTEST ok`, 947 instr / 52 VGPR / 0 spill) | A026 |

---

## 4. Reproducing the two anchors

```sh
# AR anchor - no drafter, no MTP. 32.2 ms/token, spread 0.08 %.
DFLASH= MAYA_GLM_NO_MTP=1 ./start-maya.sh

# production anchor - DFlash2 drafter. 19.72 ms/token = 50.7 tok/s on 200 tokens of prose.
./start-maya.sh
```

Both are read from the engine's own timing (`predicted_ms / predicted_n`), one request at a time,
200 new tokens, `temperature=0`, four requests discarded first. Do not compare across layouts: the
tensor-parallel path (all cards hold all 45 layers) and the layer-split path (15 layers per card) are
different machines for this purpose, and a number without its layout is not a number.

### Re-measured after this file was written (2026-12-10)

The start script above was measured against both anchors on the same box, same binary (md5 `e2e04039`),
layer split 15/30/45, engine started by *this* script alone - the config it generates is argument-for-
argument identical to the one the box was running before, and the process environment differs only by
switches that were already part of the production set (gate `GUELTIG`, all defaults present):

| Arm | six measurements (ms/token) | median | rate | span |
|---|---|---|---|---|
| AR (`DFLASH= MAYA_GLM_NO_MTP=1`) | 29.4575 · 29.4545 · 29.432 · 29.4605 · 29.4815 · 29.459 | **29.458** | 33.9 tok/s | 0.17 % |
| production (DFlash2) | 20.193 · 18.886 · 20.047 · 19.089 · 19.163 · 19.955 | **19.559** | 51.1 tok/s | 6.68 % (text trajectory, not the clock) |

The AR spread is the 0.08 % reference class; the production spread is the answer-text trajectory this
build has at `temperature=0` (six requests, six different answer texts), which is why the production
number is a median over six and never a single run.

## 5. Prefill: what moves it and what does not

Prefill is the side of this rig that does not improve with more cards, and it is worth writing down
why, because it is the one place where the MI50 box looks clearly worse than a small modern rig.

**Anchors on this rig (GLM-5.3-Flash, Maya-M, IQ2_S, 3 cards, 125 W):**

| Workload | Prefill | Source |
|---|---:|---|
| 21,752-token prompt, `--prefill 4096`, 6 chunks — measured 92.5 s | **235 tokens/s** | d232-prefill §4 |
| the same prompt at `--prefill 2048` (11 chunks) | **330 tokens/s** (projected from 5.1 s chunks) | d232-prefill §4 |
| 21,751-token prompt, `PREFILL=2048` + `MAYA_GLM_PREFILL_SUB=1024`, 3 runs | **315.3 tokens/s** (68.99 s, median) — the projection below, now measured | A580 |
| the same prompt, `MAYA_GLM_PREFILL_SUB=2048`, 3 runs | **325.3 tokens/s** (66.87 s) | A580 |
| 8,219-token prompt, `SUB=2048` | 29.18 → **27.18 s (−6.9 %, 301 tokens/s)** | A580 |
| 6,963-token prompt, 2 chunks of 3,520 | **230 tokens/s** (30.2 s) | d226 |
| 8.2k prompt, `PREFILL=2048` vs `4096` | 31.05 → **29.46 s** (−5.1 %) | d177 |

So the prefill class of this box is **185–330 tokens/s** (368 at 131k, see below), and the chunk size is the switch that moves
it: a chunk costs ~0.8 s of fixed work plus its data, `2048` is the optimum on an agent-typical prompt,
`1024` loses again to the fixed part.

**Where a 2048-token chunk's wall goes (measured 2026-12-11, A580).** The engine prints one line per
chunk (`glm_prefill.cu:5036`), so the split is read, not inferred:

```
CUDA1 (layers 15-30)  wall 4,880 ms | copy lane 4,520 ms: copies 207 @ 11.8 GB/s (= 220 ms of DMA)
                                      | ring wait 1,628 ms | mixer windows 2,684 ms
                      pcie 2.44 GB (all from the RAM tier) | experts staged 306, resident 33
CUDA0 (layers 0-15)   wall 4,544 ms | copies 29 | ring wait 0 | mixer windows 3,348 ms | pcie 0.16 GB
```

Two findings that set the next rounds: the arithmetic (`mixer windows`) is 55–73 % of the chunk, and the
expert staging is *not* bandwidth — 2.4 GB at 11.8 GB/s is 220 ms, the other 1.6 s is the ring waiting
for a staging slot (12 slots, `NG=3 × GE=4`, `glm_prefill.cu:721`). Cards 1 and 2 hold 222–249 of 256
experts per layer in a 28.2 GB pool on a 32 GB card, so ~300 experts per chunk are fetched one group at
a time. A prestage ring of 19 slots (163 MB, `MAYA_GLM_PRESTAGE=32`) measured **no change**
(27,171 against 27,178 ms at 8.2k) — it competes with the same pool.

**Two numbers in this tree are wrong and are withdrawn here:**

- "958 / 962 tokens/s at 32K" — 958 was the **milliseconds of one 4096-token chunk of the `gemm gate/up`
  phase** (d165 §3), and 962 is a **Strata** figure (QFN on 4× RTX 5060 Ti, model fully in memory, no
  staging over 45 layers). Neither is an MI50 end-to-end rate.
- "the stages run one after another, so the sum is work / bandwidth of one card" — that run reports
  14.3 + 15.2 + 15.1 s of stage time inside 30.2 s of wall time, i.e. the chunks **do** overlap.

**Long context, measured (2026-12-11, A579).** The same three cards, same binary (`e2e04039`), layer
split 15/30, one prompt of **131,053 tokens** (the pillar text behind a filler, chat template counted
by `/tokenize`), 200 new tokens, `temperature=0`, four requests discarded. The two arms decoded the
**same text** (sha256 `3b93f7488324f58f` in all twelve answers, enforced with the engine's
`MAYA_GLM_SPEC_FOLLOW`), so the trajectory is out of the comparison:

| Arm | prefill (fresh prompts, cache_n = 0) | decode ms/token (3 measured) | rate |
|---|---:|---:|---:|
| production (DFlash2) | 368.8 · 368.1 · 367.5 → **368.1 tokens/s** | 33.402 · **33.641** · 33.686 | **29.7 tok/s** |
| AR (no drafter) | 367.0 · 366.4 · 366.4 → **366.4 tokens/s** | 45.211 · **45.222** · 45.234 | **22.1 tok/s** |

Two things this settles:

- **Prefill does not get slower with a long prompt; it gets faster.** 368 tokens/s at 131k against
  the 235–330 tokens/s class above at 8–22k. The engine log says why: `expert cache 96.1–99.1 % hit`
  — by the second chunk the expert set is warm, and long chunks amortise the per-chunk fixed cost
  better than a 8k prompt does.
- **The long context costs both arms almost the same absolute amount**: 19.559 → 33.641 ms
  (production) and 29.458 → 45.222 ms (AR); both values measured, the difference is not. The KV read
  grows per *round*, and a production round carries ~2.4 tokens.
- **The 131k KV costs no extra VRAM**: `glm vram:` reports 0.6 GB free on each card before and after
  the 131k read — the state is reserved for `--max-context 262144`.

Against a 2× RTX A6000 entry that lists 131k-token prompts at 60.7/50.9/32.1 tokens/s decode and
1726/1629/1298 tokens/s prefill: at the same context length this rig stands level with the entry's
**slowest** decode column (29.7 against 32.1) and **3.5× under** its slowest prefill (368 against
1298). Which three configurations those three columns are is not stated in the entry, so only the
weakest column is a fair comparison — that is the line to quote, not an average.

## 6. Prefill MoE: the grouped-ragged decomposition, measured (2026-12-11, A035)

Today's prefill calls `moe_gate_up_kernel` once per token, so a prefill chunk re-reads each expert's
gate/up rows once per token that routes to it. The alternative — one work item per (expert, m-block of
8 tokens, 32-row tile), weights read once per m-block — was measured against today's decomposition in
one harness, both arms with the same arithmetic (int8 rows, dp4a, one fp32 row scale), replayed over a
**captured routing log** (42 layers x 3,170 tokens, top-8 of 288: 1,065,120 pairs, per-expert count
min 1 / median 62 / max 2,331).

| replay | per-token (today) | m-block of 8 | factor | weight bytes |
|---|---:|---:|---:|---:|
| full captured distribution, 42 layers | 88,462 ms | 17,977 ms | **4.92x** | 7.69x fewer |
| engine chunk, 390 tokens per layer | 259.2 ms/layer | 59.2 ms/layer | **4.37x** | 6.09x fewer |
| one expert, 2,331 tokens | 329.0 ms | 46.1 ms | 7.14x | 8.00x fewer |
| one expert, 8 tokens | 1.11 ms | 0.61 ms | 1.82x | 8.00x fewer |

- The two arms are **bit-identical** (51,937,280 values, 0 differences): the split is exact, the integer
  K-sum is associative, one float expression per output.
- Achieved weight rate: 202 GB/s today's arm, 129 GB/s grouped (26 % / 17 % of the measured 775 GB/s
  ceiling). The grouped arm loses 1.57x per byte; that is where a third of the byte gain goes.
- Anchor: at the engine's 2.5625 bpw density the today-arm costs 259.2 x 2.5625/8 = 83.0 ms per layer
  chunk against the engine's measured 83.3 ms MoE wall per layer — the harness reproduces the engine's
  rate to 0.4 %, so the ratio is transferable. With gate+up at 2/3 of that wall (5.374 against 2.687 MB
  per expert) the grouped arm predicts ~12.7 ms, i.e. **-42.8 ms per layer chunk, -51 % of the MoE
  wall** (if the whole 83.3 ms were gate+up: -64.3 ms, -77 %).
- Not yet proven: the pipeline. The engine may already group up to 4 tokens (`wd_mu = 4`), and launch
  overlap can shrink the gain. Wire the decomposition onto the IQ2_S row path and measure the pillar
  first.
- Stream-K stays out: with 64 tiles per expert against 120 resident block slots it is the same single
  wave, so it saves no idle time (A026, geometry, no measurement needed).
- Open: why the m-block arm runs at 129 GB/s instead of 200 (110 VGPR, 2 blocks/CU, the 8-token inner
  loop). LDS staging of the activation is the next candidate.

### Measured after this file was first written (11 December, A579 / A580)

The prefill numbers above are the 30 November state. Two measurements have moved them:

| Workload | then | 11 December | source |
|---|---:|---:|---|
| 21,752-token prompt | 235 t/s (projected 330 at 2048-chunks) | **315 t/s baseline, 325 t/s with `PREFILL_SUB=2048`** | A580 |
| 8,222-token prompt | — | **280.7 → 301.4 t/s** with `PREFILL_SUB=2048` (−6.87 %) | A580 |
| 131,053-token prompt | *never measured* | **368.1 t/s** (prod) / 366.4 (AR), spread 0.4 % / 0.2 % | A579 |
| chunk sweep 1024 / 2048 / 4096 | projected | **306.6 / 336.2 / 320.7 t/s** measured; `c0 = 800.5 ms` fixed per chunk, `c1 = 2.101 ms/token`, optimum 2035 tokens | A023 |

**`MAYA_GLM_PREFILL_SUB=2048`** (mixer sub-batch, was 1024) is in `start-maya.sh` as the default: −3.07 %
at 21,751 tokens and −6.87 % at 8,222 tokens, both signs negative, spread inside the arm ≤ 0.4 %. It
costs VRAM: the prompt path borrows 1,169 → 1,884 MB, so the pool holds ~86 fewer experts while a
prompt runs. Set `MAYA_GLM_PREFILL_SUB=1024` to get those experts back.

**Decode at 131K context** (same layout, same binary, all twelve answers one sha `3b93f7488324f58f`):

| arm | ms/token | tokens/s |
|---|---:|---:|
| production (DFlash2) | 33.641 | **29.7** |
| AR (no drafter) | 45.222 | **22.1** |

So decode at 131K is **1.7× the short-prompt cost** (19.559 → 33.641 ms production), and the drafter
still saves 25.6 % there. Any comparison against a leaderboard row measured at 131K has to use these
numbers, not the 50.7 of a short prompt.

---

## 7. The 12-13 December batch: what is now in the tree, and what is closed

Same rule as everywhere in this file - a proven gain becomes the default, and a lever that lost is
written down with the number it lost at. None of the entries below are environment switches in
`start-maya.sh` unless the switch column says so: four of them are code defaults in the kernel tree,
which is the stronger form of the same decision.

| Item | Atom | Mechanism | Measured | Verdict |
|---|---|---|---|---|
| A675 | `moe_down<18,4>`, `T == 18` | `#pragma unroll 1` on the row dot, 121 → 44 VGPR | pillar 29.343 → **29.034 ms/token (−1.05 %)**, 6/6 pairs, bit-exact | **in the tree** |
| A692 | `moe_down<18,4>`, `T == 18` | `int4` `load_xv` + `base + r*drb` instead of the `rows[4]` pointer array, 35 VGPR | kernel −8.01 % (19.3 MB) / −6.31 % (9.6 MB); pillar −0.0935 ms (**−0.33 %**), prod −0.0511 ms (−0.22 %), bit-exact 150/150 | **in the tree** (gate formally 2/3, extended block 5/6 - see the roadmap entry) |
| A688 | `mv_shexp_mix` | two rows per warp, no entry barrier, `nb == 16`, unroll 4 | SYNTH −12.4 %; prod **−0.493 ms/token (−2.11 %)**, bit-exact | **in the tree** (`c5457ed5`) |
| A693 | `mla_split` | 8-element LDS staging, mask-free score, `ds_read_b128` PV, unroll 4, out-of-cell skip | kernel −57.9…−60.1 % on four shapes, 0/4,802,816; pillar **28.4447 → 27.6472 ms (−2.80 %)**, 6/6; prod **23.1337 → 22.3874 ms (−3.23 %)**, 4/4 | **in the tree**, `MAYA_GLM_MLA_VOPT` default on at `kv_lora == 512` |
| A690 | `moe_gate_up<22,16>` | LDS staging of the activation, persistent CTAs, `NW=8`, serial unroll | best bit-exact arm −8.00 % on SYNTH, at the pillar **+0.020 ms** mean, 1/3 negative; `NW=8` −19.11 % but not bit-exact | **do not set** |
| A691 | `varc::mv_c14` small shapes | barrier-free unroll 4, 128 threads, 32-block chunks, split-K 2 | −2.97 % on one shape, **+4.26 %** and **+40.64 %** on the others; split-K lossy | **closed**: 1.71 waves/CU has no air |
| A694 | `hc3` | phase-1 overlap, reduction trimming, `float4` LDS reads | best −1.99 % SYNTH → −0.027 ms/token projected | **closed** under the 2 % synth gate, no engine build |
| A695 | `moe_route` | parallel warps + DPP top-k | **unreachable live**: needs `!rank_sel`, the 288-expert pack sets `rank_sel = 1`; inert arm +0.09 % AR / +0.33 % prod | **do not build again** |
| A696 | `moe_down<21,4>` | the A675 serial unroll at `T == 21` (121 → 58 VGPR) | 6/12 pairs on raw ms/token, no majority | **not adopted**; the mechanism stays at `T == 18` |
| A697 | `rdna_shared_down` | 2 rows/warp Q8_0 specialisation | **dead gate**: live pack is `sh_type = 14` (Q6_K) on all three cards | **reverted**; A697b (Q6_K through `varc::mv_c14`) in flight |

Two rules came out of this batch and are worth more than the entries:

1. **Prove the arm is live before you measure it.** A695 and A697 were both built, both measured on
   empty cards, and both turned out to sit behind a gate the live pack does not satisfy. Their
   synthetic numbers were real and applied to nothing. The trace line is now part of every kernel
   item's first step, not its last.
2. **Price a kernel at the token, in the same window, one binary, the switch as the only
   difference.** A693's two predecessors both produced 16-59 % on the kernel and zero at the token;
   the third landed −2.80 % because the same binary ran both arms and the pairing was interleaved.
