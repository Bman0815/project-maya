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
| `MAYA_RAMDISK` | `1` | pack from the RAM disk instead of NVMe: load 85.8 → **33.4 s**, AR unchanged (32.27 ms) | AR | A115 |
| `MAYA_GLM_RAM_GB` | `25` | pins the host-RAM tier: deterministic over 3/3 starts, full slot coverage (13,265). Without it the tier wanders by ×1.7 and the engine starts reading from disk | 3/3 starts | A063 |
| `MAYA_GLM_CPU_SHARED` | `1` | one shared CPU pool instead of two: 0.511 → **0.287 ms/expert**, 49.06 → **36.57 ms/token (−25.5 %)** | not measured (time only) | d177 |
| `MAYA_GLM_CPU_LANE` | `16` | 14 threads +30.0 %, 18 +1.7 %, 20 +3.3 %; re-measured 8 = +0.35 %, 32 = +0.17 % (both worse or noise) | AR, 6 rounds × 6 arms | d187, A229 |
| `MAYA_GLM_DEFER_CPU` | `2` | the CPU lane runs in the shadow of the attention: 35.21/34.89 → **33.54 ms (−4.7 %)**; 0 costs +1.05 %, 1 costs +2.03 % (6/6 rounds each) | KL 2.99e-4 (floor 2.05e-4) | d183, A229 |
| `MAYA_GLM_CPU_CONCURRENT` | `1` | 0 measured at −0.02 % = inside the noise, so the engine default stays | AR | A229 |
| `MAYA_GLM_HEADWISE_P2` | `1` | 32.660 against 33.433 ms = **−2.31 % AR** | bit-exact | A060 |
| `MAYA_GLM_KDA_PREP_A` | `1` | 33.036 ms = **−1.19 % AR**; both together 32.184 ms = −3.73 % | bit-exact | A060 |
| `MAYA_GLD_MV_LDS_ACT` | `1` | Q6_K GEMV with the activation in LDS (variant C): −37 % per kernel; **missing from the start chain once cost +11.9 % decode**. Re-measured on the head (154880 x 4096, 520.40 MB): 1193.28 us = 436.1 GB/s against 1388.51 us = 374.8 GB/s for the x-direct form (TP3 slice 371.65 against 476.56 us, −14.06 %/−22.01 %, bit-exact) — the shipped form is the best of six arms, and 128/64-thread blocks cost +18.98 %/+86.11 %. The switch reaches the engine through the generated config, not the environment: an environ check says 'off' while the log says 'on' | AR kernel / SYNTH | d208/d212, d223, A418 |
| `MAYA_GLMD_PF_ATTN`, `PF_PV` | `fdot2` | −18 % attention each against the f32 path (prefill) | — | d186/d189 |
| `MAYA_GLM_TP_HEAD` | `1` | output head (Q6_K, 520 MB) split over the cards: **835.0 → 353.9 µs** per token (−57.6 %) in the engine; pillar probe is inside the fetch noise. Only active on the tensor-parallel path | text bit-exact | A340 |
| `MAYA_GLM_GU_SPLIT` | `1` | `moe_gate_up` without the dead `ei == k` branch: 128 VGPR / 44 B priv / 13 spills → 61 / 0 / 0, two blocks per CU; **27.920 → 27.056 ms/token (−3.10 %)**, 10/10 | bit-exact | A322 |
| `mvc_rows` (source) | Q6_K, `nc == 2` → `2` | the draft head at two columns: SYNTH 2.309 → **1.430 ms** (225 → 364 GB/s, 0 of 309.760 values differ); in the engine head 2.195 → **1.083 ms**, draft 7.58 → 5.35 ms a round, T=3 pillar 33.852 → **32.608 ms/token (−3.68 %, 3/3, same text)**. The rules for 4 columns are A565's form table, for 8+ `mvc_rows`' own two | SYNTH + engine, bit-exact | A655 |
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
**And the curve does not turn at long context (A419, 9 Dec):** with the control at the 0.75 cut,
T=4 is the best fixed window at 84, 4,784 and 15,914 prompt tokens — 22.087 against 23.448,
26.279 against 26.398, 26.505 against 27.840 ms/token (layer split, interleaved in one process,
18/18 paired rounds negative). No `T = f(L)` is needed; the size of the gain follows the control's
hits per round (2.08 / 2.63 / 2.44 tokens), not the context length. The one open point is the cut
the measurement used: A386's 0.5 cut is not in this A/B (A639).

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
| The TP3 verify window as a speed lever, at `spec` 3/4/8/16 | **+43.0 %** first measurement per process (30.798 against 21.539 ms/token), medians 29.296/31.021/43.704/45.389 against 20.832 | the narrowest window is the cheapest and still loses: fetches/token grow with the column count (8.3 → 13.2 against 4.5), and under tensor parallel the window is always the `batched` form (`glm_dflash.cu:1804` needs `split_next_`) that A136 measured at +72.0 % against pipelined | A403, A388 |
| Wider verify windows on the production layer split (`strata_tune.spec` 5/6/7) | spec=4 **23.409** ms/token against spec=5 **23.852**, spec=6 **24.806**, spec=7 **25.103** (+1.89 / +5.97 / +7.24 %), 9/9 paired requests per arm, one process, text sha `3b93f7488324f58f` in 12/12; draft 6.88 → 13.45 ms/round while tokens/round stay at 1.809 → 1.802 | the draft chain is serial: every extra row costs round time (+0.60 ms per drafted row, regression over 1318 rounds) and buys no tokens — acceptance per draft falls 37.9 → 28.3 %. The T-1 column of the stats proves the arms differ (max 3/4/5/6 drafts per round at spec 4/5/6/7), so this is not the same arm measured twice. `SPEC=4` stays | A405 |
| TP3 + drafter with **every known brake at once** (`PROMOTE=0`, `MV_ROWS_FORM=1`, `SPEC=4`, no profiling) | **32.942 ms/token**; with `SPEC=3` **29.784**; layer split + drafter **20.680**, anchor **19.559** (+44.0 % / +52.3 %) | the combination was already the default: `bg_n = tp_on() ? 0 : 8` (`glm_fast_path.cu:6897`), `MV_ROWS_FORM=1` and `SPEC=4` sit in the settings file. The identity arm (`PROMOTE=0` spelled out) counted the **same** fetches to the last digit (6.74 / 9.21 / 12.03) and produced the same three text hashes as the default arm (+0.18 %), and `PROMOTE=8` moved that same arm by **+13.25 %** — the switch works and is already off. What is left is placement, not a switch: **4.74-12.03 RAM fetches a token against 0.01-0.19 in the layer split**, at 0.706 ms a fetch | A624 |
| `MAYA_GLM_TP_ONEK` (one-kernel collective) in the window | not measurable in this tree (no such switch); at the AR anchor −0.0142 / −0.0271 ms/token | what it removes is 99.5 % hidden at the anchor; the window has ~38 collectives per token, so ≤0.16 ms/token | A377, A383, A403 |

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

### What a VRAM budget below the default costs (A555, 11 Dec) — a price list, not a switch

`MAYA_GLM_POOL_GB` caps the expert pool per part. Nothing below is adopted; the default (auto, 84.2 GB
on three 32 GB cards) stays. AR path, layer split 15,30, RAM tier 25 GB, 200-token pillar, median of
three:

| pool total | 84.2 | 70 | 60 | 50 | 45 | 40 | 35 | 30 GB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ms/token | 29.59 | 30.91 | 33.42 | 44.91 | 52.26 | 59.02 | 64.61 | 76.75 |
| VRAM hit | 98.1 % | 96.1 % | 93.6 % | 87.6 % | 83.3 % | 80.8 % | 77.5 % | 71.6 % |

Piecewise linear, two knees that must not be smoothed: 0.09-0.25 ms/GB above 60 GB, 1.27 ms/GB from
60 to 35, 2.43 ms/GB from 35 to 30. The linear term is the PCIe promotion (8.3 MiB per promoted
expert, 0.71 ms/GB at 12.7 GB/s); the CPU lane costs a constant 0.41 ms per expert at every budget.
Do not read this as a recommendation to lower the pool — it is the price of doing so, and the reason
one instance per card does not carry (roadmap, A551/A555).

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
why, because it is the one place where the MI50 pair/triple looks clearly worse than the cards in the
upstream list.

**Anchors on this rig (GLM-5.3-Flash, Maya-M, IQ2_S):**

| Workload | Prefill | Source |
|---|---:|---|
| 6,963-token prompt, 2 chunks of 3,520, 3 cards, 125 W | **230 tokens/s** (30.2 s) | d226 |
| 8.2k prompt, `PREFILL=2048` vs `4096` | 31.05 → **29.46 s** (−5.1 %) | d177 |
| 32K prompt | *open* — the "958 tokens/s" in early summaries was **958 ms per 4096-token chunk** of the `gemm gate/up` phase (d165), not a rate | — |

**What extra cards do not fix.** A 6,963-token prompt took 30.2 s wall, while the three stages
reported 14.3 + 15.2 + 15.1 s = 44.6 s of stage time. The stage times therefore overlap (the chunks of
one stage run while another stage works), and the earlier reading of this run - "the stages run one
after another, the sum is work / bandwidth of one card" - does not follow from its own numbers. What
holds is the negative result: **adding a card did not raise prefill** in our runs, and the prefill
time sits in bytes per token and in the expert fetching, not in the number of stages. The honest state
is that the long-context prefill decomposition is **not measured yet** (part of A579).


---

## 2. Capability knobs added without moving a default (A551, 11 Dec)

Two switches exist only so that a measurement arm can reach a state the script previously could not
express. Neither changes what `./start-maya.sh` does when it is run as before.

| Setting | Value | What it does | Measured | Work item |
|---|---|---|---|---|
| `PARALLEL` | empty (unset) | passes engine `--parallel n` (= `MAYA_GLM_SEQS`); empty is today's serial serve | with `--parallel 3` one sharded instance ran three agent conversations at 15.35 tok/s engine rate against 33.42 tok/s at one stream; the drafter is not used at >1 conversation | A551 |
| `MAYA_INSTANCE` | `0` | `n>0` gives that instance its own lock file, run dir, config, logs and slot dir, so several one-card instances can run side by side | three one-card instances: 31.3 GB VRAM each (21.19 GB expert pool + 10.10 GB dense/KV/drafter), 26-30 GB RAM tier, 2.03 tok/s system throughput at three concurrent agent requests against 7.32 tok/s for the sharded instance | A551 |

Both are documented as rejections of the *layout* they were built to test, not as recommended
settings: one instance per card measured **slower** than one sharded instance under agent load at
three concurrent requests (see `GFX906-ROADMAP.md`, A551).

---

## 3. The TP prompt path's switch (A412, 12 Dec)

| Setting | Value | What it does | Measured | Work item |
|---|---|---|---|---|
| `MAYA_GLM_TP_PROMPT` | `0` (unset) | `1` routes prompts through `prefill_run_tp`: every member reads the same chunk, the driver sums the two half-layer results per layer | layer split unchanged (same text, -0.12 % prompt time on a 432-token prompt, class 0.08 %); TP3 with `1` runs the group's collectives and stops in layer 3 at the router defect (A411, "0 of 256 routes"), TP3 with `0` serves the same prompt through the token path (432 tokens in 11008.7 ms) | A412, A411 |

---

## 4. Rows per block of the bf16 tile GEMV (A413, 12 Dec) — measured, not adopted

There is no switch for this; it is a source constant (`MVC_ROWS` in the patch, `MV_ROWS` today). It is
listed here so that nobody proposes it a second time without the numbers.

| Setting | Value | What it does | Measured | Gate |
|---|---|---|---|---|
| rows per block of `mvc_kernel_bf16` | `8` unchanged (patch sets `16`) | 16 rows = 512 threads = 8 waves = 2 per SIMD; 2 blocks a CU stay (LDS tile unchanged at 32 KB) -> the 4 waves/SIMD that `MVC_FTILE=256` reaches with 4 blocks a CU, but with the x staging and the tile barriers shared by 16 rows instead of 8 | backbone 4096x4096: 405.9 / 407.0 / 405.8 us today -> **300.2 / 307.5 / 303.4 us**; but readout 1024x4096: 104.6 / 104.3 / 104.5 us (small tile) -> 114.7 / 114.2 / 114.1 us, because 16 rows a block halves the grid (64 blocks against 120 resident slots) | bit-exact 4/4 shapes, whole output; SYNTH only, no pillar |

Reason for the rejection as a default: it is not a property of the kernel but of the launch geometry —
it pays on the 4096-row shapes and loses on the 1024-row ones, so the adoptable form is a dispatch on
`n_out` (A635) plus a grid that does not quantise (A636). The patch is
`run/kette/A413/A413/w1/a413-patch.py`; it compiles in the real tree (rc 0, 42 VGPR, no spill) and has
not been applied there.

---

## 5. The LDS tile of the bf16 tile GEMV (A414, 12 Dec) — measured end to end, not adopted

| Setting | Value | What it does | Measured | Gate |
|---|---|---|---|---|
| `MVC_FTILE` of `mvc_kernel_bf16` | `512` unchanged (patch sets `256`) | halves the shared-memory tile per block, so the driver admits 4 blocks a CU instead of 2 (2 -> 4 waves a SIMD); the tile is a loop bound, so the instruction stream and the arithmetic do not change | kernel (today's tree, A413): backbone 405.9 -> 311.2 us; engine: production pillar 20.902 -> 20.464 ms/token (spread per arm 2-7 %, not provable), prefill 8k +0.40 %, 21k +0.35 %, and a canary at `MVC_FTILE=64` is identical (27066.2 / 63365.9 ms) | bit-exact 4/4 shapes (A361/A413); engine arms gate `GUELTIG` 8/8 |
| bf16 drafter arm (DSpine2) | not startable | `glm_dflash.cu:853` accepts only DFlash2 drafts, so the one path where this GEMV carries the round's bytes is closed in this tree | A361 on the older tree: 48.28/48.56 -> 43.47/43.55 ms per draft round | engine refuses to start |

Reason for the rejection: the win is at the kernel, but no live path in this tree consumes that
kernel (decode uses `ncol = 1` and never enters it; prefill is copy-lane bound, proven by the
canary). Whoever re-opens a bf16-heavy path should take `MVC_FTILE = 256` with it — the kernel
number is there, the engine number is not.

## 6. The draft head split under TP3 (A415, 12 Dec) — measured at the round, not set as a default

| Setting | Value | What it does | Measured | Gate |
|---|---|---|---|---|
| `MAYA_GLM_DFLASH_HEAD_SPLIT` | `1` on the arm, **not** in the start script | a DFlash2 draft's head GEMV (154880 x 4096, Q6_K) split over the vocabulary: rows `[0, 77440)` on the drafting member, `[77440, 154880)` on the helper that loads its own copy (a 248 MB `output.weight` half in its arena), each side its own slices' top-k candidates, one merge | draft column of the round 7.215 ms (split off) / 7.268 (helper half loaded, split off) -> 6.671 (split on), medians over 396 rounds each, all three arms with the same 1000 drafts and 602 accepted; window unchanged 79.010 / 79.023 / 78.933; at 0.396 rounds/token that is −0.54 ms/round = −0.21…−0.26 ms/token, and the token itself 33.596 against 33.593 ms/token, the helper-copy arm 33.860 (spread 32.1–38.1, not resolved) | texts bit-identical in all five requests of all three arms (same sha per position) |

Two things this entry exists for:

1. **The engine death of 08 Dec (A382) was not this switch.** That arm tree had an unpinned
   `glm_window.cu` without the window slice (`Ly.ff`/`Ly.ffd`, A342/A387); with the production file the
   arm answers, and the trunk no longer goes `non-finite` after 2 tokens.
2. **It is deliberately NOT in `start-maya.sh`.** Under today's layer-split start the variable is not
   inert: `head_half_` is on by default there for 3+ parts with a drafter, and this switch decides
   whether the GGUF head half is also copied and linked (`glm_model.cu:3388-3393`), which switches the
   window's pick split on as well — that path has never been measured. Set it with the TP3 start, where
   the helper is the member that idles while the drafter runs.

Raw data: `run/kette/A415/A415/{w1.md, w1/box/}`, box `a415/` (`run.log`, `stats-s0|s1|s2.txt`,
`ledger.jsonl`, `bench_a415.py`, `run_a415.sh`).

## 7. The Q6_K one-column head GEMV (A418, 12 Dec) — the shipped form is the best of six arms; geometry rejected

`output.weight`, 154880 x 4096 Q6_K, 520.40 MB, SYNTH on empty cards (gate `GUELTIG`, 1725 MHz,
6 interleaved rounds x 20 launches, median, spread 0.2-2.5 %), every arm bit-exact on all 154,880 rows.

| Arm | whole head | GB/s | TP3 slice (173.47 MB) | GB/s | Verdict |
|---|---:|---:|---:|---:|---|
| **production (`varc::mv_c14`, LDS activation, 256 Thr)** | **1193.28 us** | **436.1** | **371.65 us** | **467.5** | reference — already the best |
| dito 128 Thr / 64 Thr | 1419.77 / 2220.82 us | 366.5 / 234.3 | 499.01 / 757.09 us | 348.2 / 229.5 | **rejected, +18.98 % / +86.11 %** |
| older form (x direct, 256 Thr) | 1388.51 us | 374.8 | 476.56 us | 364.6 | **rejected, −14.06 % for the shipped form** |
| older form 128 Thr / 64 Thr | 1356.61 / 1387.89 us | 383.6 / 375.0 | 458.49 / 485.30 us | 379.0 / 358.0 | rejected, −2.30 % / −0.04 % = inside the drift |
| only the weight bytes (no activation) | 886.38 us | 587.1 | 273.51 us | 635.3 | diagnostic |
| dot pattern, no arithmetic (S1) | 1260.70 us | 412.8 | 434.59 us | 399.8 | ceiling of the pattern |
| same bytes as `dwordx4` (S2) | 705.24 us | 737.9 | 238.28 us | 729.2 | ceiling of the card (95 % of 775) |

Why nothing is switched: the distance to 775 GB/s is the 210-byte record's load granularity
(1.69x against `dwordx4` on identical bytes), not arithmetic (10.1 % on the pattern ceiling) and not
geometry. Repacking is out by rule; 16-byte loads with a cross-lane exchange were measured slower.
Grid multiples of 60 are not a free parameter — the block count follows from 154880 rows / 8 rows a
block = 19360.

**Marker for this switch:** `MAYA_GLD_MV_LDS_ACT` reaches the engine through the *generated config*
(`start-maya.sh:99,179` -> `run/maya-gen/cfg-generated.json`), not through the environment. Checking
`/proc/<pid>/environ` reports "off" while the log prints `Q6_K one-column on variant C` 1919 times —
the log line is the marker, and with it the bench meets the engine's head window (371.65 us against
346.50-349.10 us, A417) within 6.5-7.3 %.

## 6. TP3 with a drafter: measured, and closed with a bound (11 December, A624/A623)

The question was whether making every known brake disappear *at the same time* would let the DFlash2
drafter pay for itself under tensor parallel. Two answers, both measured:

**Three of the four brakes were already off.** `PROMOTE=0` is the source default under TP
(`glm_fast_path.cu:6897`), `MV_ROWS_FORM=1` and `SPEC=4`/`SPEC_MIN_P=0.5`/`DFLASH_MIN=1` come from
`defaults.env`. The identity arm proves it: default and explicit `PROMOTE=0` count the same RAM fetches
to the decimal (6.74 / 9.21 / 12.03), produce the same three texts and land 0.18 % apart. The counter
control `PROMOTE=8` moves the same measurement by **+13.2 %** - the switch works, it is just already
off. So there was no combination left to try.

**The ceiling is a bound, not a hope.** With the demand fetch removed *entirely* (the best any overlap
can do), the window costs **23.128 ms/token** (SPEC=4) / 23.834 (SPEC=3) - that is **+12.9 % against
TP3 without a drafter (20.835)** and **+20.3 % against the layer split anchor (19.559)**. Even at zero
fetch the window is 2.3 ms slower than the drafter-less TP3 path: the drafter saves too little (1.2-2.1
accepted drafts per round) to pay the row price (19.38 ms per row) plus two collectives per layer.

**What does win inside TP3: `SPEC=3`.** 32.942 → **29.784 ms/token (−9.59 %)**, bit-identical in both
rounds. It is the best TP3-with-drafter arm and it still loses to the layer split by 44 %. Keep it as
the TP3 optimum in the settings, not as a production default.

---

## 8. Source-level default: the INT8 latent store's amax (A646, 12 Dec)
 — the INT8 latent store's amax: five exchanges through the VALU instead of fifteen through LDS

`lat8_store_warp` (`src/kernels/cuda/glm_fast.cu`) took the warp's `amax` with five
`__shfl_xor_sync` steps — and `dsa_prep_kernel` called it **three times per value** (the latent cache,
the host copy, the resident slot), so the kernel issued **15** `ds_bpermute` per value group. On gfx906
`__shfl_xor_sync` is a `ds_bpermute` plus an `s_waitcnt lgkmcnt`; the partner lane `^16/8/4` is readable
with `ds_swizzle` BitMode and `^2/^1` with DPP `quad_perm`, across the VALU — the butterfly
`warp_sum`/`warp_max` in the same file already use (A167, A233).

The change is two lines of mechanism: `amax = warp_max(fabsf(y))`, and the amax is hoisted out of the
three destinations (the same 32 values, so the same maximum). Same operations, same values, same order —
IEEE `fmax` is commutative — so the bits do not move.

| | before | after |
|---|---|---|
| `glmf::dsa_prep_kernel` `ds_bpermute` | 15 | **0** |
| instructions / `s_waitcnt` | 1309 / 68 | **1202 / 56** |
| VGPR (spill) | 28 (0) | 28 (0) |
| SYNTH, one warp max over 32 lanes (1920 warps, 5 rounds) | 0.61 ns per exchange set | **0.29 ns** (2.10x) |
| SYNTH bit gate | — | 1920 / 1920 warp sums identical |
| AR anchor, 6 interleaved rounds, 200 tokens, T=0 | 29.593 ms/token (median) | **29.554 ms/token** — -0.084 %, 4/6 pairs negative |
| answer text | — | one SHA in 13/13 runs (both arms) |

Honest reading: the E2E effect is **below the resolution** of the arm (session spread 0.30-0.66 %), so
this is booked as an isolated micro-gain that is now the default — not as an end-to-end win. It is
cheaper by construction (15 → 5 exchange sets, -107 instructions) and no other arm gets slower.

**Two negative results from the same item, and they are the useful part.**

* The obvious place, `glmd_fast.cu` (`glm_dsa_fast` = the module A423 found live for the DFlash window
  arm), was patched, built and measured first: **its entry marker never fired** in the AR arm
  (`[[A646] glmd dsa_prep fired]` absent, 200 tokens). Markers in `glmf` and `glmb` did fire. The AR
  decode runs `glmf` + `glmb`; A423's liveness finding does not transfer to the AR arm.
* The `hc_ffn` candidate of A152 (`b != 0` reduces 5 rows instead of 25) is **void, not marginal**:
  block 0 keeps all 26 rows, and a second `grid_barrier` after the loop makes the other 31 blocks wait
  for block 0, so the kernel's maximum over blocks does not change. A170 measured -0.036 % (4/6,
  overlapping ranges) — consistent with zero.

Open: `glm_batch.cu` (`glmb`, live) has 38 `__shfl` sites and no DPP helper; the 2-3 step exchanges at
`:320`, `:1144`, `:1381`, `:1483` are not measured yet.

Raw data: `run/kette/A646/A646/w1.md` (report) plus the drivers in `run/kette/A646/A646/w1/`.
