# gfx906 roadmap: 11.27 → 50.7 tokens/s on three MI50s

This fork runs GLM-5.3-Flash (Maya-M, IQ2_S) on AMD Instinct MI50 (`gfx906`, wave64). This is the
engineering trail: the start, every decode anchor, which kernel in which file carries each gain, where
TP3 is stuck, what more VRAM would buy, and what did not work. Every number carries its post ID
(`d…` = day epoch, `A…` = work item); anything not in the archive is marked `not measured`.

Until 5 December the numbers are **two-card** numbers; from A267 they are **three-card** numbers, so the
timeline is a sequence of anchors, not a curve. The AR pillar — no drafter, one process per arm, 200
tokens at `temperature=0`, first request discarded — reproduces to **0.08 %**; the production path with
the DFlash2 drafter does not (last section).

## Where this started

**88.76 ms/token = 11.27 tokens/s** (16 Nov 2026, 20:53): 2× MI50, 48 GB RAM (6× 8 GB @ 2133, 33.65 GiB
pinned), model over NVMe, context 4096, `MAYA_GLM_NO_MTP=1`, 20 CPU-lane threads, VRAM hit 81.31 %,
6.12 disk reads/token, CPU lane 45.19 experts/token in 33.09 ms.

Ten days later the same box measured **51.1 ms/token = 19.6 t/s** (d173). That is +73 %, but it is **not**
an engine gain: context 32768, MTP on (77–82 % acceptance), 48.21 GiB pinned. A142: an old comparison
without its configuration line is a configuration delta, not an engine delta.

Between the two ends: 2 → 3 cards, 48 → 256 GB RDIMM, NVMe → RAM disk, ctx 4096 → 32768, no drafting →
DFlash2, VRAM hit 81.31 → 97.5/98.1 % (A387), disk reads 6.12 → 0.10/token, CPU lane 45.19 → 21.95
experts/token in 14.70 ms (d173).

## The timeline

`Delta` is against the line above **unless** the source names another reference.

| Date | ms/token | t/s | Delta | Lever | Bit / KL | Source |
|---|---:|---:|---:|---|---|---|
| 16 Nov | 88.76 | 11.27 | — | start: 2 cards, 48 GB, NVMe, ctx 4096, no MTP | not measured | FINDINGS-d173 §5, A142 |
| 27 Nov | 51.1 | 19.6 | +73 % vs start = configuration delta | Maya 1.1.83 gfx906, ctx 32768, MTP on, DPM high | not measured | d173 |
| 27 Nov | 36.57 | 27.4 | −25.5 % vs 49.06 ref | CPU lane as **one** pool, 16 threads; 0.511 → 0.287 ms/expert | not measured | d177 |
| 28 Nov | 33.54 | 29.8 | −4.7 % vs 35.21/34.89; −8.3 % vs d177 | `MAYA_GLM_DEFER_CPU=2` | KL 0.000299 (lossy, floor 0.000205) | d183 |
| 28 Nov | 33.30 | 30.0 | reproduces d183 to 0.7 % | lane 16 confirmed (14: +30.0 %, 18: +1.7 %, 20: +3.3 %) | not measured | d187 |
| 7 Dec | 31.779 LS AR / 27.474 TP3 AR | 31.5 / 36.4 | TP3 −13.5 % vs layer split | three-way tensor parallel, 6 starts/arm | bit-exact, 30/30 | A267 |
| 9 Dec | 27.876 → 27.050 | not stated | −3.10 % | `moe_gate_up` SPLIT (see below) | bit-exact, 10/10 | A322 |
| 9 Dec | 26.505 vs 27.840 | — | −4.79 % | T=4 fixed window at the 15,914-token prompt (T3 27.069, T5 27.358, T6 27.799); at 84 tokens 22.087 vs 23.448, at 4,784 tokens 26.279 vs 26.398 — layer split, control = the 0.75 cut, interleaved in one process | text not identical across requests (2–4 shas per block), 200 predicted tokens fixed | A419 |
| 10 Dec | 26.873 → 21.667 (clean anchor 20.86) | 47.9 at 20.86 | −5.21 ms, −19.4 % | `PROMOTE=0` under TP3 (refill off) | bit-exact logits | A369, A388 |
| 10 Dec | 19.72 | 50.7 | — | production layer split + DFlash2 | not applicable (serve path) | A387/A386 |
| 10 Dec | draft 7.317 → 6.443 | — | −11.9 % draft; round −1.13 ms (−1.5 %) | two rows per warp in 4-column draft GEMVs | text 18/18 byte-identical | A565 |

The step change that week is hardware: A200, "two layer stations instead of three: +30.4 %, the third
card stays". d216 (29 Nov) changed nothing: KL 0.000000, md5-identical, lever closed. The read-only posts
in the same window changed no decode number: d184 priced the dense mixer at 33.1 % of a 5,504-token chunk
(16.2 TFLOPS) and d185 put attention at 2.21 s of a 4.9 s budget with no tensor cores on gfx906; d197's
prefetch lost +58.2 % and is in the table below.

## The chain links, before and after

### Before: the 15 decode atoms

rocprof on the production binary, 20 tokens, wall **29.2 ms**, **17,025 dispatches** (d199, quoted
verbatim from `KETTENGLIEDER-MAYA-GLM.md` §14). Sums are over both cards; `% wall` adds to 162 % because
both cards and their overlap are included. Card 1 sets the wall (25.6 ms, 88 % busy), card 2 is at
22.7 ms (77 %).

| # | Atom (kernel) | K1 ms | K2 ms | Sum | % wall | Bound by |
|---|---|---:|---:|---:|---:|---|
| 1 | `mv_kernel_t<14>` (all `*_mv`) | 11.66 | 9.99 | 21.65 | 74 | bandwidth (reads all weights) |
| 2 | `moe_gate_up_kernel<22,16>` | 4.40 | 4.02 | 8.42 | 29 | compute + bytes |
| 3 | `moe_down_kernel<18,4>` | 1.34 | 1.24 | 2.58 | 9 | compute + bytes |
| 4 | `hc3_kernel` | 1.25 | 0.83 | 2.09 | 7 | launch/latency |
| 5 | `headwise_gemv` | 0.84 | 1.01 | 1.85 | 6 | latency |
| 6 | `moe_route` | 0.94 | 0.89 | 1.84 | 6 | latency, barrier behind it |
| 7 | `mla_split` | 0.74 | 0.86 | 1.61 | 6 | latency (split + combine) |
| 8 | `kda_prep` | 0.85 | 0.58 | 1.44 | 5 | latency |
| 9 | `copyBuffer` | 0.65 | 0.25 | 0.90 | 3 | DMA |
| 10 | `moe_down<21,4>` | 0.43 | 0.36 | 0.78 | 3 | compute |
| 11 | `kda_rec` | 0.44 | 0.32 | 0.76 | 3 | latency |
| 12 | `moe_cpu_wait_streams` | 0.34 | 0.20 | 0.55 | 2 | CPU lane |
| 13 | `gate_up<11>` (draft) | — | 0.55 | 0.55 | 2 | compute |
| 14 | `moe_fetch` (PCIe) | 0.40 | 0.12 | 0.52 | 2 | PCIe |
| 15 | Sum of top 15 | | | 47.39 | 162 | — |
| — | kernel-free | 3.6 | 6.5 | — | 12/22 | waiting (the only true idle) |

Atoms 4–11 are 9.5 ms (5.9 ms on K1) and latency-bound: no gain in fewer instructions there, only in
fewer starts and barriers.

### After: what we changed, in chain order

| Chain link | File:line (our kernel) | Our lever | Before → after | Gain | Bit / KL | Source |
|---|---|---|---|---|---|---|
| `mv_kernel_t<14>` | `glm_fast.cu` (d180 names `:6242` for `<8>`) | none adopted here; callers run at util 0.12–0.15 (117–150 GB/s) | — | 0 | not measured | d200 §14b |
| `moe_gate_up` | `glm_fast.cu:5728` | **SPLIT**: drop the dead `ei == k` branch; 128/44/13 → 61/0/0 VGPR/priv/spill, 1 → 2 blocks/CU | 27.920 → 27.056 ms/token | −0.845 ms (−3.10 %) | bit-exact, 10/10 | A322 |
| `moe_gate_up`, literal `MINWAVES=4` | same kernel | 64 VGPR / 336 B spill, 2 blocks/CU | 27.474 → 27.999 ms at TP3 | **+1.78 % (6/6, worse)** — the spill costs more than the second block buys; layer split −1.46 % (4/4) | bit-exact | A257, A267 |
| `moe_down<21>` | `glm_fast.cu` (line not measured) | `NR=2`: 4th wave (77 → 64 VGPR), +33 % instructions/row | 118.94 → 122.30/123.49 µs | −3.2/−3.6 % (worse) | bit-exact | A317 |
| `hc3` (`hc3_block`) | `glm_fast.cu` `hc3_block` (line moves with edits) | load overlap: both grid-strided phase-1 steps issue their reads before either FMA chain, `R_old` read once instead of twice, `norm_w` at kernel entry; 1342 → 1329 instr, VGPR 61 → 60, 0 spill | 14.720 → 14.240 µs/call on an empty card (SYNTH); engine trace is 18.40 µs/call, the engine delta is **not measured** | −0.480 µs (−3.26 %), paired n=2394, 6/6 same sign; 90 calls/token → 0.043 ms/token (calculated) | bit-exact on the card and in the host model (3 shapes) | A434 (A/B), A009 (ISA, patch) — **not in the tree yet, pillar open: A439** |
| `headwise_gemv` | `glm_fast.cu` (line not measured) | K compile-time constant; all row loads before the first reduction | 1.85 ms atom; −41 µs/layer | −0.9…−1.1 ms/token, **calculated only** | not measured | d219 |
| `moe_route` | `glm_fast.cu` (`route<<<1,dim3(32,8)>>>`) | none adopted; a 16 KiB host copy behind `s_cpu != 0` costs 7.4 µs of 40.4 | 40.4 µs/call | 0 | not measured | A175 |
| `copyBuffer` | `glm_fast_path.cu:7623` (`defer_post`) | fold the 32-byte D2D copy into `hc3` | 42.6 copies/token × 3.68 µs = 0.164 ms | −0.157 ms/token, **expected only** | bit-identical timeline model | A173 |
| `kda_rec` / `mla_split` / `kda_prep` | `glm_batch.cu:394` (kda_rec) | none adopted | — | 0 | not measured | d185 |
| `moe_cpu_wait_streams` | `glm_fast.cu:5539` | grid 8×512 / 16×256 | SYNTH −10.6 %, pillar **+0.061 %** | 0 | not measured | A367 |
| draft `gate_up<11>` | `glm_fast.cu:7042-7120` | two rows per warp at four columns (`<T,4,2>`) | 288.18 → 287.44 µs | −0.74 µs (R-independent) | bit-exact, 90/90 | A565 |
| `moe_fetch` | `glm_fast_path.cu:6887` (`bg_n = tp_on() ? 0 : 8`) | `PROMOTE=0` under TP3 | 26.873 → 21.667 ms/token | −5.21 ms (−19.4 %) | bit-exact logits | A369 |

Four changes sit outside the 15 atoms but in the same token path:

| Link | File:line | Lever | Before → after | Gain | Bit / KL | Source |
|---|---|---|---|---|---|---|
| CPU lane | `glm_fast_path.cu:4045-4046` | one shared pool, 16 threads instead of 10 per split part | 0.511 → 0.287 ms/expert; 49.06 → 36.57 ms | −25.5 % | not measured | d177 |
| Deferred CPU expert | `glm_fast_path.cu:7575-7588` (`LOSSY`) | `DEFER_CPU=2` | 35.21/34.89 → 33.54 ms | −4.7 % | KL 0.000299 | d183 |
| Reduction | `native_mmvq.cu`, `wave32_on_64.h` | 5-stage DPP butterfly instead of `__shfl_xor` | 1230.6 → 622.2 ns | −49 % | not measured | A233 |
| Pick list | `glm_fast.cu` (down kernel) | two column groups (`S=2`) | see correction below | k=2 −49 %, k=4 −36 % | bit-identical, 27/27 | A316/A477 |

**Pick-list correction.** The often-quoted "38.98 → 19.74 µs" is the **k=2** arm; **k=4** is
50.47/50.01/49.82 → 32.30/31.82/32.69 µs (A316). The bandwidth "278 → 548 GB/s" we published with it is
**withdrawn (revoked)**: it was wrong, not merely imprecise. The denominator was the 8-expert pool
instead of 2.70 MB, so it was 4.0× too high. Corrected: **67.7 → 136.2 GB/s** (k=4: 167.4, k=8: 170.6)
(A477). k=8 does not fire at all: **0.0 %**, not +0.1 %.

The draft body was December's largest single win. SYNTH per shape (A504): `attn_conv` 38.32 → 19.74 µs,
`o` 79.26 → 46.46, `down Q4_K` 219.50 → 153.66, `fc` 355.56 → 249.24. At the engine the per-shape table
**lost** (+102 µs/round); only the flat R2 form was adopted (`MAYA_GLM_MV_ROWS_FORM=1`): draft
−0.87 ms/round (−11.9 %) under TP3, −1.12 ms (−14.0 %) under the layer split, text 18/18 byte-identical.
The 59 % of the SYNTH gain that never reaches the wall is a named open gap in A565.

## The TP3 construction site

3-way tensor parallel, every card holds all 45 layers (`[0,45)`), 90 collectives per token. Faster than
the layer split on AR, slower with the drafter.

| Measurement | Value | Source |
|---|---|---|
| TP3 AR today | **20.86 ms/token = 47.9 t/s**; 4.49 RAM fetches/token | A388; A354 26.68; A267 27.474 |
| TP3 AR at the 27.474 anchor | 98.11 % VRAM hit, **6.02 fetches/token ≈ 5.2 ms** — *not* the 20.86 arm | A267 |
| TP3 + DFlash2 today | **31.47 (WINR) / 33.95 (WINC) ms/token** | A388 |
| Draft round costs | **+10.6…+13.1 ms/token** | A388 |
| Line price of a verify row | **10.7–12.4 ms** (goal ≤ 14) | A556 |
| Round fit | 21.83 ms fixed + **12.44 ms/row** (A397: 28.43 + 10.68); 2.45–2.74 tokens/round | A556 |
| Collectives | 2.75–3.30 ms of a 74 ms window = 3.8–4.4 % | A556 |

Three brakes, all measured:

1. **The TP3 window does not stagger.** `c(3) = 3.40` rows instead of 1.78; 89.6 % of the round is the
   verify window and 31 % of its work is discarded. A556: the layer-split stagger (`win_pipe`) is not
   transferable — it overlaps the **CPU-lane answer**, which TP3 does not have (`!tp_on()`, `mplan_ptr`).
   Staggering is a second model pass: **+22.95 ms/round (+9.4 ms/token)**; the cheapest form is
   −0.94 ms/token in the best case, a net loss with the production fit.
2. **The 3-rank draft head split costs acceptance.** Round −0.86 ms (−12.1 %), but acceptance
   1.410 → 1.211 tokens/round (−14.1 %) and the token **+4.1 % (50.11 → 52.16 ms)** (A494). The
   bit-exact row-slicing variant cut the head atom 1.670 → 0.855 ms (−49.1 %) and moved the token only
   +0.16/+0.37 ms, inside the single-process spread — also no gain.
3. **The draft phase on idle members is not viable.** Head rows split across two cards: A382 saw the
   draft arithmetic run and the trunk die with `the engine's numbers went non-finite after 2 tokens
   (glm router: layer 3 …)`, 3/3, while production answered normally in the same window. **A415
   showed the death was not the split**: the arm tree carried an unpinned `glm_window.cu` without the
   window slice (`Ly.ff`/`Ly.ffd` instead of the model widths, A342/A387). With that one file taken
   from the production tree, all three arms — split off, helper half loaded but split off, split on —
   answer, and the three request texts are bit-identical (same sha at every position, same 396 rounds,
   1000 drafts, 602 accepted). The split itself is real but small: the draft column 7.215 → 6.671 ms
   per round, the window unchanged at 79.010 / 78.933, so −0.54 ms/round = −0.21…−0.26 ms/token at
   0.396 rounds/token — not the −1.44…−1.67 ms of 08 Dec, because today's unsplit head atom is 1.70 ms
   (not 3.91) after the rows-per-warp change. The token is not resolved by it (33.596 against
   33.593 ms/token, the helper-copy arm 33.860, spread 32.1–38.1).

The gap to AR is not the line price. It sits in the fixed part — 21.8–28.4 ms per window, the weight read
of 45 layers — and in acceptance. A556: no line or window rebuild closes it. The instrument, adopted and
in production, is the `WIN_PROF` epilogue for `window_tp` (`glm_tp.cu:930-942,970,992,1069,1089-1107`,
`glm_window.cu:2037-2077`); +3.5 ms/window, off by default.

**A projection, not a measurement.** With the layer-split window cost (`c(T) = 1.78`) the round would be
37.13 ms → **60.2 t/s on prose, 72.4 t/s on refactor/code** (FENSTER-BUDGET, anchor 20.86 ms, acceptance
0.617/0.845). None of that has been measured.

### What more VRAM headroom buys

Fetches are the price, at 0.80–0.84 ms each inside a process (A389):

| Usable expert pool | VRAM hit | Fetches/token | Cost | Source |
|---|---:|---:|---:|---|
| 96 → 70 GB | 98.07 → 92.3 % | — | **1.98 ms** | A389 |
| 60 GB | not stated | 2.40 | **2.06 ms** | A091 |
| 30 GB | not stated | 11.12 | **10.85 ms** | A389 |
| 28 GB | 8208 slots | 13.77 | **21.72 ms** | A389 |

The curve is linear in fetches, not in bytes. That is why the next step is slot policy, not another card.

## The hardware

| Component | What is in the box |
|---|---|
| Mainboard | ASUS X99-A; 16 + 16 + 8 = **40 lanes**, exactly the CPU's budget |
| CPU | Intel Xeon E5-2673 v4, Broadwell-EP; the archive counts **20 physical cores** (AVX2, no AVX-512) |
| RAM | 256 GB RDIMM DDR4-2400 (2400T; BIOS default 2400). Intermediate state: 128 GB = 4× 32 GB Micron 36ASF4G72PZ-2G3D1 @ 2133, ECC ce/ue = 0 (epoch 16, 25 Nov) |
| GPUs | 3× AMD Instinct MI50 32 GB, `gfx906`, wave64, 60 CUs, 4 MB L2 |
| Split | layer split **15/15/15**; the start line records `SPLIT="15,30"`, A267 records `VRAM 10286 (3 Stages)`, A435 measures 15/15/15 as the best of five placements |
| Power | 150 W board cap per card, DPM `high`; `sclk` 1143–1725 MHz (`POWER.md`: 1143–1606 under the cap) |
| GPU link | **no P2P**: BAR0 16 GiB against 32 GiB VRAM, no Resizable-BAR, `hipDeviceCanAccessPeer` = 0, no KFD P2P; the collective runs over a host DDR4 ring with `SCOPE_SYSTEM` loads/stores |
| PCIe | 12.7 GB/s measured; prefill copy lane 11.8 GB/s (91 % of PCIe 3.0 x16) |
| Storage | one NVMe for the pack; the active pack on a RAM disk. Cache fill 1.9 s vs 18.8–19.6 s, **decode unchanged** (epoch 16) |
| Software | Linux 6.8.0-151-generic, ROCm 7.2.4, AMD Clang; `-DMAYA_ENABLE_CUDA=OFF -DMAYA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx906` |

What the hardware forbids: **wave64 without matrix cores** — Vega 20 has no MFMA, the only useful dot is
`v_dot2_f32_f16`, and there is no FP8/FP4, so a shape that is one MMA elsewhere is a hand-laid lane
pattern here. **775 GB/s, not 1000** — a 512 MiB read measured 753–763 GB/s; gate/up runs at 203 GB/s,
down at 171 GB/s at k=8, 22–45 % of the roof, latency-bound. **No P2P copies** — cross-device traffic
takes the host path: 90 host round-trips per token, 1.318 ms (A333). **150 W** — `sclk` moves between
925 and 1485 MHz with no relation to token time; the clock is a covariate to report, not a gate.

## What did not work

| Idea | Measured effect | Why it failed | Source |
|---|---|---|---|
| `NR=2` rows/block in the down kernel | 118.94 → 122.30/123.49 µs = **−3.2/−3.6 %** | buys a 4th wave (77 → 64 VGPR), pays +33 % instructions/row (342 vs 257) | A317 |
| `NR=4` plus a VGPR cap for a 5th wave | **+104 %** (37.7 → 77.0 µs), +237 % at k=8 | the cap is scratch traffic in a `wait_global` kernel: 64 B spill, 41 fill/spill ops | A318 |
| Width policy per text type (prose spec=2, code spec=4) | prose **+0.74/+1.80 ms, 0/6**; code ±0.00 | the expected −2…−4 ms has the opposite sign; `kWinMax-1 = 3` already binds | A392 |
| 3-rank draft head split | round −0.86 ms (−12.1 %), acceptance **−14.1 %**, token **+4.1 %** | each rank's GEMV rounds differently; the drafts are no longer bit-identical | A494 |
| 2-way draft head split under TP3 | head atom 1.70 → 1.19/1.06 ms per round; draft column 7.215 → 6.671 ms per round (396 rounds, paired), −0.54 ms/round = −0.21…−0.26 ms/token; token 33.596 against 33.593 ms/token (helper-copy arm 33.860), not resolved | A382's death was not the split: its arm tree's `glm_window.cu` lacked the A342/A387 window slice, so the trunk went non-finite after 2 tokens. With the fixed window all three arms live and the texts are bit-identical — but the head is only 1.70 ms today (rows-per-warp change), so the split cannot reach the −1.44…−1.67 of 08 Dec | A382, A415 |
| Staggering the TP3 window | **+22.95 ms/round** (+9.4 ms/token) | no queued row work and no CPU-lane answer under TP3; `stagger_now` hard false (`glm_tp.cu:920`) | A556/A388 |
| fp64 / Neumaier host all-reduce | KL 6.8361e-1 → 6.7988e-1 (−0.55 %) | the summation form is not the TP3 divergence; fp32 stayed | A312 |
| Overlapping the collective | slope **1.00**; +2.485 ms for +27.6 µs/collective | collective time lies 1:1 in the path; the next kernel is the sum's first reader | A390 |
| Drafter under TP3 as it stands | **+8.510 ms/token = +41.4 %**; break-even 3.53 vs 2.50 tokens/round | a verify row costs 19.39 ms against a 20.86 ms AR token; 100 % acceptance still gives 21.56 | A391 |
| Seven ready switches, one A/B | control 22.320 ms, spread 9.99 %; best −3.21 % with signs −,−,+,−; `CPU_CONCURRENT=0` **+1.73 %** | nothing outside the control spread; no default changed | A393 |
| A −20.6 % kernel in the wrong engine | E2E **+0.39/+0.14 %** | `ds4_iq.cu` is not linked into the GLM engine `maya`; live is `glmf::mv_kernel_t` → `row_dot` | A424 |
| The same GEMV as 8 runtime variants in one process, 1/3 width (TP3 shapes) | down **D 22.38 µs** against A 26.97, C 23.62, v4 26.30, v5 26.54, v7 27.19, v6 32.43; gate_up v4 24.83 against 25.43; attn v7 15.90 against 17.40; all 8 arms bit-exact (0/4096, 0/1365, 0/2731) | no arm wins on all three shapes — D wins only the long rows and does not reach the GLM engine (row above). The module arms reproduce across runs (C down 23.62 twice, v0 26.91 → 26.97) while the statically linked arm moved **22.76 → 29.08 µs** with the tree's own `ds4_iq.cu` changing (md5 b4bd6406 → 960780ac): compare arms inside one build, never against a statically linked reference from another day | A408 (run 2) |
| One layer off card 2 (15/15/15 → 15/16/14) | AR **+0.085/+0.413 %**, prefill +0.70/+1.33 % | the wall moved to CUDA1, not CUDA2; every shift away from 15/15/15 is worse | A435 |
| RAM-tier / "disk path off" | 37.10 → 36.79 ms (**0.31 ms, inside the 36.3–39.0 spread**) | bit-identical md5 with ~333 disk reads/card removed. **We cited this as a gain; it is not one** — a citation error, not a lever | A311 |
| The TP3 verify window at **any** width (`spec` 3/4/8/16) | **+43.0 %** first measurement per process (30.798 against 21.539 ms/token, one binary), medians 29.296 / 31.021 / 43.704 / 45.389 against 20.832 | fetches/token rise with the column count (8.3 / 6.1 / 11.4 / 13.2 against 4.5 in the AR path) and the pool (9313–9340 of 9534 slots) does not hold the round's experts; a verify row costs 19.4 ms against a 20.9 ms AR token. **And it cannot be the good window form there:** `pipe = split_next_ != nullptr && dflash_pipelined(...)` (`glm_dflash.cu:1804`) is never true under tensor parallel, so the log says `batched` — the form A136 measured at **+72.0 %** against pipelined | A403, A388, A136 |
| The one-kernel TP collective (`MAYA_GLM_TP_ONEK`) inside the window | not measurable here (the switch does not exist in this tree); at the TP3 AR anchor **−0.0142 / −0.0271 ms/token** | the host round it removes is 99.5 % hidden at the anchor, and the window carries ~38 collectives per token against 90 (90 per round for 2.38 tokens), so its ceiling is ≤0.16 ms/token — computed, not measured | A377, A383, A403 |
| Staging the layer input in LDS in the expert multi-launch (4.6 KB/block) | 292.09 → **302.98 µs/row** (T=1), **+1.8…+3.7 %** over T=1..4 | the copy before the barrier costs more than the 33 re-reads per wave it saves; the multi-launch starts with 0 dynamic smem and the `%%dynamic_smem_size` check is a per-block branch | A410 |
| Forcing occupancy without cutting registers (8 waves/block; `MINWAVES=8`) | 211.4 → **231.3 µs** (+11.5 %) and 211.4 → **1215.2 µs** (+479.6 %) | 127 VGPR at 512 threads = **one block per CU** (16 of 40 waves); the brake is the register set, not the wave count — A322 solved it by reaching 61 VGPR (2 blocks/CU, −3.10 %) | A410, A322 |
| Sign decode via `v_mul_u32_u24` (adopted upstream for IQ2_XS, +4.3 % there) | 292.09 → **292.32 µs/row**, i.e. **0** | halving the quarter-rate multiplies (−56) adds **+89 instructions** overall (the `0x01010101` mask and `(0x80808080−b)^0x80808080`), so the loop gets longer, not shorter | A410 |
| Codebook table in LDS (as a gain against production) | 211.4 → 194.6 µs looked like −7.1 %, but the arm also changed the launch grid (`kk = k+1` → 576 blocks, 64 of them empty, against 512) | **confounded arm**: A265 measures the same table at 0…−2.5 % and A043 at +0.1/+1.4/+1.2 %; the table itself stays (global is +19.2/+41.1 % worse) | A410, A265, A043 |

## The measurement rule that made the small gains visible

On the production path the engine is not deterministic. **80 identical requests** at `temperature=0`
produced **62 different answer texts**. Time follows the text, not the clock: within one text hash
**~1 %** (1.1 %, 0.9 %, 1.2 % on three sequences), across text hashes **17.28 %** (19.12–22.68 ms/token,
bimodal ~19.6 / ~21.9), while the AR pillar sits at **0.08 %**. Excluded: `mclk` constant at 1000 MHz,
`sclk` 925–1485 MHz with no relation to token time, `disk_ms` 0, `cpu_ms` r = −0.12, `ram_fetch`
r = −0.33, VRAM hit 99 %. Nothing logged explains the split except the answer text.

The rule: **an A/B on the production path is valid only when both arms produced the same `text_md5`;
otherwise "not comparable (trajectory)", no number.** The AR pillar may be measured without the gate.
A506 later localised most of the spread to `MAYA_GLM_DEFER_CPU=2`, whose code calls itself `LOSSY`
(`glm_fast_path.cu:7575-7588`).

The second rule is about scale: **a failure in the assembly is not a failure of each component.** A
microbench win is a filter, not a decision. Grouped LDS reads in `moe_gate_up` were −26.77 % in the
microbench (258.47 → 189.28 µs) and **+4.04 %** at the model (37.344 → 38.854 ms/token) at identical hit
rate and acceptance: standalone the kernel has nothing else to do, in the chain it takes overlap away
from its neighbours (A188, d223). The reverse holds too — A565's per-shape table won in SYNTH and lost
+102 µs/round in the engine. Both directions are why every number here carries a post ID and a path:
AR pillar, engine, or SYNTH.

## CPU lane vs PCIe stream per expert: the crossover (A034, 11 Dec)

The CPU lane is chosen by two scalars — an expert costs `0.33` ms on the host and `0.70` ms over PCIe —
and that pair says nothing about **how many rows** an expert has to compute. A034 measured the whole
curve on one real expert (layer 3, IQ2_S gate/up + IQ3_S down, 8,978,432 B) with the engine's own pieces:
`native_gu_rows_split` / `native_down_rows_split` on 16 threads against `moe_experts_multi` (types 22/21)
behind a measured H2D of the blob. µs, median, transfer and merge included:

| M rows | CPU lane | PCIe+GPU, 06:00.0 (12.9 GB/s) | PCIe+GPU, 09:00.0 (6.5 GB/s) | GPU kernels alone |
|---:|---:|---:|---:|---:|
| 1 | 331.8 | 859.8 | 1560.7 | 106.8 |
| 4 | 598.0 | 1051.6 | 1773.2 | 300.9 |
| 8 | 1143.5 | 1312.4 | 2013.7 | 562.0 |
| 16 | 2205.8 | 1845.0 | 2540.9 | 1088.6 |
| 32 | 4498.2 | 2908.5 | 3604.9 | 2093.7 |
| 64 | 8953.7 | 4989.4 | 5759.9 | 4170.1 |
| 128 | 17928.3 | 8982.3 | 9647.6 | 8290.6 |

Two readings, both from the same table:

1. **The GPU kernels alone beat the CPU lane at every M** (106.8 vs 331.8 µs at M=1) and the CPU's whole
   advantage is the transfer it does not pay. Crossover at **M ≈ 10.6** on a 12.9 GB/s card and
   **M ≈ 20.4** on the 6.5 GB/s one; at M=128 the CPU lane costs 2.00× / 1.86×.
2. The per-row slope decides the prefill router, which already uses one: `glm_prefill.cu:3658` prices an
   expert at `2.0*cpu_c_ms + row_ms*rows`. `row_ms` starts at `0.05` ms (`:907`) and the measurement says
   **0.140 ms/row** (16 threads) — at 32 rows/expert the model estimates 2.26 ms where 5.15 ms are real.

The card difference is the rig, not a bug: the chain to `09:00.0` hangs off root port `01.0` at
**8.0 GT/s ×8** while `03:00.0`/`06:00.0` sit behind 16 GT/s ×16 bridges (`lspci -vv`), reproducible over
9…512 MiB pinned and pageable. The engine's own calibration already carries it (`glm-cpu-cal.txt`, layer 3:
0.706 ms vs 1.403 ms). Raw data: the A034 report and its `raw/{cpu16,gpu_fast,gpu_slow,copyrate}.log`. Follow-up filed as A593.

## The crossover as a closed model, and the real routing histogram (A027, 11 Dec)

A034 tabulated the curve; A027 turns it into a two-parameter model and applies it to the routing
the engine actually produces. Calibrated only on the A034 points (no new hardware run):

```
cpu lane    T = max( bytes/27.06 GB/s , 140.04 us/row )                     (P_eff 359.5 GFLOPS)
gpu today   T = bytes/BW_link + launch + 44.8 us + M x 64.42 us/row         (per-token kernel)
gpu batched T = bytes/BW_link + launch + max( bytes/181 GB/s , M x 50.34/P ) (ESTIMATED, P swept)
```
Residuals against all eight measured points: cpu 6.4 %, gpu 1.7 % (12.9 GB/s) and 2.4 % (6.5 GB/s)
for M >= 4; at M = 2 the cpu branch is 28.9 % low (16-thread row split, named, not fitted away).
Crossover solved per shape and per link, in rows per expert:

| expert shape | today 12.9 / 6.5 GB/s | batched (EST) 12.9 / 6.5 |
|---|---:|---:|
| IQ2_S+IQ3_S (the measured one) | 10.56 / 19.83 | 5.73 / 11.05 |
| IQ3_S+IQ3_S, same dims | 14.42 / 27.32 | 6.84 / 13.22 |
| Q4_K_M, same dims | 31.54 / 60.51 | 9.47 / 18.41 |
| IQ2_S, width 1536 | 11.01 / 20.35 | 5.87 / 11.23 |

The batched arm stops moving at ~6 TFLOPS: above that the crossover is transfer-bound (49.6 us
weight read at the measured 181 GB/s plus the H2D), so the estimate is robust in its one free
parameter. Against the real histogram (85 CPU-tier chunk lines from the production logs, means of
1.13…8.04 rows per expert, 2.29 % of routed rows) the engine's own lane counters read 0.953 ms per
expert, today's GPU path 1.131 ms on 12.9 GB/s and 1.832 ms on 6.5 GB/s, the batched estimate
0.805 ms: moving the tier onto today's GPU path would cost 19 % lane time, the batched arm would
save 15.5 %. Caveat: these are lane milliseconds, not wall — the lane runs beside the GPU and the
overlap is not measured. Code, output and the per-atom decomposition: the A027 report.

## One sharded instance vs one instance per card, under agent load (A551, 11 Dec)

The question came from a measurement on two Tesla P40 with llama.cpp and a 35B-A3B Q4_K_M: after 57
configurations the best system throughput was not one model split over both cards (~40.8 tok/s) but
two independent instances, one per card (~74 tok/s combined). Our card is 32 GB and our model is
~110 GB (IQ2_S, 45 layers, 12096 experts), so the same layout can only hold part of the model per
card — this is the measurement of what that costs.

Workload: `tools/agent_bench.py` (the repository's agent-shaped benchmark), one conversation per bench
process, identical requests in every arm (`--seed 7 --clients 1 --checks-per-hour 0`, shared system
prompts of 30k/8k/4k tokens, answers 32-1024 tokens, greedy), 600 s window after 60 s warm-up.
Arm A: one instance on three cards (`--layer-split 15,30`), started with `--parallel n`.
Arm B: three instances, one card each, one serve process each, `--parallel 1`, own drafter.

| Arm | instances | concurrent requests | system tok/s | engine rate (median) | p50 / p95 latency | VRAM per instance |
|---|---|---:|---:|---:|---|---|
| A1 reference | 1 | 1 | 1.37 (412 tok / 300 s) | 33.42 tok/s | 112.1 / 112.1 s | 96 GB (3 cards) |
| A3 | 1 | 3 | **7.32** | 15.35 tok/s | **33.8 / 295.1 s** | 96 GB (3 cards) |
| A6 | 1 | 6 | 1.65 | 0.54 tok/s | 605.4 / 605.7 s | 96 GB (3 cards) |
| B3 | 3 | 3 | 2.03 | 1.88 tok/s | 109.6 / 474.6 s | **31.3 GB** |
| B6 | 3 | 6 | **3.30** | 1.77 tok/s | 106.7 / 556.5 s | 31.3 GB |

- At three concurrent agent requests the sharded instance wins by 3.6x in system throughput and 8.2x
  in the engine's own rate, at 3.2x lower median latency. The instance layout loses because of memory,
  not because of the split: one card holds a 21.19 GB expert pool and a 26-30 GB RAM tier = 6311 of
  12096 experts (52 %), 46.9 GB per instance sit in the disk tier, and the instance reads **103
  experts per token** from it (`vram_hit 0.5825, ram_fetch 46.6, disk 103.1, ms_tok 444.66`) against
  `vram_hit 0.88-0.95, ram_fetch 2.0-3.6, disk 0.0` on the sharded instance.
- Three instances pay 3 x 10.10 GB fixed VRAM (dense 6.86 GB + state/KV + drafter 0.72 GB) = 30.30 GB
  against 10.57 GB in the sharded instance; that is exactly the memory missing from their expert pools.
- The drafter is **not used** as soon as the engine runs more than one conversation
  (`src/program/generate.cpp:2621`: "glm dflash: not used with MAYA_GLM_SEQS=%d"), so the sharded
  instance at 3 streams is an AR-multi measurement (15.35 tok/s) against 33.42 tok/s single-stream.
  The per-card instances keep their drafter (acceptance 211/293 = 72 %) and are still 8x slower.
- At six concurrent requests the order turns (3.30 against 1.65 tok/s) — and the cause is measured:
  six identical 36k prompts arrive at the same moment, none can reuse the prompt cache of the others
  (`reused 0` in all six records), so the sharded instance spends 583 of 600 s reading 6 x 36k tokens,
  while each instance reads two streams on one card. The ranking at six is prefill-bound, not settled.
- Side finding: the sharded instance does not scale with distinct conversations either — 33.42 tok/s
  at one stream against 15.35 tok/s at three (0.46x), with `vram_hit` falling from 0.93 to 0.88-0.90.
  An earlier four-session measurement that showed 1.49x (A125) used four **identical** pillar prompts,
  i.e. shared routes.

## What a smaller VRAM budget costs: the 84 -> 30 GB curve (A555, 11 Dec)

A551 left the question open in numbers: an instance per card holds 21 GB of experts against a 105 GB
model. This measurement walks the other axis — the same sharded instance with one parameter moved, its
VRAM budget — and prices each gigabyte. Parameter: `MAYA_GLM_POOL_GB` per part (the pool cap), path AR
(no drafter, no MTP), layer split 15,30, RAM tier 25 GB fixed, context 262144, KV int8, 84-token prompt,
200 generated tokens, T=0, one discarded warm-up plus three measurements per step, one fresh process per
step, e2e gate valid in 8 of 8 setups. Arm identity: the engine's `expert pool X GB` line and the
`vram_gb`/`vram_slots` figures of `/metrics`.

| pool total | per card | slots | ms/token (median of 3) | VRAM hit | disk reads/tok | promotions/tok | CPU lane ms/tok |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 84.2 (default) | 28.1 | 10406 | **29.59** | 98.1 % | 0.00 | 0.20 | 3.15 |
| 70.0 | 23.3 | 8647 | 30.91 | 96.1 % | 0.58 | 0.81 | 5.13 |
| 60.0 | 20.0 | 7410 | 33.42 | 93.6 % | 1.74 | 2.40 | 8.14 |
| 50.0 | 16.7 | 6174 | 44.91 | 87.6 % | 8.56 | 9.81 | 12.46 |
| 45.0 | 15.0 | 5557 | 52.26 | 83.3 % | 14.64 | 15.60 | 13.79 |
| 40.0 | 13.3 | 4940 | 59.02 | 80.8 % | 19.39 | 19.79 | 16.09 |
| 35.0 | 11.7 | 4325 | 64.61 | 77.5 % | 23.47 | 23.55 | 18.02 |
| 30.0 | 10.0 | 3707 | **76.75** | 71.6 % | 35.06 | 31.82 | 20.46 |

- **The curve is piecewise linear with two knees, and neither should be smoothed away:**
  0.094 ms/GB from 84 to 70 GB, 0.250 from 70 to 60, **1.269 ms/GB from 60 to 35** (five points, worst
  residual 0.85 ms) and **2.43 ms/GB from 35 to 30**. A single straight line through 30-60 GB misses by
  2.97 ms. From 60 to 30 GB the token costs 33.42 -> 76.75 ms (+129 %).
- **The PCIe arm is the linear term.** A promotion copies one expert (8.3 MiB) into a pool slot, after
  which it hits; 0.20 -> 31.82 promotions per token are 2 -> 264 MB/token, and at the measured
  12.7 GB/s that is 0.71 ms/GB of the 1.27. The rest sits in the two other columns the engine reports:
  disk reads 0.84 -> 16.03 ms and the CPU lane 8.14 -> 20.46 ms, the latter at a **constant 0.41 ms per
  expert** across all eight steps. Below 35 GB the promotion rate tips into the disk read rate
  (23.5 -> 35.1 per token) — that is the second knee.
- **Cost per hit point** is 0.90-2.68 ms. The old 51 ms/token instance priced a hit point at 1.54 ms
  (FINDINGS d173); the new instance sits in the same band and simply has more hit points to spend.
- **Within a step the time falls measurement by measurement** (30 GB: 80.29 -> 76.75 -> 70.80 ms,
  promotions 33.6 -> 27.4 per token): a fresh process promotes its working set first. The median is the
  honest figure for an instance that was just started; the last value is the run-in state.
- **An instance per card does not carry, and PCIe is not what kills it.** One card would hold 105 GB of
  experts in a 21.2 GB pool (18 % of the bytes; 52 % of routes by skew, 103 disk reads/token). Three
  such instances move 3 x 103.1 x 8.3 MiB = 2.51 GB per token-triple, i.e. 202 ms at 12.7 GB/s — a
  ceiling of 5.07 token-triples/s even with infinitely fast arithmetic, against the measured 1.88 tok/s
  and the sharded instance's 15.35 tok/s engine rate. Three RAM tiers (79-89 GB pinned) fit in a 251 GB
  host beside the RAM-disk pack; the residency is the brake, not the RAM and not the link. Four 16 GB
  cards (64 GB total) do not change it either — the pack is 105 GB.
- **Context is not layout-free.** The state checkpoint costs 152.7 MB + 7.22 KiB/token (24 checkpoints,
  zero residual): 32k = 395 MB = 31 ms over 12.7 GB/s, 128k = 1.12 GB = 88 ms. `slot_load` refuses a
  checkpoint whose part count or per-part layer range differs (`nh != halves.size()`, `hdr[0] != l0_`,
  `hdr[1] != l1_`, "the slot's layout differs from this model's"), so a conversation cannot move between
  a 3-part instance and a one-card instance without a per-part converter.

Verdict: no switch was adopted — the curve confirms the shared instance as the default (84.2 GB,
29.59 ms, 98.1 % hit) and gives the architecture question its arithmetic. Follow-ups: the same curve
with a 60 GB RAM tier at 40 and 30 GB VRAM (does the disk tier or the residency cost the lower half?),
and the 35 GB knee on a 2.5 GB raster.

## The fixed per-layer post: 316 us was an artefact of two widths (A407, 11 Dec)

A358 defined the row-independent part of a MoE layer as `F = 610.5 - 294.1 = 316.4 us` and derived
`c(6) = 2.89` from it. **Both the value and the premise are wrong.** The 610.5 us is a TP3 layer budget
(every card holds all 45 layers at 1/3 width); the 294.1 us is a microbench of the same expert pair at
**full width on one card**. At 1/3 width a card reads 22.9 MB instead of 68.7 MB per MoE layer and the
experts cost **133.3 us**, not 294.1. Measured from the engine's own phase table (TP3, 1075 tokens,
90 collectives a token, 32.39 ms of stream time per card):

| block, per layer | T=1 (us) | T=4 window (us) | scaling for 4 rows |
|---|---|---|---|
| collectives (2 a layer, incl. wait for the slowest member) | 205.2 | 72.9 | mark cuts differ |
| mixer (34 KDA / 11 DSA-MLA) | 173.2 | 422.0 | 2.44x |
| RAM fetch wait | 89.3 | in routes/mv | - |
| HC (2 residual reads a layer) | 45.5 | 355.1 | **7.81x** |
| routing | 36.5 | 261.6 | **7.17x** |
| router + shared-expert gate/up | 29.1 | - | - |
| dense FFN (3 layers) | 7.7 | 13.1 | - |
| **F (everything but the experts)** | **586.5** | **1250.4** | **2.13x** |
| experts | 133.3 | 336.9 | 2.53x |
| layer | 719.8 | 1587.3 | 2.21x |

- **F is 586.5 us measured, 497.4 us normalised to the 610.5 us anchor** - not 316.4. The four named
  groups (mixer 173.2 + collectives 205.2 + routing 36.5 + launch 27.6) are 442.5 us; the rest is the RAM
  fetch wait 89.3, HC 45.5, router/shared expert 29.1 and dense 7.7 us, none of which the label names.
- **A358's T=3 probe (758.9 + 316.4 = 1075.3 against a measured 1085.1 us) passed by coincidence:** the
  too-small expert term and the missing fetch wait cancel almost exactly. A probe that closes is not a
  proof of the decomposition it probes.
- **F is not row-independent.** Four rows cost 1250.4 us a layer (2.13x), so per row it falls from 586.5
  to 312.6 us - amortised, but nowhere near a quarter. HC (7.81x) and routing (7.17x) are **superlinear**:
  per row they cost 88.8 and 65.4 us against 45.5 and 36.5 at T=1, while mixer (0.61) and the experts
  (0.63) amortise. A row-count model with a constant F is invalid.
- **At T=4 the window's largest block is not the expert kernel.** Mixer 18.99 + HC 15.98 + routing 11.77 ms
  a window are 46.7 ms of the 71.4 ms window (65 %), 21.3 ms/token at 2.19 tokens a window; the experts are
  15.2 ms a window. The whole verify window is 72.4 ms host wall, 37.80 ms/token at 49.0 % draft acceptance.
- **The brief's expected effect is 26x too small.** Halving F at T=4 would be 28.1 ms a window = 12.9 ms a
  token, not 0.5; halving HC alone is 3.65 ms a token.
- **The driver's collective wait is not addable to the wall.** At T=4 it waits 64.66 ms a window for the
  members (median 732.8 us a collective); that is the time the GPUs are computing, not extra time. The
  host sum itself is 1.23 ms a window (13.7 us a collective, A333).

Verdict: no switch adopted - the post is an accounting correction. What changes is the model: F must be
carried as a function of T (586.5 / 1250.4 us a layer at T=1 / T=4), and the T=4 attack surface is HC and
routing, not the collective and not the expert kernel.


## The TP3 + drafter combination, measured with every brake at once (A624, 2026-12-11)

The question was whether the switches that lost **one at a time** win **together**: refill off
(`PROMOTE=0`), two rows per warp at four columns (`MV_ROWS_FORM=1`), the window driven at `SPEC=4`,
no profiling. Six arms, two interleaved rounds, one process per arm, four runs discarded, three
measured, 200 new tokens at `temperature=0`, metric `predicted_ms / predicted_n`, engine gate 11/11
valid.

| Arm | Layout / path | ms/token (mean of both rounds) |
|---|---|---|
| AR | TP3, no drafter | 20.835 (anchor 20.86 reproduces to -0.12 %) |
| A5 | layer split + drafter | **20.680** (anchor 19.559, +5.73 % this session) |
| A4 | TP3 + window, `SPEC=3` | **29.784** |
| A2/A3 | TP3 + window, `SPEC=4`, with `PROMOTE=0` explicit or default | 32.942 |
| A2p8 | A2 with the refill on (`PROMOTE=8`) | 37.278 (+13.25 %) |

- **Three of the four "brakes" were already the default.** `bg_n = tp_on() ? 0 : 8` has been in
  `glm_fast_path.cu:6897` since A369, `MV_ROWS_FORM=1` and `SPEC=4` sit in the settings file. The
  identity arm proves it rather than asserting it: A3 (with `PROMOTE=0` spelled out) counted the
  **same** fetches as A2 to the last digit (6.74 / 9.21 / 12.03), produced the **same** three text
  hashes, and differed by 0.18 %. The counter-control `PROMOTE=8` moved the same arm by **+13.25 %**
  (9.21 -> 12.41 fetches in the same slot of the sequence) with identical texts.
- **The window width is the only lever left, and it is worth 9.6 %.** `SPEC=3` against `SPEC=4`:
  32.942 -> 29.784 ms/token (**-9.59 %**), and both rounds reproduce bit-identically (A2 32.9175 vs
  32.9665, A4 29.774 vs 29.794, same fetch counters, same text hashes). The win is **not** the window
  -- the window falls 62.0-87.9 -> 52.3-58.3 ms a round while tokens a round fall 2.21-3.14 ->
  1.93-2.26 -- it is the fetch counter: 9.21 -> 4.74 fetches a token, and 3.16 ms / 4.47 fetches =
  0.706 ms a fetch, the same slope A272 found over eight measurements (0.798 ms, r = 0.972). Fewer
  drafted rows route fewer experts, so less has to come from RAM.
- **The gap is placement, not arithmetic or staffing.** Under TP3 the drafter costs +9 ms/token
  (20.835 -> 29.784) while in the layer split it gains 0.2 ms (20.835 against 20.680, both measured
  today). The drafter itself is cheap (5.3-5.5 ms a round); what hurts is that T+1 routed rows
  multiply the expert union, and TP3 fetches that union from RAM (4.74-12.03 a token) where the
  layer split holds it in one card's VRAM (0.01-0.19). **The axis is closed**: no switch on this
  axis reaches the 19.559 anchor, and a rebuild would have to keep the window's expert union in VRAM
  (more slots a card, or pinning the window's routes) -- a pool question, not a kernel question.
- **Two measurement facts worth carrying:** the TP3 path reproduces between processes (same fetches,
  same texts), the layer split does not (20.485 -> 21.055 with different texts) -- so the T=0
  non-determinism note applies to the layer split only. And a long-lived TP3 process shows no drift:
  12 requests x 400 tokens in one process, 30.83 -> 30.41 ms/token first to last, 12/12 valid, no
  NaN line (the A406 refutation holds on this binary).
- **Etappe 0, answered at code level:** the acceptance difference between TP3 (54.7 %) and the layer
  split (65.4 %) cannot come from a sharded head. `tp_head_pick` (`glm_tp.cu:64-77`) joins one
  `(index, value bits)` argmax pair per member, "the highest value wins, a tie the lower index" --
  bit-identical to one argmax over the whole row, the same construction SGLang uses
  (`sharded_verify.py:1-12`, int64 keys plus one cross-rank exchange; its accept/selector decisions
  are broadcast from rank 0, `spec_tp_sync.py:26-46`). The difference is the tensor-parallel
  arithmetic itself (KL 5.02e-2 against the layer split, A311/A463), not the selector.

Raw data: `run/kette/A624/{A624/w1.md, A624/w1/{bench_a624.py, window_a624.sh}, atlas/A624-w1.json}`,
local run archive `a624/{ledger-a624.jsonl, raw/, stats-A2.txt, stats-A4.txt}`.

---

## A412 (12 Dec) — the tensor-parallel prompt path is back in the reference tree, and where it stops

The batched prompt over a TP group (`prefill_run_tp`, built in A296, gated open by the partial head tile of
A325, crashed by the member-body lifetime defect fixed in A380) existed only inside worker trees. Every
change to it was lost at the next restore. It now lives in this tree as a two-patch series.

- **Applied:** `0001-a325-partial-head-tile.patch` (`glm_batch.cu`, `glm_batch.hpp`, `glm_prefill_dsa.*`)
  and `0002-a296-tp-prompt-path.patch` (`glm_model.hpp`, `glm_prefill.cu`, `glm_tp.cu`), rebased by hand
  onto today's `glm_tp.cu` (which has grown since: A333's fused round kernel with four flag lines per
  member, A276's `float4` driver sum, A340's head timing). Builds clean (`maya`, all targets).
- **Layer split is untouched, measured:** the reference arm (layer split 15,30, AR, 432-token prompt,
  T=0, 16 tokens) returns the **same text** before and after and moves by -0.12 % prompt time
  (5320.6 ms -> 5314.1 ms, the class is 0.08 %, so: no effect). Under `tp_on()` false the whole path is
  dead code; that is the gate this change had to pass.
- **TP3: the path runs and stops at the router.** With `MAYA_GLM_TP_PROMPT=1` the group loads, the
  collectives are served (no hang, no fault) and the first prompt dies in layer 3:
  `glm router: prompt layer 3 invalid expert ID or non-finite score (0 of 256 routes)` — twice, on two
  binaries. That is the open router defect under tensor parallel (A411), not this port: a missing
  collective would hang in the pull kernel rather than produce a router error.
- **Therefore the path is a switch, default off.** `MAYA_GLM_TP_PROMPT=1` engages it; unset keeps the
  token path that works today (TP3, same prompt: 432 tokens in 11008.7 ms = 25.48 ms/token, 16 tokens
  out). Without the switch TP3 prompt serving would move from "slow but working" to "HTTP 400".
- **A bit gate on activation hashes is still missing:** `MAYA_GLM_DET_TRACE=1` (the `DT pf` hashes) kills
  the engine right after the 32-token warm prompt — same binary, same environment, only that variable
  added. The gate above therefore compares generated tokens, not per-layer hashes. Work item A634.

Raw data: `run/kette/A412/{A412/w1.md, A412/w1/patch/series/, atlas/A412-w1.json}`, box
`a412/` (`answer-*.json`, `log-T1.txt`, `log-T3.txt`, binaries `3315cf50` before and `a07e1c2d` after).

---

## A413 (12 Dec) — rows per block 8 -> 16 in the bf16 tile GEMV: faster than today on every shape, slower than the smaller tile on the small ones, and the reason is the grid

`mvc_kernel_bf16` (the tiled bf16 GEMV behind the draft backbone, `glm_fast.cu:2528`) runs at 82.4 GB/s
on the 4096x4096 shape (the bench's own rate line, A361) against the measured 775 GB/s ceiling — so it
is latency-bound, and the only lever that has ever moved it here is the number of waves a SIMD has in
flight. A361 bought that by halving the LDS tile (`MVC_FTILE` 512 -> 256: 2 -> 4 blocks a CU, control
405.9 us against 311.2 us). This posten buys the same 4 waves/SIMD the other way: **16 rows a block
instead of 8** (512 threads = 8 waves = 2 per SIMD, still 2 blocks a CU because the tile is unchanged).
Per row that halves the x staging and the tile barriers.

Five arms in one binary, interleaved, empty cards, gate `GUELTIG`, 60/100/60 rounds, three runs, same
binary; bit-exact against today's arm on 4/4 shapes over the whole output (float64 reference
9.8e-09 .. 2.3e-08):

| shape | FT512/rows8 (today) | FT256/rows8 (A361) | FT512/rows16 |
|---|---|---|---|
| backbone 4096x4096 | 405.9 / 407.0 / 405.8 us | 311.2 / 316.0 / 313.3 | **300.2 / 307.5 / 303.4** |
| readout 1024x4096 | 150.1 / 150.6 / 150.9 | **104.6 / 104.3 / 104.5** | 114.7 / 114.2 / 114.1 |
| inj_write 4096x512 | 63.5 / 65.1 / 63.5 | **47.4 / 47.5 / 47.5** | 48.2 / 48.3 / 48.2 |
| inj_gates 1024x512 | 29.4 / 29.9 / 29.4 | **23.2 / 23.2 / 23.2** | 24.2 / 24.2 / 24.2 |

- **Against today's arm it wins on all four shapes** (405.9 -> 300.2, 150.1 -> 114.7, 63.5 -> 48.2,
  29.4 -> 24.2 us), and the ISA is unchanged in character: 1059 instructions, 42 VGPR (43 before), 2
  `s_barrier`, no spill.
- **Against the A361 arm it wins only on the backbone** (311.2 -> 300.2 and 316.0 -> 307.5 us) and
  loses on the three small shapes (readout 104.6 -> 114.7 us). The cause is measured, not argued: 16
  rows a block halves the grid (4096 rows -> 256 blocks, 1024 rows -> **64 blocks** against 2 blocks x
  60 CU = 120 resident slots). A fifth arm with 32 rows a block (grid 128 -> 64 blocks at 1024 rows)
  repeats the signature at 120.5 us, and a third arm (small tile *and* 16 rows) falls back to 2 blocks
  a CU because 42 VGPR allow 5 waves a SIMD, not 8 — so the tile and the rows lever are not additive.
- **The task's expectation (-20 us against FT=256) was not reached:** 311.2 -> 300.2 us and 316.0 ->
  307.5 us in the two runs that arm was measured in.


Adoption: **no** as a single constant — it would slow the small bf16 jobs, and there is no pillar
number (this posten was a microbench; the production path is the layer split with IQ2_S and the Q4
drafter, where this kernel only serves the bf16 router jobs). The patch is written and build-verified
against the real tree: `run/kette/A413/A413/w1/a413-patch.py`, five sites, idempotent, and the patched
translation unit compiles with the project's own CMake flags (rc 0, 167 s, `mvc_kernel_bf16` at 42
VGPR, no spill) while source and object file of the tree stay untouched. The adoptable form is a
per-`n_out` dispatch (A635) plus the grid-quantisation fix (A636).

Raw data: `run/kette/A413/{A413/w1.md, A413/w1/{kernel.hip, a413-patch.py, verify_patch.sh,
bench-out-run1-060.txt, bench-out-run2-100.txt, bench-out-run0301.txt, isa.txt}, atlas/A413-w1.json}`.


---

## A414 (12 Dec) — the smaller LDS tile reaches the production tree and changes nothing measurable: the consumer is gone

This is the adoption attempt A361 asked for: apply `MVC_FTILE` 512 -> 256 to the production tree
(reference branch, engine commit `d7b30263`), build it, and measure both paths the task named — the
bf16 drafter arm and the production pillar. The patch is one line, idempotent, and the kernel side
was already proven (A361: -21 .. -31 % at the kernel, bit-exact on 4/4 shapes; A413 in this very
tree: 405.9 -> 311.2 us on the backbone).

**The bf16 drafter arm cannot start in this tree.** `glm_dflash.cu:853` requires the DFlash2 draft
format ("no candidate selector / grouped convolution"), so the DSpine2 bf16 drafter that A361
measured (-10.0 / -10.3 % per draft round, 48.28/48.56 -> 43.47/43.55 ms) is rejected before READY.
A361 ran on the A306 tree; the number is not contradicted, it is simply unreachable here.

Replacements measured in one window, gate `GUELTIG` on every arm, control binary = the binary the
production serve runs (`a07e1c2d`), variant = same tree with the tile halved (`137a9112`):

| path | control | variant | reading |
|---|---|---|---|
| production pillar, layer split 15/30, Q4 drafter, 200 tokens T=0, 6 measurements per arm | 20.902 ms/token | 20.464 ms/token | spread per arm 2-7 %, four different output texts -> **not provable**, not worse |
| prefill 8k tokens, 3 fresh requests per arm, 2 arms interleaved | 27209.8 ms (295.1 tok/s) | 27319.8 ms (293.9 tok/s) | +0.40 %, control against control of the same length differs by 0.85 % -> **inside the drift** |
| prefill 21k tokens, 2 fresh requests per arm | 63639.2 ms (330.5 tok/s) | 63864.2 ms (329.3 tok/s) | +0.35 %, control against control 0.23 % |

**The canary is what makes the null result a finding.** A third build with `MVC_FTILE = 64` — eight
times the tiles and barriers — should break any path on which the kernel is critical. It measures
27066.2 ms at 8k (control 27209.8) and 63365.9 ms at 21k (control 63639.2): **identical**. So the
bf16 tile GEMV is on no live critical path in this tree, and the prefill A/B above had no resolving
power for the kernel at all. That is consistent with what the launcher does: `mvc_kernel_bf16` only
collects jobs with `ncol > 1` and sizes the shared memory as `nc * MVC_FTILE * 4`
(`glm_fast.cu:7092-7123`), so single-token decode (router with `ncol = 1`) never enters it, and the
prefill wall is the copy lane (88-97 % of a stage, A297/A033), not this GEMV.

Adoption: **no**. The kernel gain is real and the one-line change is harmless, but nothing in this
tree consumes it: the tree stays at `MVC_FTILE = 512`, source and binary verified back to the
control state and the production serve restarted. Method note for the chain: run the canary first
(flip the constant eightfold, 4 minutes) — without it, "no effect" cannot be told apart from
"wrong path measured".

Raw data: `run/kette/A414/{A414/w1.md, atlas/A414-w1.json}`, box `a414/` (`build.sh`,
`build64.sh`, `arm.sh`, `pre.sh`, `prod/*`, `pre/*`).

## A418 (12 Dec) — the head GEMV against the 775 GB/s ceiling: the ceiling was the wrong one, and the
## shipped kernel is already the best arm of its family

The question was whether the Q6_K one-column head GEMV (`output.weight`, 154880 x 4096, 520.40 MB) can
be moved from 490-623 GB/s towards the 775 GB/s read ceiling — 152 GB/s, 0.1-0.15 ms/token. A 176 had
left exactly this measurement open (S1 = the ceiling of the *pattern*, S2 = the same bytes as 16-byte
loads). Both are measured now, on empty cards, with the SYNTH gate, bit-exactly, one parameter per arm,
six interleaved rounds x 20 launches at 1725 MHz (median, spread 0.2-2.5 %).

| Arm | whole head (520.40 MB) | GB/s | TP3 slice (173.47 MB) | GB/s |
|---|---:|---:|---:|---:|
| **production form** (`varc::mv_c14`, activation in LDS, 256 Thr) | **1193.28 us** | **436.1** | **371.65 us** | **467.5** |
| dito, 128 Thr | 1419.77 us | 366.5 | 499.01 us | 348.2 |
| dito, 64 Thr | 2220.82 us | 234.3 | 757.09 us | 229.5 |
| older form (x direct from global, 256 Thr) | 1388.51 us | 374.8 | 476.56 us | 364.6 |
| dito, 128 Thr / 64 Thr | 1356.61 / 1387.89 us | 383.6 / 375.0 | 458.49 / 485.30 us | 379.0 / 358.0 |
| only the weight bytes (no activation) | 886.38 us | 587.1 | 273.51 us | 635.3 |
| **S1: the whole dot pattern, no arithmetic** | 1260.70 us | **412.8** | 434.59 us | 399.8 |
| **S2: the same bytes as `dwordx4`** | 705.24 us | **737.9** | 238.28 us | 729.2 |

All variants are bit-identical to the reference on all 154,880 rows (and to a CPU double reference at
4.0e-07). ISA parity: the bench's clone is 30 VGPR / 291 instructions against the production kernel's
30 / 275 (and 25 / 211 against 23 / 205 for the older form) — the clone is the production kernel, not a
look-alike.

Three results:

1. **The 775 GB/s ceiling belongs to `dwordx4`, not to this pattern.** The identical bytes read with
   16-byte loads give 737.9 GB/s (95 % of the rig ceiling); the same bytes in the dot's own load idiom
   — nine 1-4-byte loads per lane per 256-value block — give 412.8 GB/s even with the arithmetic removed
   (S1). The gap is 1.69x and it lives in the load granularity of the 210-byte record, i.e. in the
   format, not in the kernel. Repacking is out by rule, and 16-byte loads with a cross-lane exchange
   were measured slower before.
2. **Geometry is not a lever here, in either family.** 128 threads cost +18.98 % and 64 threads
   +86.11 % in the production form; the older form only gets -2.30 % from 128 threads (inside the
   session drift) and nothing from 64. The CERN/ALICE "small blocks, large grids" observation does not
   transfer to this loop.
3. **The shipped kernel is already the best arm**: variant C's LDS staging is worth -14.06 % (whole
   head) and -22.01 % (TP3 slice) against the x-direct form, which is why it is in `start-maya.sh`
   (`MV_LDS_ACT=1`). Nothing to switch.

Two method notes worth more than the numbers:

* **The arm marker must be the one only that arm owns.** The switch travels in the *generated config*
  (`run/maya-gen/cfg-generated.json`), not in the environment — `start-maya.sh:99,179` writes it into
  the config JSON. An `environ` check therefore says "variant C is off" while the log prints
  `Q6_K one-column on variant C` 1919 times. Comparing the bench against the wrong arm produced a
  phantom 35 % level gap for an hour; with the right arm the bench meets the engine's own head window
  (371.65 us against 346.50-349.10 us, A417) within 6.5-7.3 %.
* **A one-column study does not cover the hot path.** With `SPEC=4` the head runs with 4-5 columns
  through `mvc_kernel_t<14, NC, R>` (`glm_fast.cu:2224`, `:7095-7110`), not through `mv_c14`. The next
  lever at the head is there, not in another arm at `ncol = 1`.

Open: the full-width level does not reproduce (1193.28 us here against the 835.0 us window of A340,
a different epoch/layout) — A638.

Raw data: `run/kette/A418/{A418/w1.md, A418/w1/{bench.hip, bench.out, isa.txt, map.json},
atlas/A418-w1.json}`, box `a418/`.

## A646 — the INT8 latent store's amax: five exchanges through the VALU instead of fifteen through LDS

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

Raw data: `run/kette/A646/{A646/w1.md, A646/w1/{a646-patch-glmf.py, a646_synth.hip, isa646.py,
one-arm646.sh, rounds646.sh}}`, box `a646/`.

## A649 — the draft round decomposed to microseconds: where the 58 ms of a round sit, one draft at a time

The user's question was not a number at the pillar but a cause list: a round of the speculative decode,
every step from the selector to the last verify row in microseconds, summing to 100 %. Answers below are
tensor-parallel (3 members, every member holds all 45 layers), 200 tokens, T=0, one anchor row plus one
draft (`MAYA_GLM_DFLASH_T=2`, every draft verified), medians over 802 rounds in one process.

| step | ms per round | share |
|---|---|---|
| draft: embedding rows + 8-layer backbone (B = 2 rows) | 3.277 | 5.6 % |
| draft: target head, one column (Q8_0 4096x154880, split over the members) | 0.817 | 1.4 % |
| draft: top-k (slice + merge) / walk + copy out / selector gate | 0.197 / 0.036 / 0.015 | 0.4 % |
| **draft total** | **4.401** | **7.5 %** |
| **verify window total** (45 layers, 90 collectives, head + pick) | **53.614** | **91.9 %** |
| commit + inject + emit (host) | 0.137 | 0.2 % |
| **round** | **58.343** | 100 % |

Sum check: `draft + window + rest` equals the round to **0.001 ms** over 802 rounds, and
`round / (1 + accepted)` reproduces the measured pillar to **+0.22 % / -0.06 %** in every one of six
runs (T=2 and T=3 arms). That is the first time a speculative round is closed to 100 % on this card.

Inside the window, per member, summing over all 45 layers (budget = median over windows of the
per-phase sum, closing to 100.0 / 100.1 / 100.2 % of each member's event span):

| phase | member 0 | member 1 | member 2 |
|---|---|---|---|
| MoE routing incl. the RAM-fetch wait | **9.79 ms (20.1 %)** | 6.19 | 6.40 |
| MoE experts (gate/up + down) | 9.72 (19.9 %) | 9.62 | 9.63 |
| KDA projections (6 GEMVs per layer) | 6.10 (12.5 %) | 6.06 | 6.05 |
| MoE router / shared-expert mv | 4.14 (8.5 %) | 4.07 | 4.07 |
| DSA attention | 3.80 (7.8 %) | 3.80 | 3.80 |
| hyper-connections (Sinkhorn, 2x a layer) | 3.38 (6.9 %) | 3.26 | 3.25 |
| second collective of each layer | 1.71 (3.5 %) | **5.67 (11.6 %)** | **5.48 (11.2 %)** |
| first collective of each layer | 1.62 (3.3 %) | 2.28 | 2.13 |
| KDA prep + scan / KDA out mv | 1.62 / 1.99 | 1.61 / 2.08 | 1.62 / 2.07 |
| DSA projections (proj + prep + q) | 2.15 | 2.09 | 2.09 |
| DSA out mv / dense FFN / drafter capture | 1.13 / 0.77 / 0.63 | 1.21 / 0.74 / 0.19 | 1.21 / 0.74 / 0.19 |
| **sum (event span)** | **48.75** | **49.04** | **48.92** |

Reading: the round is balanced in **total** (48.7-49.0 ms per member) but not in **where** the waiting
sits. Member 0 carries 3.5 ms more routing (the RAM fetch lands there) and the other two pay it back in
the second collective of every layer (5.7 against 1.7 ms). Two of the three roles are the same wait.

Four findings that are new and measured:

1. **Under tensor parallel a draft and the verify window do not overlap.** `pipe` is
   `split_next_ != nullptr && ...` (`glm_dflash.cu:1826`), and a tensor-parallel group has no split
   chain, so the round is strictly sequential: 4.40 ms of draft, then 53.6 ms of window. On the layer
   split the same process prints `glm dflash window: pipelined (parts 3, ...)`. The 4.40 ms are therefore
   pure added time (2.56 ms per token), not hidden work.
2. **The draft head reads the vocabulary weights once per column.** One column: 0.817 ms with the split
   (274 GB/s per card, 823 GB/s aggregate — at the measured 775 GB/s ceiling, so nothing is broken
   there). Two columns: **2.389 ms, 2.93x**, i.e. 1.57 ms for the second column although the weights are
   the same bytes. This is the `ncol` mechanism A652 measured in the window's mv dispatcher, at a second
   call site.
3. **"A window with zero drafts" does not exist, and the token path with a resident drafter is not the
   anchor.** `MAYA_GLM_DFLASH_MIN=0` with `--spec-min-p 0.95` keeps no draft at all and still costs
   **27.88 ms/token against 20.83 for the AR arm**: `draft_start` always computes the full width
   (`glm_dflash.cu:1921`), the cut happens in `draft_finish`. 4.40 of those 7.05 ms are the draft
   itself; the rest is drafter features and the token path instead of a window.
4. **A wrong draft costs the whole window.** Rounds with no accepted draft cost 57.50 ms and yield one
   token (57.50 ms/token); rounds with one accepted draft cost 58.55 ms and yield two (29.28). The
   number of drafts verified is not the lever, the acceptance is.

Instrumentation price, measured on the same binary and the same text, per token:
`WIN_PROF` (about 500 event records per window) **+2.16 ms (+6.8 %)**, the JSONL sequence dumps **+0.93
(+2.9 %)**, together **+3.08 (+9.7 %)**. So every phase share above is a share of an instrumented round;
the shares are the finding, the absolute times are not.

Arms (medians of 3 pillar runs each, gate valid): AR 20.83 · no draft kept 27.88 · window T=2 clean
31.74 · T=2 + events 33.90 · T=2 + events + dumps 34.82 · T=3 + all 33.07 ms/token.

Tool, not a lever: an explicit `layer` mark at the start of every layer, a mark of its own after the
**second** collective of each layer (before, it landed in the next layer's gap and could not be separated
from the first), the ordered event series of each member as JSONL, seven events across the draft's own
steps, and one line per round with draft / window / rest. Every block hangs off its own environment
variable; without it the run is bit-identical. Patch and analysis scripts are in the report's directory.

Raw data: `run/kette/A649/{A649/w1.md, atlas/A649-w1.json, A649/w1/{patch_a649.py, fix_a649.py,
fix2_a649.py, arm_a649.sh, bench_a649.py, analyse_a649.py}}`, box `a649/` (803 windows x 3 members).

## The draft head at several columns: not re-read, but four rows a warp (A655, 12 Dec)

The decomposition of the speculative round left one atom marked as broken: the drafter's target head
cost **0.817 ms at one column and 2.389 ms at two** (2.93x), and the reading was "the weights are read
once per column". A trace of the live dispatch says otherwise — the head is **Q6_K 154880 x 4096**
(496 MB), type 14, and it runs **one** kernel that reads the weights once for all columns
(`mvc_kernel_t<T,NC,R>`); what it does not do is keep the row count right: at two columns it still took
**four weight rows a warp** (MVC_R), four row streams of 3360 B each per step.

Two rows a warp, measured on the empty cards with the arithmetic unchanged (0 of 309.760 values
differ from the one-column kernel, per column):

| arm | 154880 x 4096 | GB/s | 12288 x 4096 | 4096 x 4096 |
|---|---:|---:|---:|---:|
| one column, variant C (activation in LDS, shipped) | 1.147 ms | 454 | 0.082 | 0.035 |
| two columns, R=4 (shipped until now) | 2.309 ms | 225 | 0.269 | 0.085 |
| two columns, R=2 | **1.430 ms** | **364** | **0.096** | **0.041** |
| two columns, R=1 | 1.889 ms | 275 | 0.145 | 0.055 |
| two columns as a column loop | 2.781 ms | 187 | 0.219 | 0.066 |

In the engine (3x MI50, tensor parallel, T=3, one binary, the arm chosen by `MAYA_GLM_MV_ROWS_FORM`):
head **2.195 → 1.083 ms**, draft **7.58 → 5.35 ms a round**, pillar **33.852 → 32.608 ms/token**
(−3.68 %, three of three interleaved requests, the same answer text in all three). ISA: 78 VGPR / 725
instructions at R=4 against 62 / 444 at R=2, no spills either way.

The production path drafts three columns (`SPEC=4`) and does not take this branch; there the padded
four-column kernel costs 1.956 ms against 1.741 ms for an exact three-column kernel — the AMD build
compiles the exact three-column kernel but the live launcher never selects it (A658).

## The draft head at seven columns: measured, and the axis is closed at the consumer (A457, 12 Dec)

The head was said to scale with the columns (3.91 ms at seven columns, A382) and a three-way split was
supposed to give back 1.9 ms a round there (A416 measured minus one half at three columns). Both halves
of that are now measured, on the empty cards, against the one-column kernel per column as the reference:
**0 of 1.084.160 values differ** at seven columns (0 of 464.640 at three). Q6_K 154880 x 4096, 496 MB,
median of three interleaved rounds, two independent runs (they reproduce to 0.2 %):

| arm at ncol = 7 | ms | GB/s |
|---|---:|---:|
| one column, variant C (shipped) | 1.148 | 453 |
| seven columns, production form (NC rounded up to 8, four rows a warp) | 4.391 | 119 |
| seven columns, two rows a warp (NC=7) | **3.637** | **143** |
| seven columns, four rows a warp (NC=7) | 4.010 | 130 |
| seven columns as a column loop (the form before A655) | 9.740 | 53 |

Marginal cost of one more column at two rows a warp: **0.41-0.43 ms**, flat from one to seven. So the
columns are **issue slots**, not bytes: the weight stream is read once either way, and seven columns run
the same 496 MB at 143 GB/s that one column runs at 453 GB/s. A382's 3.91 ms at 133 GB/s is reproduced
(within 2.4 %) and was already the bundled kernel, not a column loop — which is why "the head re-reads
the weights per column" was the wrong reading (A655, A457).

The cheap form is worth **4.391 -> 3.637 ms** (bit-exact), and it is not built, because a seven-column
window does not exist on this box by measurement: T=4 under tensor parallel is 35.29 ms against 20.71 ms
for the undrafted path (+70.4 %, A647), `spec` 5/6/7 cost +1.89/+5.97/+7.24 % on the layer-split path
(A405), the break-even acceptance per draft position is 0.589 against 0.313 measured (A420), and the
draft ladder itself is a ceiling curve whose fourth row is dead (A421). What carries a window is the
**row price** of 12.1-19.4 ms, not the head.

Code finding for A658: `mvc_exact_cols()` (`glm_fast.cu:2328`) is only consulted in `mvc_launch`
(`:2357`), but the live path calls `mvc_launch_r<14>(b, acc, nc, rr, s)` (`:7159`) and that function
(`:2377`) rounds `nc` itself, with no exact branch — `MAYA_GLM_MV_EXACT_COLS=1` therefore cannot switch
anything on today. Measured on the same bench, three columns: padded 2.155 ms against exact 1.777 ms
(0 of 464.640 values differ).

## The logit-dump KL gate: what it measures, and what it does not (A459)

The teacher-forced logit dump (`MAYA_GLM_KL_DUMP=<file>,<n>` on the CLI with `--tokens-file`) feeds the
token file's token at every row — it never feeds back its own argmax. Proof at the artefact: two token
files that differ **only in the last fed token** produce rows 0..6 bit-identical and only row 7
different. A "free-running greedy dump" does not exist on this path, so a KL computed from two dumps is
arithmetic, not text distance.

The dump now writes its own input stream (`<file>.tok`, n x int32, and `<file>.hdr` with rows, vocab,
tp, head_split read from the model), so "both arms saw the same inputs" is an md5 check and not a
claim. Measured, 900 positions, one fixed 3160-token stream, one process per arm, gates: the
layer-split dump reproduces the historical anchor `0b4dfe4e…`, the TP3 dump reproduces `9809bf89…`
bit-exactly, and two independently built binaries produce bit-identical dumps.

| pairing (what differs) | mean KL (nats/pos) |
|---|---|
| layer split against TP3 fp32, as shipped (a head feed path differs too) | 5.0237e-02 |
| the same, with both heads on the token path (placement only) | 5.3291e-02 |
| head feed path alone (batched prefill against token path, one layout, one binary) | 4.9818e-02 |
| `TP_HEAD=1` against `TP_HEAD=0` (split head) | 0 — bit-identical, 900/900 |
| host all-reduce fp32 against double | 4.6135e-02 |
| TP3 with the double sum against the layer split | 4.7949e-02 (−4.55 %) |

Four consequences:

1. **The 2e-2 KL gate is unreachable for any pairing that changes part of the arithmetic** — every
   "correct" variant lands in 4.6-5.3e-02, at 87-90 % top-1 agreement. Inside one layout, with the same
   head feed path, it stays sharp (3.37e-03 for a chunk change).
2. **The head split is numerically exact.** `TP_HEAD=1` and `TP_HEAD=0` give the same logits bit for
   bit; the "+0.63 nats" once attributed to the split came from a dump that read 66.78 % of the
   vocabulary from foreign memory.
3. **The largest single term is the head's feed path** (4.9818e-02 alone). A KL comparison that does
   not pin it compares two different head kernels.
4. **The number is not a rounding artefact**: correcting the host all-reduce to double moves the
   layer-split-against-TP3 KL by 4.55 %, not to zero.

### Who reads the split head's row — and why sampling survives it (A463)

A split head hands each member a block of the vocabulary rows (rank 0 `[0,51456)`, rank 1
`[51456,103168)`, rank 2 `[103168,154880)`), and a member writes only its own block into its
`sc_logits`. Three readers exist:

| reader | what it reads | status |
|---|---|---|
| the argmax join (`tp_head_pick`) | each member's own block + its pair | exact: 0 of 105,501 host-model cases differ; the head range 46,310,400 of 46,310,400 values bit-identical (A340) |
| the host logits (`forward_fast`, KL dump / SCORE / LOGP) | the row assembled from **all** members' blocks, a gap is a hard error | fixed in A373, in the production binary |
| the device sampler (`fast_sample` -> `pick_tokens`) | `n_vocab` floats from **one** member | distribution-identical, measured below |

The sampler is the only reader that asks a single member for the whole row, and `[nv, n_vocab)` of that
member's buffer is never written. It does not matter, because the sampler kernel truncates to at most
64 candidates before `top_p` / `min_p` / temperature (`sampler.cu:224-225`: `top_k` 0 or >= 64 both mean
64). Measured on the 900 real reference rows of A311 (`klc-A0.bin`, layer split, whole head on member 0):
at least **5,182** real logits are positive in member 0's block (median 16,625.5), its 64th-largest is at
least **3.21**, and the never-written tail is exactly 0.0 (measured in A340). So the top-64 set, its
values, the truncation chain and the draw are unchanged — **the sampled token is the same**. Had the
kernel not truncated, the zero tail would carry up to **10.7 %** of the mass (median 6.0e-4), which is
the number for a full-vocabulary softmax that this path never computes.

The remaining assumption is written down rather than hidden: the safety rests on the unwritten tail
being `<= 0`. That is measured (0.0, fresh arena memory), not enforced by CUDA. A one-line guard
(a one-time `-inf` into `[nv, n_vocab)` at start, or the token path taking the window path's
`!sampled` fallback, `glm_tp.cu:1118`) would remove the assumption; it buys no time and is not built.

Rejected levers, with their numbers: the host sum-form switch (`MAYA_GLM_TP_SUM`) does not exist in
this tree; it was rebuilt on the current anchor for this measurement and rejected again — it buys
−4.55 % of a 5e-2 KL and still misses the gate. `TP_HEAD=0` has no numerical justification left: it
would give back 835.0 − 353.9 µs per token for a KL of 0. Collision grouping across the rows of a
verify window is rejected on its distribution: 22.45 % of the expert reads are shareable at T=3
(measured below), against a bar of 35 %.

### Do the rows of a verify window share experts? (A669, measured without a GPU)

The question decides whether grouping the routed experts of a window's rows is worth a kernel at all.
Measured on the engine's own routing dumps — `glmfast::route_dump` (`src/core/glm_fast_path.cu:4805`,
token path `:5845`, prefill `glm_prefill.cu:3467`); the window path itself dumps nothing
(`glm_window.cu:782`), so the rows come from **consecutive positions of one continuation**, which is
exactly what three chained drafts are. Corpus: TP3 AR, 08.12., 1083 positions x 42 MoE layers, 15,162
non-overlapping windows of 3. The routing is bit-identical across the three TP members (45,486 of
45,486 rows), so this is not a per-card question.

| T (rows in the window) | union of T x 8 (of 24 / 32) | shareable reads | share of the union with count >= 2 | union under a shuffle of the same rows |
|---|---|---|---|---|
| 2 | 13.66 of 16 | **14.62 %** | 19.35 % | 15.04 |
| 3 | 18.61 of 24 | **22.45 %** | 24.98 % | 21.45 |
| 4 | 23.19 of 32 | **27.54 %** | 27.95 % | 27.36 |
| 6 | 31.50 of 48 | 34.38 % | 32.01 % | — |
| 8 | 38.79 of 64 | 39.38 % | 34.91 % | — |

Two things follow. First, the rows of one continuation **are** more alike than chance: a shuffle of the
same rows raises the union from 18.61 to 21.45 (+11.8 pp of shareable reads), and uniform routing over
288 experts would give 23.34. Second, it is not enough: 22.45 % of the reads at T=3 sits below the 35 %
bar, which is only crossed near T=6-7 — and a window wider than 4 already costs 5.4 ms per round
(T=4 35.29 against T=3 29.91 ms). A second corpus (layer split, 9 tasks, 3170 positions) gives 27.82 %
at T=3, but its dump carries 176-891 repeated consecutive rows per member and windows whose union is
literally 8, so it stands as an upper bound, not as a second measurement.

The byte axis is not the wall either: the expert kernels run at 233-278 GB/s = 30-36 % of the 775 GB/s
ceiling, a grouping kernel measured 34-71 GB/s instead (1.37-2.03x slower, 987.2 -> 2001.9 µs per layer
at T=4), and the same mechanism at a 75 % byte saving still cost +22.1 ms per round (+28.8 %) at the
pillar. Against a 22.45 % saving that cannot win, so no kernel is built: the lever is rejected, and
the standing prerequisite for any byte-saving idea on this path stays the rate of the expert kernel.


## A464 — the row chain (A318) on the down types the pack actually stores: −1.85 % at the AR pillar

A318 measured a spill-free rewrite of the expert-down inner loop — `rows_dot` as a **row chain**
(`#pragma unroll 1`, one weight block's fields live at a time) plus `__launch_bounds__(256, MINB)` as the
VGPR budget — at **94.0 → 89.0 µs** on the production shape. It was never adopted, because it was built on
`moe_down_kernel<22>`, and a trace says type 22 is not what the engine asks for.

**The call count first, from the trace** (rocprofv3, AR arm, layer split 15/30, 3 windows × 200 tokens):

| | calls per token | median per call | VGPR | down type |
|---|---|---|---|---|
| `moe_down_kernel<18>` (IQ3_XXS) | **34** | 73.6–74.7 µs | 60 | 34 layers |
| `moe_down_kernel<21>` (IQ3_S) | **8** | 92.3–96.2 µs | 80 | 8 layers |
| total | 42 | — | — | 3.21 ms/token (A173: 3.269) |

The 34/8 split is the pack's own table (34 layers `gu=22 down=18`, 8 layers `gu=22 down=21`). **Type 22 is
dispatched zero times** — so the arm was rebuilt for 18 and 21, which is what this item measures.

| | before | after | |
|---|---|---|---|
| SYNTH `down<18>`, k=8, two rounds | 94.88 / 96.30 µs | **83.45 / 86.53 µs** | −8.8 / −12.1 % (SER + 51-VGPR budget) |
| SYNTH `down<21>`, k=8, two rounds | 119.21 / 120.16 µs | **87.78 / 88.37 µs** | −26.4 / −26.5 % |
| ISA `down<18>` (production → SER+MINB5) | 57 VGPR, 859 instr | **43 VGPR, 433 instr, 0 B scratch** | waves/SIMD 4 → 5 |
| ISA `down<21>` | 78 VGPR, 948 instr | **47 VGPR, 443 instr, 0 B scratch** | waves/SIMD 3 → 5 |
| bit gate (`--parity-only --sweep`, 6 cases × 2 types × 2 arms) | — | **24/24 identical, max_abs 0.000e+00** | arithmetic and row order untouched |
| AR pillar, layer split 15/30, no drafter, one process per arm | 29.2465 / 29.3920 ms/token | **28.7395 / 28.8170 ms/token** | **−0.541 ms = −1.845 %**, ranges disjoint, text SHA `73d149ab` in 4/4 |
| with the rebuilt production binary, default on, no env | — | **28.6585 ms/token**, same SHA | over 5 SER runs: 29.3193 → 28.7395 = **−1.98 %** |

The gain is larger than the 5 % the arm was priced at in A318, and it is type dependent: IQ3_S loses a
quarter of its call time, IQ3_XXS about a tenth. The mechanism is the same one A318 found — a calmer
instruction body (859 → 431 and 948 → 441) at identical bytes, not occupancy (the 5th wave is a
side effect, and MINB alone without SER costs 64 B of scratch and 167–237 %, A318).

**Where it does not reach, said plainly:** the switch sits in `moe_down()`, the single-token dispatch. The
production (drafter) path runs `moe_experts_multi` → `moe_down_multi_launch`, which still carries the old
body, so the Prod pillar gain today is ≈ 0 and is not claimed. `MAYA_GLM_DOWN_SER=0` is the A/B arm;
`=1` (row chain without the VGPR budget) is measurably slower than the default `=5` in every round.

Open: the window/MULTI path (A676), the TP3-AR arm at the pillar (A677 — the kernel shape at k=8 is the
same, so the effect should carry over), and one unexplained 3.2 % gap between the paired control and the
`production` line inside the SYNTH pair for `down<21>` (both rounds, same instantiation).

Raw data: `run/kette/A464/{A464/w1.md, A464/w1/{map.json, patch_a464*.py, isa_a464.py, bench_a464.py,
e2e_wait.sh, adopt_verify.sh}, atlas/A464-w1.json}`, local run archive `a464/`.

## A687 — the A464 patch was never in the repo; it is now, and it pays on today's HEAD (−0.77 % AR)

A471 found the process defect behind the A464 chapter above: `git log --all -S MAYA_GLM_DOWN_SER` returned
zero hits. A464's flag and `__launch_bounds__(256, MINB)` were an uncommitted working-tree change and were
dropped by the next rebuild, so the running binary carried only A675's `#pragma unroll 1` for `T == 18` and
type 21 was untouched. A687 re-applied the mechanism on the HEAD of the day (`a9dcc3da`, four kernel commits
past the `281bf040` the order named) and **committed it** (`cbcb1c59`, binary `1b156729`).

What was left to win: type 18 was already a row chain twice over — A675's `unroll 1` in `rows_dot` and A692's
`base + r*drb` (35 VGPR) — so the live delta is **type 21 plus the MINB=5 budget on both**. The switch is
`MAYA_GLM_DOWN_SER` (default 5 = row chain + `__launch_bounds__(256,5)`; 0 = A/B arm; 1 = row chain alone).

| | before | after | |
|---|---|---|---|
| LS-AR (split 15,30, no drafter), 1 process per arm, paired | 26.9165 / 26.9535 ms/token | **26.6710 / 26.7850** | **−0.2077 ms = −0.77 %**, ranges disjoint, text SHA `73d149ab` 6/6 |
| LS-Prod (`SPEC=4`, DFlash2, `SPEC_FOLLOW`) | 21.5005 / 21.5395 | **21.3705 / 21.1875** | −0.2410 ms = −1.11 %, 2/2, SHA `3b93f748` 8/8 — direction only, the arms ran at different sclk |
| base build from HEAD | — | md5 `a363328b` | identical to the then-running production binary → the build is deterministic |

One measurement was discarded rather than argued away: a base run read 32.388 ms with card 2 at 1485 MHz
instead of 1606 MHz (+21 % at an identical text SHA); it was repeated as B3. ISA was not re-dumped (the cmake
build runs without `--save-temps`); the A464 table stands for the instantiation — `down<21>` at 47 VGPR,
948 → 441 instructions, 0 B scratch.

Raw data: `run/kette/A687/{A687/w1.md, A687/w1/{patch_a687.py, a687-glm_fast.patch, bench_a687.py, data/, log/},
atlas/A687-w1.json}`, local run archive `a687/`.


## The per-kernel budget, and what a share is worth (A671, 12 Dec)

Every item below was priced from one `rocprofv3` trace of the undrafted layer-split pillar instead of
from a guess about which opcode is "hot": the pair `mla_split` 1.42 ms (4.7 %), `moe_down_kernel<18,4>`
2.49 ms (8.2 %), `moe_route` 1.49 ms (4.9 %), `hc3` 1.49 ms (4.9 %), `moe_gate_up<22,16>` 4.96 ms
(16.3 %), `moe_down<21,4>` 0.77 ms (2.5 %), `rdna_shared_down` 0.85 ms (2.8 %), `varc::mv_c14`
4.97 ms — and the total gap between the sum of the kernels and the token was 1.49 ms, i.e. the
engine is no longer paying for anything in the host. That trace is why the December work went into
individual atoms and why a kernel that gains 60 % on its own bench is expected to move the token by
0.05-0.8 ms and nothing more.

## A675 and A692 — the down projection's row chain (12-13 Dec)

`moe_down_kernel<18,4>` (IQ3_XXS, 34 calls/token) was the second-largest expert atom. Two changes,
both in the kernel's row loop, both bit-exact:

- **A675 (12 Dec)**: `#pragma unroll 1` on `rows_dot` for `T == 18` — 44 VGPR instead of 121, so the
  block fits twice per CU. **29.343 → 29.034 ms/token, −0.309 ms (−1.05 %), 6/6 pairs negative.**
- **A692 (13 Dec)**: `int4`-vectorised `load_xv` plus `base + r*drb` addressing instead of the
  `rows[4]` pointer array — 35 VGPR, −8.01 % on the kernel at 19.3 MB and −6.31 % at 9.6 MB.
  At the token: **−0.0935 ms on the undrafted pillar (−0.33 %), 5/6 pairs**, and −0.0511 ms
  (−0.22 %, 3/4) with the drafter. The written gate ("≥ 0.05 ms and 3/3 negative") was formally
  missed at 2/3 in the mandatory block because the first process of the window was cold and also
  the fastest of all twelve arms; the extended block gives 5/6. Adopted under the standing rule
  (no adoption threshold, median outside the 0.08 % pillar spread, same sign in both rounds,
  bit-exact 150/150).

## A688 — the shared expert's gate/up at two rows per warp (12 Dec)

`mv_shexp_mix` (shared expert gate/up plus router) with `VarD_Nb16`: two rows per warp and no entry
barrier, `nb == 16` with `#pragma unroll 4`. SYNTH −12.4 %, at the production pillar **−0.493 ms per
token (−2.11 %), bit-exact, adopted** (commit `c5457ed5`). It matters here because it is the same
principle the Q6_K dense GEMV has carried since A418 — one weight row per lane group is one wave of
work too few on gfx906 — applied to the one kernel that had escaped it.

## A693 — the split MLA kernel, and the three attempts before it (13 Dec)

Entry: `techniques/attention-kernels/mla-selected-latent-split-vectorized-staging.md` in the
library. In one line: staging the selected latents as 8-element vectors into LDS, scoring them
without per-cell masks, reading PV through `ds_read_b128`, unrolling PV by four and skipping
out-of-range lanes took the kernel **−57.9 to −60.1 %** on four shapes with **0 of 4,802,816** values
differing, the pillar **28.4447 → 27.6472 ms/token (−2.80 %, 6/6 pairs)** and production
**23.1337 → 22.3874 ms (−3.23 %, 4/4)**, draft acceptance unchanged (1.355-1.398 in both arms).
Adopted, `MAYA_GLM_MLA_VOPT` default on at `kv_lora == 512`.

Two earlier rounds in the same kernel had already produced a **−16.6 %** kernel (unvectorised
4-element staging) and a **−58.7 %** kernel (block form) that both arrived at **0 %** at the token,
the first because the staging arithmetic was still scalar, the second because the engine timed on
the host at that point. The lesson that made this one land: price the kernel at the token in the
same window, with one binary and the switch as the only difference.

## The four axes that closed between 12 and 13 December

| Item | Atom | What was tried | Result | Consequence |
|---|---|---|---|---|
| A690 | `moe_gate_up<22,16>` | LDS staging of the 4.6 KB activation (`VarC`, −8.00 % at 16.1 MB), persistent 60 CTAs, `NW=8`, serial unroll | `VarC` 1/3 negative, mean **+0.020 ms**; `VarD_NW8` −16.28/−19.11 % on SYNTH but not bit-exact with the 32-wide epilogue | rejected; the atom stays as A322 left it |
| A691 | `varc::mv_c14` at three small shapes | barrier-free unroll 4, 128 threads, 32-block chunks, split-K 2 | best arm −2.97 % on one shape and **+4.26 %** on the next, +40.64 % on the third; split-K 2 lossy | rejected: 1.71 waves/CU has no air |
| A694 | `hc3` | phase-1 overlap (A434), L2 reduction trimming, `float4` `ds_read` | best −1.99 % on SYNTH → **−0.027 ms/token projected**, under the 2 % synth gate | rejected without an engine build |
| A695 | `moe_route` | parallel warps + DPP top-k | **unreachable in the live path**: `route_par` requires `!rank_sel`, and the 288-expert pack sets `rank_sel = 1`; the arm is inert, +0.09 % (AR) / +0.33 % (prod) | rejected; no follow-up (the reachable path is 1.3 % slower anyway, A133) |
| A696 | `moe_down<21,4>` | the A675 serial-unroll mechanism moved to `T == 21` (121 → 58 VGPR) | **6/12** pairs on raw ms/token — no majority | not adopted; the mechanism stays limited to `T == 18` |
| A697 | `rdna_shared_down` | 2 rows/warp specialisation for the shared-expert down projection at `sh_type == 8` | **dead gate**: the live pack reports `sh_type = 14` (Q6_K) on all three cards, so the Q8_0 branch never fires; the synthetic −18 % was for a shape that does not exist here | reverted; successor A697b (same idea as a Q6_K specialisation through the existing `varc::mv_c14`) is running |

## 14 December — four adoptions, six closed axes, and a measurement error that looked like a regression

The night of 13/14 December ran fourteen posts. Four of them landed at the pillar, six were closed
with a number, and one of the closures was a measurement error of our own making that is worth
recording in full.

### The adoptions

**A714 — `varc::mv_c14`, `#pragma unroll 2` on the block loop.** The kernel is MLP-limited, not
barrier- and not occupancy-limited: 34 VGPR put two blocks per CU, the live `4096x8192` shape runs
4.25 rounds, and every block iteration carried four contiguous weight loads plus one `ds_read_b128`
— the wave could hold exactly one iteration in flight. Unrolling by two doubled that in flight:
SYNTH **−0.9 to −8.5 % on 6/6 shapes**, the pillar **26.7325 → 26.3085 ms/token (−1.53 %, 3/3
pairs)**, production **19.2608 → 19.0078 ms (−1.31 %, 2/2)** with `text_sha 73d149ab` in 6/6
bit-exact, canon **19.4575 ms/token = 51.39 tok/s**. One line, `git revert`-able. VGPR 34 → 44,
LDS unchanged at 8,196, scratch 0. Three other levers were priced and rejected in the same
bake-off: 16-lane sub-warp **+15 to +31 %** (and lossy, `max_abs_diff` 0.003-0.009), `__mul24`
±2 % with a flipping sign, 32-block chunks **+29 to +61 %**.

**A715 — `moe_gate_up<22,16>`, the next k-iteration's `q4/s4` in flight.** The IQ2_S loader was
prefetching the weights of the *current* row while the dot products of the previous one completed.
Moving the fetch one row ahead (`rows_dot_iq2s_pf`, switch `MAYA_GLM_GU22_PF`, default on) gave
SYNTH **−5.85 % at 64 VGPR / 0 spill** and the pillar **28.5748 → 28.4175 ms/token (−0.55 %, 3/3)**,
`text_sha 73d149ab` in 12/12. The production stage stayed undecided that night: `SPEC_FOLLOW` did
not pin the text in this window, which cost us the second acceptance stage until A737.

**A718 — the 131K indexer was already in the tree.** At 131K tokens the extra cost had just been
decomposed (A581): of **+12.41 ms** of kernel time, **73 %** was the DSA indexer (`dsa_score`
6.945 + `dsa_select` 2.165), **24 %** attention on the selected set, KV and weights constant. In
`src/kernels/cuda/glm_fast.cu` there were already **16 `dsa_score2` specialisations**, never
measured at that point. `MAYA_GLM_DSA_SCORE2=rl1b2` is **3.895× faster** than the live kernel with
identical scores *and* identical cells, and a four-pass rank select over the cards instead of one
bitonic pass adds another **1.25×**. At the token: 131K pillar **41.89 → 36.63 ms (−12.6 %)**,
131K production **31.27 → 27.02 ms (−13.6 %)** with the same text in all four runs, no FP16, no
fdot2, no new kernel. The indexer fell from **9.196 to 3.69 ms/token (−60 %)**.

**A719 — the TP3 fetch path was reading whole experts.** The posed hypothesis (replace foreground
host syncs) was wrong: there are none — the device parks on a host-mapped flag, and the 90 host
syncs per token are the TP collectives at 3.4 µs each (0.31 ms/token), not the 2.96 ms of fetch.
What did land is smaller and real: `fast_read_part()` now reads only the member slice rows of
gate/up (`f0*gu_row`, `gu_bytes`) instead of the whole expert, **−45 % bytes per miss**,
**19.8355 → 19.7390 ms/token (−0.49 %, 7/7 positions, `text_sha` identical per position)**. Writing
straight into the pinned slot instead was **+11 %** and is recorded, not adopted.

### The axes that closed, with the number that closed them

| Item | Atom | Verdict |
|---|---|---|
| A713 | prefill ring | **No silent cap**: `set_ring_override` does not exist in our 1.1.83; the ring follows the pinned share (≥ 90 % → 384) and on the GLM path a fixed 96-expert landing ring runs with **0.00 GB** of disk share, so it is not a disk ring at all |
| A717 | prefill MoE | **Axis closed**: unpacking to FP16 alone costs more than half the current expert price, and gfx906 has **no FP16 tensor performance** — a batched BLAS cannot pay that back |
| A720 | `GPU_PINNED_MIN_XFER_SIZE` | **String present, lever absent**: 0.0 % on SYNTH copies, −0.05 % prod, +0.21 % pillar, cold start 31.8-32.7 s against a 29.0 s gate. The threshold lives in the OpenCL DmaBlitManager (`hsaCopyStagedOrPinned`), not in the engine's `hipMemcpy` path |
| A722 | `hc3` fusion | **No adoptable rebuild**: hc3 is 21 % launch, 22 % Sinkhorn tail, 14 % second barrier. Fewer barriers were **slower** (+8.7 %), replication was **12.6×** slower (24 MB of L2 traffic per call), and the bit-exact micro-variants sat inside the noise (−0.43 % / +0.25 %) |
| A480 | `mv_shexp_mix` | **The gap was bookkeeping**: the atom's 6.77 ms is fully attributed to three call sites — F1 KDA projection **4.77 ms (70.2 %)**, F2 router+shared expert 1.72 ms, F3 DSA projection 0.26 ms. Earlier work had projected one of the three (1.68 ms), and four new mechanisms all came out slower |
| A726 | IQ2_S encoder | **The clipping sweep already exists**: our encoder carries 19 candidate factors (0.847-1.22) and weighted least squares; widening the sweep to 101 points and 0.30-1.30 moves the weighted reconstruction error by **−0.35 %**. The paper's gain lives in the training step, not in the encoder |

### The measurement that lied, and why it is in this file

For a few hours this project believed it had an 11 % regression: the *same* binary `a363328b`
measured **19.7040 ms** on 13 December and **21.9045 ms** on 14 December. The cause was not code and
not the download that was running — it was the **workload**: the first number is free generation,
the second is generation with `SPEC_FOLLOW` pinning a foreign 200-token continuation. Forcing the
model onto someone else's tokens lowers draft acceptance and costs **8-11 %**.

Over free generation the binaries sit at **19.7040** (`a363328b`, A705, median of three runs with a
4.0 % spread), **19.4575** (`f0be05f4`, A714) and **20.0375** (`7b83718f`, A715) — 3 %, inside the
known spread. The rule that follows is not "anchor per commit" but **"an anchor only with its
mode"**: every token number carries build, mode (free / `SPEC_FOLLOW`) and window state, and a
comparison across modes is a workload comparison, not a speed comparison.

Two smaller process findings from the same night, both now tooling: a script that compares rocprof
traces must compare **per call and only at equal call counts** (sums across traces with different
token counts produced a "94 % faster" artefact, and a config difference appeared as "2.25× slower"
at 882 against 42 calls); and a queue that removes finished lines can never report progress, so the
dashboard counts finished posts from the append-only log instead.
