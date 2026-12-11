# Where the time goes — the chain, link by link

This is the document that answers two questions with numbers: **which part of a token costs how many
microseconds**, and **what we changed in each part**. Everything here is measured on the same box
(3× MI50 32 GB, Ubuntu 24.04.5, kernel 6.8.0-151, ROCm 7.2.4, 150 W cap), and every row names its
work item so the raw data can be found.

Two different measurements are quoted, and they are not interchangeable:

- **§1** is the production path today (3 cards, layer split 15/15/15, DFlash2) — 19.56 ms per token.
- **§2** is a per-kernel profile (`rocprof`) of the **2-card** layout at 29.2 ms per token. It is the
  only per-atom profile we have; the layout changed afterwards, so the *shares* are still the best
  guide to where the bytes go, but the absolute milliseconds belong to the old layout.

---

## 1. The production path as arithmetic (A576, 11 December)

A regression over **9,005 real rounds** of 128 production requests (`ledger-a395.jsonl`), with the
engine's own `draft_ms`, `win_ms`, `n_draft`, `n_acc`:

```
win_ms   = 11.68 + 12.36 * (1 + n_acc)          R² = 0.9773
draft_ms = 8.31                                 (median per width: 8.34 / 8.42 / 7.98, slope -0.177, R² 0.069)
D        = 19.99 ms fixed = 8.31 draft + 11.68 window
γ        = 0.618   (accepted drafts per offered draft)
κ        ≈ 0       (the draft costs the same at width 1, 2 or 3)
```

Reading it: **a draft round costs 8.31 ms regardless of its width**, and **every realized row costs
12.36 ms** on top of an 11.68 ms fixed window. That is why a speculation controller has nothing to
optimize (§"what did not work" below) — the width is not a cost knob. The levers that remain are the
fixed 11.68 ms, the per-row 12.36 ms, and γ.

## 2. The per-kernel profile (rocprof, 20 tokens, 2-card layout, 29.2 ms wall, d199)

17,025 dispatches for 20 tokens = **851 dispatches per token**. Sums are over both cards; `% wall`
adds up past 100 % because both cards and their overlap are included. Card 1 sets the wall
(25.6 ms, 88 % busy), card 2 runs 22.7 ms (77 %).

| # | Atom (kernel) | K1 ms | K2 ms | Sum ms | % wall | bound by | what we did |
|---|---|---:|---:|---:|---:|---|---|
| 1 | `mv_kernel_t<14>` (all `*_mv`) | 11.66 | 9.99 | **21.65** | **74** | bandwidth — a GEMV reads every weight | callers cut: head-wise GEMV, two rows per warp in the draft body (§3) |
| 2 | `moe_gate_up_kernel<22,16>` | 4.40 | 4.02 | 8.42 | 29 | compute + bytes | `SPLIT` (dead branch removed): −3.10 % |
| 3 | `moe_down_kernel<18,4>` | 1.34 | 1.24 | 2.58 | 9 | compute + bytes | tried `NR=2`: worse (−3.2 %), not adopted |
| 4 | `hc3_kernel` | 1.25 | 0.83 | 2.09 | 7 | launch / latency | load overlap: −8.7 % per call |
| 5 | `headwise_gemv` | 0.84 | 1.01 | 1.85 | 6 | latency | constant K, loads hoisted: −41 µs/layer (calculated) |
| 6 | `moe_route` | 0.94 | 0.89 | 1.84 | 6 | latency, barrier behind it | none adopted (a 7.4 µs host copy is inside it) |
| 7 | `mla_split` | 0.74 | 0.86 | 1.61 | 6 | latency (split + combine) | none adopted |
| 8 | `kda_prep` | 0.85 | 0.58 | 1.44 | 5 | latency | none adopted |
| 9 | `copyBuffer` | 0.65 | 0.25 | 0.90 | 3 | DMA | fold into `hc3`: −0.157 ms (calculated) |
| 10 | `moe_down<21,4>` | 0.43 | 0.36 | 0.78 | 3 | compute | — |
| 11 | `kda_rec` | 0.44 | 0.32 | 0.76 | 3 | latency | none adopted |
| 12 | `moe_cpu_wait_streams` | 0.34 | 0.20 | 0.55 | 2 | CPU lane | grid variants: SYNTH −10.6 %, pillar ±0 |
| 13 | `gate_up<11>` (draft) | — | 0.55 | 0.55 | 2 | compute | two rows per warp: 288.18 → 287.44 µs |
| 14 | `moe_fetch` (PCIe) | 0.40 | 0.12 | 0.52 | 2 | PCIe | `PROMOTE=0` under TP3: −19.4 % |
| — | kernel-free | 3.6 | 6.5 | — | 12 / 22 | **waiting** (the only true idle) | — |

**The shape of the problem.** One atom is 74 % of the wall and it is a weight-reading GEMV: it cannot
be made faster by fewer instructions, only by **reading fewer bytes** or **being called less often**.
Atoms 4–11 together are 9.5 ms and are latency-bound — there the lever is fewer launches and fewer
barriers, not arithmetic.

## 3. What we changed, in chain order

| Chain link | File (our kernel) | Lever | Before → after | gain | bit / KL | source |
|---|---|---|---|---|---|---|
| `moe_gate_up` | `glm_fast.cu:5728` | `SPLIT`: dead `ei == k` branch gone; 128/44/13 → 61/0/0 VGPR/spill; 1 → 2 blocks/CU | 27.920 → 27.056 ms/token | −0.845 ms (−3.10 %) | bit-exact, 10/10 | A322 |
| `moe_gate_up`, `MINWAVES=4` | same | 64 VGPR, 336 B spill | +1.78 % at TP3 (6/6) | **rejected** | bit-exact | A257/A267 |
| `hc3` | `fused_gr.cu:2176` | load overlap, 1342 → 1329 instructions, 0 spill | 18.40 → 16.80 µs/call (90 calls/token) | −1.60 µs (−8.7 %) | bit-exact | A172/A173 |
| `mv` reduction | `native_mmvq.cu`, `wave32_on_64.h` | 5-stage DPP butterfly instead of `__shfl_xor` | 1230.6 → 622.2 ns | −49 % | not measured | A233 |
| `mv` LDS activation | `glm_fast.cu` | activation stays in LDS (`MV_LDS_ACT=1`) | −37 % per kernel | adopted | KL 0 | d207 |
| CPU lane | `glm_fast_path.cu:4045` | one shared pool, 16 threads (was 10 per split part) | 0.511 → 0.287 ms/expert; 49.06 → 36.57 ms | −25.5 % | not measured | d177 |
| deferred CPU expert | `glm_fast_path.cu:7575` | `DEFER_CPU=2` | 35.21/34.89 → 33.54 ms | −4.7 % | KL 0.000299 | d183 |
| draft body | `glm_fast.cu` | two rows per warp over four columns | draft 7.317 → 6.443 ms; round −1.13 ms | −11.9 % draft, −14.0 % per token (layer split) | text 18/18 identical | A565 |
| draft rows form | same | flat `MV_ROWS_FORM=1` (the per-shape table lost +102 µs) | −0.87 ms/round | −11.9 % (TP3) | text 18/18 identical | A565 |
| expert refill | `glm_fast_path.cu:6887` | `PROMOTE=0` under TP3 | 26.873 → 21.667 ms/token | −5.21 ms (−19.4 %) | bit-exact logits | A369 |
| pick list (k=4) | `glm_fast.cu` down kernel | two column groups (`S=2`) | 50.47 → 32.30 µs | −36 % | bit-identical 27/27 | A316/A477 |
| drafter at all | DFlash2 path | block drafter instead of MTP | 34.92 → 27.00 ms (then 19.72) | −22.7 %, then production 50.7 t/s | n/a (serve path) | d226/A387 |

**The single largest lever was not a kernel**: the CPU lane went from 10 threads per split part to one
shared pool of 16 (−25.5 %), because the lane work is hidden behind the GPU most of the time and the
old split fought for the same cores.

**Withdrawn numbers** live in `docs/GFX906-SETTINGS.md`; the pick-list bandwidth "278 → 548 GB/s" is
one of them (the denominator was an 8-expert pool instead of 2.70 MB, so it was 4× too high; the
corrected figure is 67.7 → 136.2 GB/s).

## 4. The prefill chain (chunks, not tokens)

Prefill is not a chain of kernels but a chain of **chunks** walking through three stages. Measured
(11 December, A580/A579/A023):

```
21,752-token prompt, --prefill 4096   315 t/s baseline
                     PREFILL_SUB=2048 325 t/s   (-3.07 %)
 8,222-token prompt                   280.7 -> 301.4 t/s  (-6.87 %)
131,053-token prompt                  368.1 t/s (prod) / 366.4 (AR)
chunk sweep 1024 / 2048 / 4096        306.6 / 336.2 / 320.7 t/s
fit                                   c0 = 800.5 ms fixed per chunk, c1 = 2.101 ms/token, rms 0.34 %
optimum                               2,035 tokens per chunk
```

So a chunk costs **0.8 s of fixed work** before it computes anything — that is why a long prompt is
*more* efficient per token (368 t/s at 131k against 315 at 22k) and why chunk size is a real knob
while the card count is not.

## 5. What this says about the next step

- **Decode**: 74 % of the wall is a bandwidth-bound GEMV. Fewer bytes (a lower tier) or fewer calls
  (fusion) move it; instructions do not (A565 measured a 59 % SYNTH gain that never reached the wall).
- **The latency atoms** (4–11, 9.5 ms) still hold ~5.9 ms on the critical card and are untouched:
  fewer launches, fewer barriers.
- **Prefill** is 3.5× behind a foreign stack on the same cards (llama.cpp: 1,145 t/s at `-p 2048`,
  A184) because our path lacks GEMM-shaped tiles. That is an untouched axis, not a hardware wall.

Per-switch numbers, including everything measured and **rejected**, are in
[`GFX906-SETTINGS.md`](GFX906-SETTINGS.md). The story of how the rig got from 11.27 to 50.7 tokens/s
is in [`GFX906-ROADMAP.md`](GFX906-ROADMAP.md).
