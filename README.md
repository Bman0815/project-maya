<h1 align="center">Project Maya — gfx906 / MI50 fork</h1>

<p align="center">The <b>AMD Instinct MI50</b> branch of <a href="https://github.com/mw00/project-maya">Project Maya</a>:
measured, patched, and with everything that did not work written down next to everything that did.</p>


## MI50 in four commands

```bash
git clone https://github.com/Bman0815/project-maya.git   # this branch is the default: the engine
cd project-maya
./build.sh                                               # ROCm 7.2.x + cmake, ~20 min
./maya.sh --setup --model glm-maya-m                     # Maya-M, 116 GB, 3 shards, sha256-checked
./maya.sh                                                # start it
```

The model is **Maya-M** (`glm-maya-m`) — Project Maya's own IQ2_S quant of GLM-5.3-Flash, from
`peasantsmith/GLM-5.3-Flash-Maya-GGUF`. The engine downloads it itself; nothing has to come from us.

On our three MI50s we start it with the switch set and the layer split:
`./scripts/run-mi50.sh --pack <pack dir> --cards 3 --split 15,30` (`profiles/mi50-3x32gb.env`).
Build, run, the switch table and the numbers: **[MI50-GFX906.md](MI50-GFX906.md)**.

---

## The code is on `gfx906/mi50-1183`, not on this branch

`main` tracks upstream and carries the measurement log (`docs/GFX906-ROADMAP.md`,
`docs/GFX906-SETTINGS.md`). The **engine we run** — upstream v1.1.83 plus 44 files of gfx906 work —
lives on a branch, because our kernels do not survive upstream's 1.1.93+ rebase:

```bash
git clone -b gfx906/mi50-1183 https://github.com/Bman0815/project-maya.git
cd project-maya && cat MI50-GFX906.md     # build, run, the productive switch set
```

Note that several of the wins are **opt-in switches**; `profiles/mi50-3x32gb.env` carries the set we
run, and starting without it costs more than 5 % of short-prompt speed and the whole 131K win.

## What this fork is

Maya runs large MoE models on your own GPUs. This fork carries the changes and the measurements for
one specific card — the **AMD Instinct MI50 32 GB (gfx906, wave64, 60 CUs)**, a card without matrix
cores, without FP8/FP4, and without peer-to-peer. On three of them, serving **GLM-5.3-Flash
(321 B, 45 layers, MoE, IQ2_S tier, Maya-M)**:

| Layout | Drafter | ms/token | tokens/s (200 tokens prose) |
|---|---|---:|---:|
| layer split 15/15/15 on 3 cards | DFlash2 | **19.72** | **50.7** |
| layer split 15/15/15 on 3 cards | none (AR anchor) | 31.78 | 31.5 |
| expert split (TP3, all 45 layers on every card) | none | 20.86 | 47.9 |
| expert split (TP3, all 45 layers on every card) | DFlash2 | 31.47 | 31.8 |

### At 131k tokens of prompt (11 Dec 2026)

Same cards, same binary, one prompt of 131,053 tokens, 200-token answer, `temperature=0`, four runs
discarded. Both arms decoded the identical text (the engine's `MAYA_GLM_SPEC_FOLLOW` forces it), so
this is a like-for-like row:

| Layout | Drafter | ms/token | tokens/s | prefill |
|---|---|---:|---:|---:|
| layer split 15/15/15 on 3 cards | DFlash2 | **33.64** | **29.7** | **368 tokens/s** |
| layer split 15/15/15 on 3 cards | none (AR) | 45.22 | 22.1 | 366 tokens/s |

After the 14 December indexer work (A718) the 131k decode is **27.02 ms/token = 37.0 tokens/s** with
the drafter and **36.63 ms/token** without it; the indexer fell from 9.20 to 3.69 ms/token, bit-exact
(scores and selected cells identical, same text in all four runs).

A long prompt does not slow the prefill down — it reads at 368 tokens/s against 235–330 tokens/s at
8–22k, because the expert cache is warm after the first chunk. The decode pays the longer KV path
once per *round*: production 19.56 → 33.64 ms, AR 29.46 → 45.22 ms. Against a 2× RTX A6000 entry at
131k (60.7/50.9/32.1 tokens/s decode, 1726/1629/1298 tokens/s prefill) this rig sits level with its
slowest decode column and 3.5× under its slowest prefill. Details: `docs/GFX906-SETTINGS.md` §5.

### Maya as it was, and this fork now — same three cards

| | ms/token | tokens/s |
|---|---:|---:|
| first measurement on three cards (29 Nov 2026, before the decode work) | 34.92 | **28.6** |
| the same build with the MTP drafter of that time | 27.00 | **37.0** |
| this fork, 11 Dec 2026: layer split 15/15/15 + DFlash2 | 19.72 | 50.7 |
| this fork, 14 Dec 2026 (morning): A714/A715/A718 in the engine | 19.46 | 51.4 |
| this fork, 14 Dec 2026 (evening): A715 taken back out, mv_c14 form dispatch | **18.05** | **55.4** |

All three rows are the same three-stage split on the same three cards; what changed between them is
the engine, not the hardware. The legend for every row: **prose prompt, 200-token answer,
`temperature=0`**, four runs discarded, the figure taken from the engine's own timing — not from a
stopwatch around the HTTP request.

The first measurement in this fork's archive was **11.27 tokens/s** (16 November 2026, two cards,
48 GB host RAM, model over NVMe, no drafter); the current one is **50.7 tokens/s** (10 December 2026).
The archive behind it is 338 recorded levers from three and a half weeks of work — adopted and
rejected ones alike.

**The AR anchor is the reference, and it is reproducible:** no drafter, one prompt, 200 new tokens,
`temperature=0`, four runs discarded, six measured → **0.08 %** run-to-run. The production path with
the drafter is *not*: the same prompt produced 62 different answer texts over 80 requests, and the
time per token follows the text (1.02 % spread inside one text trajectory, 17.28 % across them).
Every comparison in this fork therefore only counts when both arms produced the same answer text.

## The machine

| | |
|---|---|
| GPUs | 3× AMD Instinct MI50 32 GB, `gfx906`, wave64, 60 CUs, 4 MB L2 |
| Board / CPU | ASUS X99-A · Intel Xeon E5-2673 v4 (20 cores / 40 threads, Broadwell-EP) |
| RAM | 256 GB RDIMM DDR4-2400 (intermediate state on the way: 128 GB at 2133) |
| GPU link | **no peer-to-peer**: BAR0 16 GiB against 32 GiB of VRAM, no Resizable-BAR, `hipDeviceCanAccessPeer` = 0, no KFD P2P — the tensor-parallel collective runs over a host DDR4 ring, 12.7 GB/s measured |
| Power | 150 W board cap per card, DPM `high`; `sclk` 1143–1725 MHz |
| Storage | one NVMe for the model pack, the active pack on a RAM disk (load 85.8 → 33.4 s, decode unchanged) |
| Software | Ubuntu Server 24.04.5 LTS (Noble), kernel 6.8.0-151-generic (the 24.04 GA line, not HWE), ROCm 7.2.4, AMD Clang; `-DMAYA_ENABLE_CUDA=OFF -DMAYA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx906` |

What the hardware forbids: no matrix cores (the only useful dot is `v_dot2_f32_f16`), no packed byte
arithmetic, no FP8/FP4, no P2P, and a measured memory ceiling of **775 GB/s**, not the datasheet's
1000 GB/s.

## Start it

```bash
./start-maya.sh            # the measured optimum: drafter on, 4-token window, 16-thread shared CPU lane
DFLASH= ./start-maya.sh    # the same without the drafter — the reproducible AR reference (0.08 %)
./start-maya.sh --print    # only show the generated config and the command
```

Every value in that script carries the number it was measured at and the work item that measured it.

## What did not work (with the numbers)

- **A bigger draft window**: 16 rows instead of 4 cost **+18.1 %** in all eight domains (31.68 → 37.42
  ms/token), and the batched window cost **+72.0 %** (39.877 against 23.181 ms/token).
- **A draft width by text type**: 0 of 6 runs, **+0.74 to +2.54 ms**.
- **The n-gram drafter** instead of the model's own: **−2.6 to −7.6 percentage points** of acceptance
  at the first position, and no draft time saved (the 7.4–7.8 ms draft round stays, only the tokens
  are exchanged).
- **Sharding the draft head over the ranks**: **−0.86 ms** per round, but **−14.1 %** acceptance and
  **+4.1 %** per token — each rank's GEMV rounds differently.
- **Staggering the verify window under tensor parallel**: **+22.95 ms** per round. The layer-split
  overlap works on the CPU lane's answer, which does not exist under tensor parallel.
- **KV quantization for decode**: Q8_0 KV cost **−21.2 %** decode. It is a capacity lever, not a
  speed one (int8 KV does shrink a 512k context from 12.88 to 6.44 GB).
- **The 150 W cap removed**: **+7.5 %** prefill, no decode change. **ROCm 6.1** instead of 7.2.4:
  **−7.60 %** decode, **−7.39 %** prefill.
- **A static placement plan**: the automatic layer split was already the best explicit one
  (22.050 against 22.148 / 22.396 / 22.360 ms); dropping the third card cost **+30.40 %**.

## Where the rest is

| | |
|---|---|
| **The engine changes** | branch [`gfx906-v1.1.83`](/Bman0815/project-maya/tree/gfx906-v1.1.83) — 14 files, +2919/−186, the v1.1.83 base. Porting the set to the current release is in progress. |
| **Where the time goes** | [`docs/GFX906-CHAIN.md`](docs/GFX906-CHAIN.md) — the token path link by link: the 15 kernels with their milliseconds and share of the wall, what we changed in each (before → after, bit-exactness, work item), the prefill chunk arithmetic, and which parts are still untouched. |
| **How it got here** | [`docs/GFX906-ROADMAP.md`](docs/GFX906-ROADMAP.md) — 11.27 → 50.7 tokens/s: the timeline with dates, the same chain in before/after order, the TP3 construction site, the hardware, and everything that was measured and did not work. |
| **Every switch, with its number** | [`docs/GFX906-SETTINGS.md`](docs/GFX906-SETTINGS.md) — the ledger: what was adopted, what was measured and rejected, and why. |
| **The technique entries** | public corpus [`lxe/inference-optimization`](https://github.com/lxe/inference-optimization), search `gfx906` — kernels, drafter, prefill, offload, and the measurement discipline. |
| **The engine itself** | [upstream Maya](https://github.com/mw00/project-maya) — install, model picker, all other cards and backends. This fork only changes what the MI50 needs. |

## License and credit

The engine is upstream Maya (see its `LICENSE` and `NOTICE`); this fork adds measurements and the
patches listed in `docs/GFX906-SETTINGS.md`. The settings ledger and the technique entries were
drafted from measured data with DeepSeek V4.1 Flash (1017).
