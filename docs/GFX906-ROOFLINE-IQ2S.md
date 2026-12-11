# gfx906 / MI50: the IQ2_S decode roofline (instruction term), measured in ISA

Work item A030 (2026-12-11). Question: for the 2-bit expert format, is the decoder **byte-bound** or
**instruction-bound** — and does a shift path beat the codebook LUT at some tile shape?

Answer in one line: **neither**. The two floors sit 1.45x apart, the measured wall sits 1.53x above the
higher one, so the wall is stall/occupancy — and the only two instruction levers large enough to touch
the floors are the 64-bit row addressing (26 % of the call) and the sign table (16 %).

## The terms

Per (weight,row), i.e. per one output row and one 2-bit weight:

| term | value | source |
|---|---:|---|
| weight bytes | 0.413 ps | 82 B / 256 weights (2.5625 bpw) at the measured 775 GB/s ceiling |
| activation, NR = 16 | 0.081 ps | one q8_1 read per 32 weights, shared by NR rows |
| decode instructions | 0.679 ps | 152 instructions per wave call, counted from the gfx906 ISA (below) |
| the 8 dp4a | 0.038 ps | same count |
| **issue floor** | **0.717 ps** | max(bytes+activation, decode+MAC) at 414 G SIMD16 slots/s |
| measured (`moe_down`, 2.5625 bpw) | 1.094 ps | 73.4 us for 21.50 MB = 292.7 GB/s — 377 fs, 34 %, is stall |

At NR >= 8 rows per warp the instruction path is the binding floor; at NR = 4 and below the activation
re-read is. Bytes reach their ceiling only at **I_call <= 112.7** instructions per call; today's decoder
is at 152, so it would have to shrink by 26 % before bytes mattered at all.

## The instruction count, per wave call (2048 (weight,row) pairs)

```
hipcc -O3 --offload-arch=gfx906 -ffp-contract=off --save-temps -c kernel.hip -o kernel.o
I_call = N(NR=2) - N(NR=1)          # one extra inlined dw<22> body, everything else identical
```

| atom | instructions | note |
|---|---:|---|
| activation load | 4 | 2 x `buffer_load_dwordx4` + 2 converts |
| index / scale bytes | 22 | `v_bfe` 6, `v_lshlrev` 5, `v_and` 11 |
| **64-bit row address** | **40** | `v_add_co_u32` + `v_addc_u32`, 20 each — `rows[r] + kbx*82` rebuilt per k |
| codebook lookup | 4 | `ds_read_b64` |
| sign expansion + negation | 38 | `hip_fast_signs` bit-parallel, 4 groups |
| `v_dot4_i32_i8` | 8 | 32 weights x 4 int8 lanes |
| final scale | 36 | `(s0*ls0 + s1*ls1 + (s0+s1)/2)/4`, `d*x.d` |
| **total** | **152** | 51/57 VGPR, 0 spill, 0 private |

The same file with the 256-entry sign table that the RDNA path already uses (`dw_rdna<22>`, non-direct
branch) counts **128** instructions per call: −24 (−16 %), plus 4 `ds_read_b128` and 4 KiB more LDS.
Bit-parity of the two sign paths was checked over all 2048 (block, sign byte) pairs of the self-test.

## Batch crossover

Weights read once, decoded once, M tokens sharing the tile: from **M = 13.1 tokens per weight tile** the
dp4a work outweighs the weight bytes. A path that decodes per token can never reach that point — it pays
0.679 ps of decode per token — which is the same trap the `iq2_s_pair_matvec` kernels name
("the `_chunked` kernel re-dequants per member").

## Why the LUT stays

The IQ2_S codebook has exactly three byte values (8, 25, 43) over its 1024 entries, but **no single index
bit and no bit pair determines a value** (bits 8/9 take part), so a shift path would have to expand 1024
terms. Table traffic is 1 B of LDS per weight against 0.32 B of HBM, i.e. 9.1 % of the byte term
(18.3 % with the 2-way bank conflict an 8-byte entry forces) — LDS is no limit at any tile shape.
This matches the earlier microbench: the arithmetic decode was 2.9x slower than the LUT form at equal
byte count.

## Ranked levers (none measured at the pillar yet)

1. **Sign table instead of the bit-parallel expansion** — 152 -> 128 instructions per call (−16 %); at an
   unchanged issue efficiency 1.094 -> 0.921 ps per weight, 292.7 -> 348 GB/s. Upper bound, not a
   measurement: at NR = 16 the table arm spills 1184 B, so it must be built at NR <= 4.
2. **Hoist the 64-bit row address** — 40 of 152 instructions are `v_add_co`/`v_addc` for a per-call
   64-bit pointer. A 32-bit offset per row built outside the k-loop (or `row += 82` strength reduction)
   removes up to 26 %; together with (1) the call falls to ~88 instructions, below the 112.7 threshold.
   Measurable in the same arm as (1).
3. Not a work item: 2-bit packing of the codebook (LDS is 9 % of the byte term) and any shift path
   (not decomposable) — both closed with a number.

Counter-evidence to keep in view: raising occupancy won 16.7 % **with 18 % more instructions**
(`MAYA_GLM_GU_SPLIT`, MW4). So the wall is stalls first; an instruction diet has to be measured at the
pillar before it is believed.

Harness: `run/kette/A030/A030/w1/` — `kernel.hip` (live decoder + sign-LUT arm + ggml reference + self-test,
prints `SELFTEST ok`), `map.json`, ISA dumps. Table copied from `ggml-common.h` (MIT).
