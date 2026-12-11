# gfx906: the foreign WHT128-HLUT4 decoder — what transfers, what does not, with numbers

The public reference is `bespokeontology/hy4-flash-wht128-hlut4` (Apache-2.0), a complete HIP engine
for this card family: a 4.125-bpw format built from a Walsh-Hadamard rotation plus one global
8-level codebook, a 528-byte 32x32 tile, and decode kernels declared with `__launch_bounds__(128,4)`.
Their README claims 1600 tok/s prefill and 53.3 tok/s decode on 5 MI50 + 2 Tenstorrent P150A.
This note records which of those five mechanisms pays on **our** IQ2_S path and which does not, so
that nobody builds them again to find out.

## The two formats side by side

| | ours (IQ2_S) | theirs (WHT128-HLUT4) |
|---|---|---|
| bits per weight | 2.5625 | 4.125 |
| bytes per weight | 0.3203 | 0.5156 (+61 %) |
| scale granularity | one 4-bit scale per **16** weights | one f16 RMS scale per **128** weights |
| decode | 16 weights per codebook lookup, 4 weights per `v_dot4_i32_i8` | 1 nibble -> 1 LDS read of a 16-float LUT -> 1 `v_fma_mix_f32` |
| work per weight | 0.101 wave-instructions | 0.246 wave-instructions |
| measured time per weight | 1.094 ps (292.7 GB/s, IQ2_S at 2.5625 bpw) | 4.72 ps (109.3 GB/s at the same bytes) |

Sources: block layout `block_iq2_s` / `block_iq4_xs` in `ggml-common.h`; our kernel figures from the
gfx906 assembler of the production instantiations (`moe_gate_up_kernel<22,16,0,0,1,...>` 61 VGPR,
414-instruction loop, 4096 weight elements per iteration); theirs from their own assembler plus a
same-shape, same-bytes microbench in a SYNTH window (25 rounds, median, bit-gate on the arithmetic).

## What transfers

**The prefill dispatch, not the prefill kernel.** Their expert prefill does not run a quantised dot
kernel at all: routes are counting-sorted per expert on the host, each group is dequantised to f16
into a double-buffered ring and issued as **one** `rocblas_gemm_strided_batched_ex` with the expert
count as the batch dimension (`m_pad` 8/16/128, groups sorted descending by rows per expert). Their
own engine, rebuilt for three cards, measures 503.2 tok/s prefill (167.7 per card) and 44.0 tok/s
decode (14.67 per card) — against our engine's 117.7 and 12.13 per card. That is +42 % prefill per
card with the same hardware, and the mechanism is a threshold (`>= 20` tokens per expert), not an
instruction trick: a 4096-token chunk yields 128 tokens per expert, 6.4x above it.

Cost: an f16 expert path inside the GLM prefill (the plumbing exists as a fallback for types MMQ
cannot do), a dequant ring, a batched call over >= 8 experts, and a KL gate — the f16 dequant is not
bit-identical to the quantised blob.

**The occupancy construction — but we already did it better.** Their decode kernels hold <= 64 VGPR
by declaration (43 VGPR at 4 waves/SIMD, 403/403 kernels zero-scratch, zero spill). Our gate/up
kernel sat at 128 VGPR, 2 waves/SIMD, one block per CU, because of a dead branch (a 14-type switch
for the shared expert) rather than a computation. Compiling that branch out gave 61 VGPR, 0 spill and
two blocks per CU: measured **-3.10 %** per token at the pillar (27.920 -> 27.056 ms/token, 10/10,
bit-exact) and it is the shipped default.

## What does not transfer

* **The LUT decoder itself.** At equal byte count it is 2.9x slower than the arithmetic decoder
  (109.3 against 317.0 GB/s), and 73 % of its time is in the dependency/stall share, not in bytes
  (14.1 % of the byte ceiling) and not in issue slots (12.6 % of the instruction rate). The reason
  in one line: their format costs one LDS read per weight, ours costs one per sixteen.
* **The 528-byte tile as a quality argument.** Their scale covers 128 weights; ours covers 16
  (IQ2_S) or 32 (IQ4_XS). Adopting the tile without the rotation pays 61 % more bytes for a coarser
  scale.
* **The WHT128 pre-rotation on its own.** The rotation is exact and cheap on the activation side, and
  this tree already carries a 128-point orthonormal Hadamard (`glmd_had.cuh`, used for the DSA
  indexer behind `MAYA_GLM_IDX_HADAMARD`), so the activation half would cost under 0.1 % of the token
  time. But it only pays together with a re-quantised pack, and repacking the weight layout is closed
  by rule. It remains a quality question at 4.125 bpw, not a speed lever.
* **Forcing four waves with `waves_per_eu(4)`.** Measured statically on the branch-carrying kernel:
  64 VGPR, but 336 B of scratch, +18.3 % instructions and +187 % global loads. Raising occupancy by
  capping registers loses to removing the reason for the pressure.

## Measured on the card: the four A042 arms (A043, 2026-12-11)

The A042 work-item built four GEMV variants over this arithmetic and checked them in a host model;
**nothing was timed on the GPU**. A043 ran them on card 0 of the MI50 box (empty card, SYNTH gate
`GUELTIG`, 20 warm-up, 200 events per arm, median/p10/p90). Same data for every arm, one parameter
per comparison, every output value checked against a double reference (16384 and 4096 values per
shape, all 0 or PASS, `nonzero` counted so a zero-versus-zero match cannot pass as correctness).

| arm | geometry | n_ff=2048, K=4096 | n_ff=8192, K=2048 | MB | GB/s (prod shape) |
|---|---|---|---|---|---|
| a | 256 thr, 8 warps x (2 gate + 2 up), 32 lanes/row, sign by arithmetic | **34.10 us** | **50.56 us** | 5.38 | 157.7 |
| a_lut | identical, sign from a 256-entry LDS table | 34.14 us | 51.26 us | 5.38 | 157.6 |
| b | 128 thr, 32 rows/block, 4 lanes/row, LDS sign table | 73.23 us | 68.81 us | 5.38 | 73.4 |
| c | HLUT4 pair, 128 thr, 4 lanes/row, 16-level f16 LUT (4.125 bpw) | not runnable at K=4096 | 67.70 us | 17.31 | 255.7 |

* **The sign table is not a lever, and that is now measured, not argued.** The one-parameter pair
  `a` against `a_lut` spends 80 fewer instructions (912 -> 832, -8.8 %, `ds_read` 0 -> 16) and buys
  +1.4 % / +0.1 % / +1.2 % — a loss inside the p10..p90 spread on all three shapes. The kernel is
  not instruction-bound at these launch sizes, so the instruction diet named in the roofline note
  cannot pay on its own.
* **The foreign geometry loses by geometry, not by decode.** 32 rows per block yields only
  `n_ff/32` blocks: 64 at the production shape and 24 at the TP3 width, i.e. fewer blocks than the
  60 CUs, so the launch runs one partial wave — 2.15x and 3.75x slower. Porting it is closed.
* **`c` cannot run our production K at all**: it stages the activation in `__shared__ float
  s_x[2048]`, so K=4096 writes 16 KiB into an 8 KiB array. Its 255.7 GB/s is a different format
  (1.61x the bytes per weight), so the microsecond column is not comparable — the byte-rate line is.
  **Open contradiction:** this 255.7 GB/s sits 2.3x above the 109.3 GB/s that A255 measured for the
  HLUT4 decoder at equal byte count. The runs differ in launch size (8192 rows, 256 blocks here) and
  neither is an equal-byte control for the other; the point stays open rather than explained away.
* Cold start (one launch per host round trip) costs 4.6 us at the production shape and 6.9 us at the
  TP3 width — 13.5 % and 45.8 % of the kernel time. Any per-call GB/s figure quoted for these shapes
  carries that share; the ranking of the arms does not.

Raw data: `run/kette/A043/A043/w1/run_w2.log`; decomposition `run/kette/A043/atlas/A043-w1.json`;
table + verdict `run/kette/A043/A043/w1/A043-varianten-gpu.md`.

## The one-line answer to "why only 40 % of the byte ceiling"

Because at 2.5625 bpw the byte term is not the wall. A weight costs 0.3203 B, i.e. 0.413 ps at the
measured 775 GB/s ceiling, while the decoder needs 0.717 ps of issue floor and runs at 1.094 ps —
the 34 % between floor and measurement is stall, dominated by the loop that gates four row groups on
a single `s_waitcnt lgkmcnt(0)` behind the LDS codebook reads. The levers are an instruction diet
(152 -> 128 instructions per wave call with the sign table, another 40 of 152 in the 64-bit row
address) and that wait, not a foreign decoder.

Every number above is traceable to a raw report: the roofline figures to the IQ2_S roofline note
(`GFX906-ROOFLINE-IQ2S.md`), the decode audit to `GFX906-DECODE-AUDIT.md`, the settings row to
`GFX906-SETTINGS.md`, and the foreign-side measurements to the work-item reports that produced them.
