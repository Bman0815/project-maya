# gfx906 decode: instruction economy of the four hot GEMVs (A040, 2026-12-11)

Static audit of the decode kernels that carry most of the token time, measured against the live
profile of the running engine (MODEL: GLM-5.3-Flash Maya-M IQ2_S, 3x MI50, layer split 15,30,
card 0 = layers 0-14 = 12 MoE + 12 KDA layers). No decay arm was started for this: the numbers below
are the engine's own profile marks multiplied against a byte basis that closes exactly against the
pack's expert blob (5,373,952 B gate+up + 3,604,480 B down = 8,978,432 B = `blob_bytes`).

## The result

| kernel | ms/token | GB/token | GB/s | % of 775 | instr/32 weights | instr/128 B | instruction cap | cap/actual |
|---|---|---|---|---|---|---|---|---|
| moe_gate_up (IQ2_S, 4 rows/warp) | 2.443 | 0.516 | 211 | 27 % | 3.27 | 41 | 1.592 ms | 65 % |
| moe_down (IQ3_S, 2 rows/warp) | 1.020 | 0.346 | 339 | 44 % | 3.59 | 34 | 0.874 ms | 86 % |
| kda_proj_mv (Q6_K, 1 row/warp) | 2.033 | 0.991 | 487 | 63 % | 5.75 | 28 | 2.097 ms | 103 % |
| router_shexp_mv (F32 router + Q6_K) | 0.539 | 0.277 | 514 | 66 % | 5.75 | 28 | 0.468 ms | 87 % |
| the four together | 6.035 | 2.130 | 353 | 45.5 % | | | | |

Instruction cap: 60 CU x 4 SIMD16, a wave64 instruction occupies one SIMD for 4 cycles, so one
wave-instruction per cycle per CU = 1.035e11 per second at 1.725 GHz. The 103 % row is the
self-check: a cap below the measured time at 1.143 MHz would be impossible, which places sclk at
the top of the DPM range during these kernels.

## What it means

None of the four is bandwidth-bound. The aggregate 45.5 % of the 775 GB/s measured ceiling is an
instruction-economy ceiling: a weight costs 0.10 (IQ2_S, four rows in parallel) to 0.18 (Q6_K, one
row) wave-instructions, i.e. 41 instructions per 128 B for IQ2_S against 28 for Q6_K. That is why the
larger format wins - Q6_K streams at 63 % of the byte ceiling, IQ2_S only at 27 %.

Consequence for tuning: bytes and prefetch are the wrong axis here. The only levers are fewer
instructions per weight, or recovering the one kernel that sits 1.53x above its own instruction cap
(`moe_gate_up`, whose loop gates all four row groups on a single `s_waitcnt lgkmcnt(0)` after the
four LDS codebook reads).

Rejected on this evidence, with the reason so nobody re-tries them:

* prefetch first in `moe_gate_up` - it runs at 61 VGPR with 512-thread blocks, exactly the boundary
  for two blocks per CU; a 5-VGPR prefetch halves occupancy;
* byte-side work on `router_shexp_mv` (the F32 router is 25 % of its bytes but it is instruction-bound);
* the IQ2 sign mask as a new idea - it has been in the tree since v1.1.64 (A081, bit-exact, default off,
  net expectation below the adoption threshold).

Source of every number: the posten report A040 in the work archive; ISA from a `hipcc -O3
--offload-arch=gfx906 --save-temps` build of the current `glm_fast.cu`, block sizes from
`ggml-common.h` (`block_iq2_s` 82 B/256, `block_iq3_s` 110 B/256, `block_q6_K` 210 B/256), shapes
`n_embd 4096 / n_ff 2048` per expert, 8 routed of 288 experts.
