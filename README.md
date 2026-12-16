# Swati: simulator and results (Exp 1–7, torus, ablation, usefulness, energy, hardware)

**Author:** Anirban Dey (adey9497@umd.edu), University of Maryland. CMSC818J course project, Fall 2026 (Prof. Bahar Asgari).
**Paper:** `paper/main.pdf` (source `paper/main.tex`).
**AI use:** large parts of the simulator, scripts and text were produced with an AI assistant (Claude, Anthropic) under the author's direction; the author ran all measurements on UMD's Zaratan cluster.

Swati is a barrier-free tensor-parallel All-Reduce for LLM decode on systolic-array accelerators. Each output tile is pushed to every peer as it leaves the array. Peers identify it from the array's fixed output order and reduce it on arrival into one of two accumulator banks.

**Scope: what the headline numbers depend on.**
- **The main claim is the break-even, not one speedup.** With tiles landing in on-chip memory, Swati beats the strongest baseline (fused tile push + flags) by **≥1.5× whenever observing a flag written by another chip costs more than about 200–310 ns**, and by ≥1.25× above about 93–165 ns (`experiments/exp_ablation.py`). If arriving data is staged through memory, as on GPUs (307 ns fitted), Swati is ≥1.5× faster even when flags are free.
- **The 1.9–3.5× figures are for a GPU-like platform.** The flag cost there comes from GPUs: 768 ns fitted, 1.96 µs measured one way on H100. Synchronization costs on TPU, Trainium or MTIA are not published at this level of detail. TPU kernels wait on DMA semaphores that the arriving data increments ([Pallas docs](https://docs.jax.dev/en/latest/pallas/tpu/distributed.html)), which may be much cheaper. If they cost well under 100 ns, the gain falls to about 1.03–1.5× (Exp 5).
- **Token-time gains are upper bounds.** The token model counts weight and KV-cache streaming plus the All-Reduces, but no other per-layer work (norms, attention kernels, launches). Real gains would be smaller, so they are written as "up to".

**Verify everything with one command:** `python3 tools/verify_all.py` (about 5 minutes; 44 independent checks, see *Verification* below). Positioning against prior work is in `RELATED_WORK.md`.

## Setup

```
pip install scalesim numpy scipy matplotlib     # Python 3.10+
sh tools/patch_scalesim.sh                      # SCALE-Sim 3.0.0 needs a fix for NumPy 2
# hardware cost only: yosys, iverilog, CACTI 7 (github.com/HewlettPackard/cacti, `make`),
# and the Nangate45 library from OpenROAD-flow-scripts (set LIB= and CACTI_DIR=)
```

## Run

| Command | What it does | Output |
|---|---|---|
| `python3 tools/validate_tiles.py` | Checks the tile-timing formula against SCALE-Sim traces | `results/tile_validation.json` |
| `python3 tools/run_calibration.py` | Fits the platform to SiFAR's 8×H200 numbers plus the Zaratan H100 measurements; out-of-sample checks | `results/calibration.txt` |
| `python3 experiments/exp123.py` | Experiments 1–3 | `results/exp1_*`, `exp2_*`, `exp3_*` (PNG + CSV) |
| `python3 tools/smoke.py` | Quick run of every scheme at TP=2/4/8 | stdout |
| `python3 experiments/exp_torus.py` | Experiments on a TPU-style torus + mesh comparison | `results/torus_*`, `mesh_vs_torus.png` |
| `cd hw && ./synth.sh && python3 cost.py` | Hardware cost: synthesis (Yosys, Nangate45) + CACTI | `results/hw_cost.*` |
| `python3 tools/audit_exp123.py` | Consistency and hand-derived checks of Exp 1–3, plus o_proj results | `results/audit_exp123.txt` |
| `python3 experiments/exp5_sensitivity.py` | Exp 5: one-at-a-time sweeps of every calibrated constant, plus 'free sync' corners | `results/exp5_*` |
| `cd experiments && python3 exp6_e2e.py` | Exp 6: end-to-end decode time per token | `results/exp6_*` |
| `python3 tools/run_functional.py` | Functional checks (all three modes, 1 and 2 banks) | `results/functional_check*.txt` |
| `cd hw && python3 test_rtl.py` | RTL vs numerical reference (iverilog) | stdout |
| `python3 experiments/exp4_skew.py` | Exp 4: random skew between chips, p50/p99 latency (about 5 min) | `results/exp4_*` |
| `python3 experiments/exp_ablation.py` | Where the speedup comes from, plus break-even flag cost | `results/ablation*`, `break_even.csv` |
| `cd experiments && python3 exp_usefulness.py` | More models, TP 1–16, iso-latency batch, reasoning-response time | `results/useful_*` |
| `python3 experiments/exp_energy.py` | Data movement and energy per All-Reduce | `results/energy*` |
| `cd hw && python3 test_ctrl.py` | Controller RTL vs reference model, cycle by cycle | stdout |
| `zaratan/` | Real-GPU measurements on H100 (done) and A100 (queued): setup, free preflight check, one job per node. See `zaratan/README_ZARATAN.md` | `zaratan/results/` |
| `python3 tools/compare_zaratan.py zaratan/results` | Measured vs predicted for every Zaratan result | stdout |
| `python3 experiments/exp_tpu_v4.py` | TPU v4-like design point (2×2×2 torus, 6×50 GB/s), GPU-calibrated vs assumed cheap semaphore | `results/tpu_v4_point.csv` |
| `python3 paper/build_assets.py` then `cd paper && latexmk -pdf main.tex` | The paper: regenerates `paper/numbers.tex` and `paper/figs/*.pdf` from the results, then builds `paper/main.pdf` | `paper/` |
| `python3 tools/verify_all.py` | Runs all of the above checks plus independent recomputation | stdout |

## Code map

| File | Role |
|---|---|
| `swati/workloads.py` | Row-parallel decode GEMMs (o_proj, down_proj) of Llama-3.1-8B/70B |
| `swati/tiles.py` | When each output tile is final, in SCALE-Sim order |
| `swati/platform.py` | Shared link, memory, sync and ALU parameters: `CALIBRATED` (main), `LOW_BW` (stress case), `SIFAR_ONLY` (old fit, for reference) |
| `swati/des.py` | Discrete-event core. Per-chip egress/ingress ports; links deliver in order |
| `swati/schemes.py` | All schemes (table below) |
| `swati/des.py` (`TorusNet`) | TPU-style torus: 6 ICI ports per chip sharing its bandwidth, dimension-order multi-hop routing, in-order links |
| `hw/fp.v`, `hw/ctrl.v` | Verilog: FP32 adder lane, BF16 MAC (array reference), Swati controller |
| `swati/calibrate.py` | Least-squares fits: SiFAR-only, and joint SiFAR + Zaratan H100 |
| `swati/functional.py` | Data-carrying correctness checks for direct, two-hop and dimension-wise Swati |
| `tools/scalesim_tiles.py` | Runs SCALE-Sim and extracts per-tile final-write cycles |

### Schemes compared

| Scheme | Represents | Key costs modelled |
|---|---|---|
| Oneshot | vLLM / TensorRT-LLM custom all-reduce | Stage, top barrier, pull (N−1)·K, bottom barrier |
| Twoshot | TensorRT-LLM twoshot | Stage, top barrier, reduce-scatter pull, flag, all-gather pull, bottom barrier |
| SiFAR-style | SiFAR (Taneja et al., arXiv 2026), point-to-point | Dual buffering, speculative pull with validation and retry |
| SiFAR + in-switch | SiFAR with NVLS (reference only; needs a switch) | Redundant pull through the switch |
| Recursive doubling | MPI / NVRAR | log₂N pairwise rounds with flags; dual-buffered |
| Flag-in-data push | NCCL LL128 / Lamport all-reduce | Push into peers with a flag in every 128 B line (120 B data); no barriers; dual-buffered |
| RoCC/T3-style ring | RoCC (ISCA '26), T3 (ASPLOS '24) | Per-tile ring, 2(N−1) steps, memory access and dependency wait per step |
| **Fused tile push + flags** | FLUX, TileLink, Wang et al. (ASPLOS '23), Punniyamurthy et al. (SC '24), Pallas TPU | *Same code and dataflow as Swati* (direct, two-hop, or dimension-wise on a torus; oracle picks the fastest), overlapped with the GEMM. Each tile carries a 64 B flag; the receiver polls it and reads the tile from memory before adding. The only difference from Swati is how readiness is established. |
| **Swati direct** | This work | Each tile pushed to all N−1 peers, reduced on arrival; 2 banks |
| **Swati two-hop** | This work | Per-tile reduce-scatter to an owner (k mod N) + all-gather; owners forward in tile order |
| **Swati dimension-wise** | This work (torus-native) | Per tile, combine with the X neighbour, then Y, then Z; log2(N) neighbour hops; 1 bank + small receive buffer |
| **Swati hybrid** | This work | Mesh: picks direct or two-hop from a closed-form latency estimate. Torus: picks direct, two-hop or dimension-wise from an offline-profiled table |
| Ideal | Lower bound | One hop of the last tile, no sync or memory |

All baselines start after the GEMM ends (kernel boundary), except the RoCC/T3-style ring and the fused tile push, which, like Swati, work per tile during the GEMM. The fused tile push is the strongest baseline almost everywhere; it was added after Milestone 2 and lowered every headline speedup. Several baselines get dual buffering for free, which is generous to them.

## Method

**Tile order and timing (SCALE-Sim).**
- A weight-stationary 128×128 array emits C-wide output tiles in a fixed order.
- Tile *k* is final at cycle (k+1)·F·(2R+C+M−2) − 1, where F = ⌈K/R⌉.
- This matches SCALE-Sim exactly on 4 shapes, including a real Llama shape (`results/tile_validation.json`).
- SCALE-Sim's weight-stationary model reloads weights every fold, so the Llama-3.1-8B down_proj at TP=8 would take 114 µs on one array (29 µs on four), against 5.2 µs to stream its weights from HBM. We therefore keep SCALE-Sim's order and wave structure, but scale the GEMM duration to a memory-bound roofline: weight bytes ÷ HBM bandwidth.
- The chip model is 4 arrays at 1.5 GHz with 2.8 TB/s HBM.

**Calibration (two steps, `results/calibration.txt`).**
- **Step 1, SiFAR only (original):** 5 parameters fitted to 8 published SiFAR measurements on 8×H200 (oneshot/twoshot totals, barrier and data-transfer time), 7.2% RMS. All 8 targets are at one payload size (8 KB), so this fit **could not separate fixed latency from per-byte cost**. It settled on 15.4 GB/s, which turned out to be the copy rate of a *single thread block*.
- **What exposed it:** the Zaratan H100 run (below). At 8–16 KB the old fit was within −26% to +21% of the real measurements, but at 32–128 KB it was off by up to **+347%**, because real collective kernels move data at 90–290 GB/s using many thread blocks.
- **Step 2, joint fit (used everywhere):** the same 5 parameters fitted to SiFAR's 8 numbers **plus** 20 Zaratan H100 measurements (one-shot and two-shot, TP=2/4, 8–128 KB) **plus** the measured H100 one-way flag latency. 29 targets, **19.5% RMS**; all 20 H100 points within ±22%.
- **Fitted values:** 371 ns link latency, 307 ns memory staging, **105.8 GB/s** bandwidth, 768 ns to observe a flag, 10 ns per-peer flag cost.
- **Why 106 GB/s, not NVLink's peak:** it is an *effective* rate for 8–128 KB messages, where launch, synchronization and few active thread blocks keep collective kernels far from peak. It is fitted to what these kernels actually achieved (90–290 GB/s algorithm bandwidth at 32–128 KB), not a link specification.
- **Target count:** 29 = 8 SiFAR numbers + 20 H100 All-Reduce points + 1 measured H100 flag latency.
- **Every scheme uses the same parameters, Swati included.**
- **Second platform in every experiment:** a **low-bandwidth stress case at 20.1 GB/s**, the single-block copy rate measured on H100, to show results when bandwidth is scarce.

**Out-of-sample checks.** SiFAR's own in-switch latencies (never fitted): model 2.41 / 2.60 / 2.94 µs vs measured 2.36 / 2.39 / 2.44 µs at TP=2/4/8 (+2% to +21%; the SiFAR-only fit was −11% to −30%). The A100 run is held out of every fit as a second out-of-sample test.

**Metric.** Exposed latency is the time from the last chip finishing its GEMM to every chip holding the reduced output. Memory-based schemes start at the end of the GEMM (kernel boundary). Per-tile schemes (RoCC-style ring, Swati) start each tile as soon as it is final.

## Results

**Correctness** (`tools/run_functional.py` → `results/functional_check*.txt`):
- Runs carry real values through up to 327,680 tiles per configuration (20 seeds). Receivers infer (round, tile) only from per-link arrival order, under random start skew and up to 10 µs of per-message link jitter.
- 0 wrong sums and 0 order errors in every mode and configuration.
- **Direct Swati needs two banks.** With one bank, 56 (N=4) and 25 (N=8) tiles overflowed under 10 µs link jitter and their rounds never completed. With two banks there were no overflows. Proof sketch: chip i can start round r+2 only after holding every chip's round-(r+1) contribution, and chip j starts round r+1 only after finishing round r, so the bank that round r+2 writes is always free.
- **Two-hop Swati works with one bank** at the owners. A chip can only contribute to round r+1's tile k after receiving round r's finished tile k from its owner, and the owner frees the slot before forwarding.

**Exp 1: latency breakdown, TP=8, Llama-3.1-8B down_proj** (exposed µs; hybrid's pick in bold):

| Payload | Platform | Best baseline | Swati direct | Swati two-hop | Ideal |
|---|---|---|---|---|---|
| 8 KB | calibrated (106 GB/s) | 1.53 (fused tile push + flags) | **0.44** | 0.78 | 0.37 |
| 16 KB | calibrated | 1.60 (fused tile push + flags) | **0.51** | 0.82 | 0.38 |
| 32 KB | calibrated | 1.74 (fused tile push + flags) | **0.64** | 0.90 | 0.38 |
| 8 KB | low bandwidth (20 GB/s) | 1.89 (fused tile push + flags) | **0.73** | 0.95 | 0.38 |
| 16 KB | low bandwidth | 3.28 (fused tile push + flags) | 1.49 | **1.20** | 0.40 |
| 32 KB | low bandwidth | 3.76 (fused tile push + flags) | 7.20 | **1.56** | 0.42 |

The next-best baseline is the LL128 flag-in-data push on the calibrated platform (2.09–4.00 µs).

**Exp 2: TP scaling (batch 1).**
- The hybrid stays at 0.38–0.44 µs from TP=2 to TP=8 on the calibrated platform (0.42–0.73 µs at 20 GB/s), close to the ideal bound, while the baselines grow with TP.
- Traffic per chip is (N−1)·K for direct and about 1.75·K for two-hop at TP=8.

**Exp 3: batch sweep, TP=8** (hybrid speedup over the best baseline; the fused tile push is the best baseline in all 24 cases):
- **Calibrated (106 GB/s):** 2.7–3.5× at batch 1–4, 1.9–2.4× at batch 16.
- **Low bandwidth (20 GB/s):** 2.0–2.7× at batch 1–4, 1.15–1.4× at batch 16. It never drops below 1.
- **Direct push alone** loses at 16 KB and above when bandwidth is scarce; two-hop removes that loss.
- **The hybrid rule** picks the faster mode in 263 of 288 mesh configurations (6 link rates × 2 models × 2 layers × TP 2/4/8 × batch 1/4/16/64, grid in `tools/verify_all.py`); when it misses, the cost is at most 5.9%.

**o_proj check** (`results/audit_exp123.txt`). Exp 1–3 use down_proj. The other all-reduce in each layer follows o_proj, whose GEMM is much shorter (1.5 µs vs 5.2 µs at TP=8), leaving less time to hide traffic. The hybrid still wins everywhere:
- Calibrated: 3.5× at 8 KB, 2.7× at 32 KB, 2.0× at 128 KB.
- Low bandwidth: 3.3× at 8 KB, 1.7× at 32 KB, 1.11× at 128 KB.

**Takeaway.**
- Swati removes synchronization and memory costs entirely.
- Direct mode gets within 0.07–0.26 µs of the ideal bound when the link isn't saturated.
- Two-hop keeps that advantage when bandwidth is scarce, by cutting traffic from (N−1)× to about 1.75× while still using only 2 hops (a ring needs 14).
- **Against the strongest baseline** (fused tile push + flags, the FLUX/TileLink design point), Swati's whole advantage is the per-tile flag poll plus memory read, about 1.1 µs per hop at calibrated values. Exp 5 shows what happens as that cost shrinks.

## Torus results (`experiments/exp_torus.py`)

**Model.**
- 2×1×1, 2×2×1 and 2×2×2 tori with 6 ICI ports per chip sharing the chip's link bandwidth. Each neighbour gets 2 ports in a size-2 dimension; dimensions of size 1 leave their ports idle, as in sub-rack TPU slices.
- Dimension-order routing, each hop costing the calibrated link latency.
- **Baselines use their natural torus mappings:** the ring follows a Gray-code Hamiltonian cycle of one-hop neighbours, and recursive-doubling partners are torus neighbours. Everything else is routed multi-hop.

**Correctness** (`results/functional_check_dim.txt`): dimension-wise Swati has 0 wrong sums and 0 order errors over up to 327,680 tiles. One accumulator bank suffices, because a chip produces round r+1 only after finishing round r; early partner messages wait in a receive buffer (peak 21 tiles in the stress tests; the hardware cost provisions 32).

**Results** (TP=8, both Llama models, o_proj and down_proj, batch 1–16):

| Platform | Hybrid speedup over best baseline (torus) | Same on full mesh |
|---|---|---|
| calibrated (106 GB/s) | **1.59–3.51×** | 1.87–3.49× |
| low bandwidth (20 GB/s) | **1.05–3.46×** | 1.08–4.07× |

- Dimension-wise is chosen in 40 of 48 torus configurations; two-hop takes over at large batches on slow links.
- At 8 KB on the calibrated platform, Swati takes 1.16 µs against a torus ideal of 1.14 µs (three hops across the cube).
- The fused tile push (with flags) is the best baseline in 95 of 96 torus/mesh configurations.

## Hardware cost (`hw/`, `results/hw_cost.txt`)

**Method.**
- **RTL:** an FP32 adder lane, a BF16 MAC (the array's processing element), and the Swati controller (per-link arrival counters, per-slot contribution counters, bank and forward pointers).
- **Verification** (`hw/test_rtl.py`): simulated against numpy with iverilog. 2,000 random FP32 adds all within 1 ulp (worst exactly 1 ulp, from truncation); 2,000 BF16 multiplies all exact. The controller (`hw/test_ctrl.py`) is checked cycle by cycle against a reference model: N = 2/4/8, 15 random runs, 6 rounds of 64 tiles, including 3,488 cycles in which a peer tile and the local tile arrive together (151 of them for the same slot). Re-injecting the original bug (a slot completing at N−1 contributions) makes the test report 8,905 mismatches (`python3 hw/test_ctrl.py --mutant`, also run by `verify_all`).
- **Bug found by this test pass:** the first controller counted only the N−1 *peer* contributions, so a slot could complete before the chip's own tile was added whenever the local tile left the array after its peers' tiles arrived (skew). The Python simulator was always correct; the RTL now counts the local tile too and handles both arriving in one cycle. Controller area grew from 6,009 to 7,757 µm².
- **Synthesis:** Yosys on the open Nangate45 library.
- **SRAM:** CACTI 7 at 45 nm, FP32 accumulators sized for a 32 KB BF16 payload at TP=8, split into 4 sub-banks with 512-bit ports (64 lanes per cycle; access 0.51 ns, within a 1.5 GHz cycle).

| Mode | SRAM | Total area (45 nm) | % of four 128×128 BF16 arrays |
|---|---|---|---|
| Direct (2 banks) | 128 KB | 1.25 mm² | 1.03% |
| Two-hop (1 bank of owned tiles) | 8 KB | 0.52 mm² | 0.43% |
| Dimension-wise (1 bank + 32-tile receive buffer) | 96 KB | 1.43 mm² | 1.18% |
| Hybrid on torus (all three modes) | 160 KB | 1.82 mm² | 1.50% (1.498%) |

- The 64 adder lanes plus control logic are 0.09 mm². SRAM dominates the cost.
- If accumulators reuse an existing on-chip activation buffer, the added cost is about 0.07% of the arrays.
- **Caveats:** the floating-point units are simplified (normal numbers only, round toward zero), and the array reference uses the same simplification, so the ratio is like-for-like. Absolute areas are at 45 nm (Nangate45, CACTI). At a modern node they would be several times smaller; the percentage of the arrays is the meaningful number, since both sides scale.

## Exp 4: skew between chips and tail latency (`experiments/exp4_skew.py`)

Each trial delays each chip's whole GEMM by a random amount: uniform in [0, S], or a single straggler late by S, with S = 0–5 µs. There are 400 trials per setting, giving p50 and p99 of the latency after the slowest chip's GEMM (Llama-3.1-8B down_proj, TP=8, 8 and 32 KB, calibrated and low-bandwidth platforms).

- **Swati's p99 is below every baseline's p99 at every skew level** (40 settings), at **2.3–3.5×** the best baseline's p99.
- Skew raises every scheme's idle time per chip (chips wait for the slowest one). Swati can't remove that, but its median idle time stays 0.95–2.2 µs lower at every skew level.
- **SiFAR is the scheme hurt by skew:** its speculative pull fails when peers aren't ready, and the re-pull doubles traffic on the late chip's link. At 8 KB its p99 rises from 2.73 µs without skew to 5.5–5.6 µs under uniform skew on the calibrated platform, and from 5.06 µs to 11.6–12.4 µs at 20 GB/s. This is SiFAR's documented assumption (chips in near-lockstep). The model is the generous version: one retry, then fall back to waiting for flags. An earlier version retried blindly, a strawman that a check pass caught and fixed.

## Ablation and break-even (`experiments/exp_ablation.py`)

Swati's ingredients added one at a time, all with the same per-tile push code (Llama-3.1-8B down_proj, TP=8):

| Step | 106 GB/s, 8 KB | 106 GB/s, 32 KB | 20 GB/s, 8 KB | 20 GB/s, 32 KB |
|---|---|---|---|---|
| A: post-GEMM push + flags | 2.12 µs | 3.32 | 3.55 | 5.11 |
| B: + overlap with the GEMM (= fused baseline) | 1.53 | 1.74 | 1.89 | 3.76 |
| C: + no flag poll | 0.76 | 0.97 | 1.12 | 2.33 |
| D: + no memory round trip | 0.46 | 0.66 | 0.82 | 1.61 |
| E: + no flag bytes (= Swati) | 0.44 | 0.64 | 0.73 | 1.56 |

Overlap gives 1.4–1.9×, removing the flag poll 1.6–2.0× (overlap and poll removal are each the largest single step in two of the four cases), removing the memory round trip 1.4–1.7×, and dropping flag bytes 1.03–1.12×. **Together, the three steps only Swati takes (C–E) give 2.4–3.5× on top of overlap.**

**Break-even** (`results/break_even.csv`):
- With the calibrated 307 ns memory staging, Swati beats fused push + flags by **at least 1.5× even if observing a flag were free**: the memory round trip alone costs that much.
- With tiles landing in SRAM (no memory staging), Swati wins by **at least 1.25× whenever observing a flag takes more than about 93–165 ns**, and by at least 1.5× above about 203–310 ns.
- **Measured on H100: about 1.96 µs** one-way (Zaratan). The threshold axis is the time to *observe* a flag after it lands, so the comparable H100 value is the one-way time minus the 371 ns link latency, about 1.58 µs: still far to the right of both thresholds.

## What it buys (`experiments/exp_usefulness.py`, `results/useful_summary.txt`)

- **By model size** (TP=8, batch 1, context 4K): token latency drops 21% / 16% / 8.8% / 2.7% / 0.8% for Llama 1B / 3B / 8B / 70B / 405B on the calibrated platform, and 27% / 23% / 13% / 4.1% / 0.8% at 20 GB/s. The gain tracks the All-Reduce's share of token time; it matters for small and mid-size models and is negligible for 405B.
- **More chips help more with Swati:** the 8B gain grows from 2% at TP=2 to 16–24% at TP=16. Adding chips makes All-Reduce a larger share of each token, so Swati makes high TP degrees more worthwhile.
- **Same latency, more users:** at the per-token latency the baseline reaches with batch 4/8/16/32, Swati serves batch 7/11/20/35, **1.1–1.8× more requests** (8B, TP=8, calibrated).
- **Reasoning response** (10,000 tokens, batch 1): 0.7–1.1 s saved for 8B (9–12%), 1.8–2.7 s for 70B.

## Energy and data movement (`experiments/exp_energy.py`)

Both designs run in the same mode, so the only differences are the 64 B flag per tile and the landing buffer.
- Flags add 25% to wire bytes at 8 KB (a 64 B flag per 256 B tile) and 6% at 32 KB.
- Energy saving per All-Reduce with link energy 2–10 pJ/bit: **8–24%** if the baseline lands tiles in SRAM, **46–81%** if it lands them in HBM. The accumulator update is counted at FP32 width (the accumulators are FP32) in both designs.
- SRAM energy comes from CACTI 45 nm (0.083 / 0.150 pJ/bit read / write); HBM (3.9 pJ/bit) and link energy are **assumed** and labelled as such.
- Energy is the argument that survives on TPU-like chips with cheap semaphores, where the latency gain is small.

## Exp 5: sensitivity (`experiments/exp5_sensitivity.py`)

One constant is changed at a time, with the others at the calibrated platform or the low-bandwidth case (Llama-3.1-8B down_proj, TP=8, 8 and 32 KB). Ranges swept: link bandwidth 5–800 GB/s, link latency 25–3200 ns, flag poll 0–3200 ns, memory staging 0–1200 ns, flag cost per peer 0–400 ns, HBM bandwidth 0.7–22 TB/s.

- **Swati never loses in any single-parameter sweep.** The minimum is 1.22× (5 GB/s links, 32 KB).
- **It shrinks toward 1 in four regimes:**
  - very slow links with large payloads, where both designs become bandwidth-bound (1.22× at 5 GB/s);
  - very long link latency, where one hop dominates both (1.3× at 3.2 µs);
  - very fast HBM on slow links, where the GEMM is too short to hide traffic (1.5×);
  - **cheap flags and cheap memory staging together**, the decisive one.
- **Corners with free synchronization** (`results/exp5_corners.csv`), speedup over fused tile push + flags:

| Corner | calibrated (106 GB/s) | low bandwidth (20 GB/s) |
|---|---|---|
| As calibrated | 2.7–3.5× | 2.4–2.6× |
| Polling and flags free | 1.50–1.74× | 1.50–1.54× |
| Polling, flags and memory free | 1.03–1.04× | 1.03–1.12× |

**Where the advantage disappears:** with free polling, free memory staging and zero-byte flags, the fused baseline and Swati are identical (checked exactly in `tools/verify_all.py`). So Swati's latency gain is precisely the cost of establishing readiness. On H100 that cost is large (flag observe about 2 µs measured, memory staging 307 ns fitted). On a TPU-class chip with hardware DMA semaphores landing in SRAM, it could be small (about 1.03–1.5×, depending on the semaphore cost).

## Exp 6: end-to-end time per token (`experiments/exp6_e2e.py`)

**Model.** Per layer and per chip, the time is the TP-sharded weights (QKV, O, gate/up, down) plus the KV cache streamed from HBM, plus the two exposed All-Reduces from the simulator. The LM head is added once per token. The best baseline is chosen per All-Reduce. Parameter counts reproduce the published 8.03 B and 70.55 B. Without non-GEMM overhead this is an upper bound on the gain; a 2 µs per-layer overhead variant is included in the CSV.

| | Mesh, calibrated | Mesh, 20 GB/s | Torus, calibrated | Torus, 20 GB/s |
|---|---|---|---|---|
| Llama-3.1-8B | 7.1–12.4% | 3.6–12.9% | 8.2–16.2% | 3.2–19.5% |
| Llama-3.1-70B | 2.5–3.9% | 2.9–5.3% | 2.8–7.0% | 2.3–7.0% |

(Token-latency reduction, batch 1/4/16, context 1K/8K; ranges include the variant with 2 µs of other per-layer work, which gives the lower ends.) A 1.9–3.5× faster All-Reduce becomes **up to** a 3–20% faster token for Llama-8B (upper bound: no other per-layer work is modelled). The 8B numbers are the same order as published GPU results (SiFAR: 9.1–18.6% throughput; Shen et al. 2026: 7–13% inter-token latency).

## Real-hardware validation on Zaratan (`zaratan/`, `zaratan/results/`)

Measured on one 4×H100 SXM node (NV6 NVLink between every GPU pair), 223 s, about 36 SU. The A100 node run is queued and is held out of every fit.

| What was measured | Result | What it means |
|---|---|---|
| One-shot / two-shot All-Reduce, TP=2/4, 8–128 KB (3 repeats; spread under 3%) | 4.2–7.8 µs | The SiFAR-only calibration predicted 8–16 KB within −26% to +21% out of sample, but missed 32–128 KB by up to +347%. Now part of the joint fit (all within ±22%) |
| One-way GPU-to-GPU flag latency | **1.94–1.97 µs** on NVLink, 1.93 µs on the same GPU | The cost Swati removes is about 1.7× the model's one-way flag time (1.14 µs = 371 ns link + 768 ns poll; the joint fit misses this target by −42%, which is conservative for Swati). It comes from memory ordering and polling, not the NVLink wire |
| Flag latency while the GPUs run large matrix multiplies | 2.13 µs (+9%) | Polling while computing, as fused kernels do, costs a little more |
| Size sweep, 0–64 KB plus flag, one thread block | 20.1 GB/s copy rate | Explains the old calibration: SiFAR's 8 KB-only numbers had fitted a single-block copy rate; real collectives use many blocks |
| NCCL All-Reduce (context only) | 17–21 µs without CUDA graphs | NCCL is slower inside CUDA graphs here (52–72 µs), an NCCL-specific effect; it isn't compared with the model |

**What this does not test:** Swati's mechanism. GPUs aren't systolic arrays, and NVLink doesn't guarantee ordered writes. The run validates the baselines and the cost Swati removes.

## Verification (`tools/verify_all.py`)

One command reruns every check, each derived independently of the experiment code:

1. The 8 calibration targets and 3 out-of-sample SiFAR numbers equal the values quoted in the SiFAR paper text; the joint re-fit (SiFAR + Zaratan H100) reproduces the constants, and the model is within 25% of all 20 measured H100 points.
2. The tile schedule matches SCALE-Sim on 4 shapes.
3. The Exp 1–3 audit: hand formulas, breakdown sums, traffic per chip, ideal bound, determinism, monotonicity, and the fused-baseline identity checks.
4. Functional checks in all modes: no wrong sums or order errors, 2 banks sufficient, 1 bank insufficient for direct mode.
5. The RTL against numpy.
6. Random rows of `exp3_batch_sweep.csv` and `torus_batch_sweep.csv` recomputed from scratch.
7. The hybrid-rule claim.
8. Torus geometry: diameter, neighbours, a Hamiltonian ring, bytes per chip.
9. Exp 5 consistency with Exp 3, monotonicity in poll time, and exact disappearance with free flags.
10. Exp 6 parameter counts and a hand-computed token time.
11. Hardware-cost table arithmetic and buffer sizing.

Checks 12–16 cover the skew experiment, the ablation identities (step B equals the fused baseline, step E equals Swati, and steps never get slower), break-even ordering, 1B/3B/405B parameter counts, monotone usefulness trends, and the energy comparison running both designs in the same mode, the TPU v4-like design point, and a full rebuild of the paper's numbers and figures (`paper/build_assets.py`, whose asserts tie every quoted number to the result files). Check 5 also runs the controller RTL test and its mutation test (the original local-tile bug, re-injected, must be caught).

**Found by the real-hardware run:**
- The SiFAR-only calibration's bandwidth (15.4 GB/s) was 7× too low, because SiFAR's targets are all one payload size. Recalibrated jointly with the H100 data; every experiment rerun. The old 15 GB/s scenario, which produced the weakest results (down to 1.07×), turned out to be unrealistic.

**Errors the second pass found and fixed:**
- A controller RTL bug: the local tile wasn't counted, so a slot could complete early under skew.
- A strawman SiFAR model under skew: unbounded blind retries.
- An unfair first energy comparison that mixed modes (it claimed 80% savings; the same-mode comparison gives 8–24% with SRAM landing).
- An energy model that charged the accumulator update at BF16 width although the accumulators are FP32; fixed (SRAM-landing saving 8–26% → 8–24%).
- A coarse iso-latency grid that hid the gain.

**Errors the first pass found and fixed:**
- The hybrid-rule claim (274/288 → measured 252/288, worst miss 5.4%).
- A stale functional-check table that showed one bank was enough for direct mode.
- An undersized dimension-wise receive buffer (16 → 32 tiles; 17 observed then, 21 after recalibration).
- Missing scripts for the functional checks and the RTL test.
- Every speedup claim made before the fused-tile-flag baseline existed.

## Assumptions and limitations

- Mesh experiments: each TP group is a full mesh with one egress and one ingress port per chip. Torus experiments: 6 ICI ports per chip, store-and-forward per hop. TP=16 and larger tori are not evaluated.
- Calibration uses GPU measurements (SiFAR's 8×H200 with NVSwitch, and 4×H100 with direct NVLink on Zaratan), because no systolic-accelerator measurements of small All-Reduces are public. SiFAR's 8-GPU numbers fit less well than the H100 ones (different topology).
- Barrier and flag costs are measured or fitted on GPUs. Real accelerators with hardware semaphores may synchronize faster; Exp 5 quantifies how much that narrows Swati's lead (to about 1.03–1.5×).
- In the RoCC/T3-style ring, each step carries a 64 B doorbell header. With 32 B chunks at 8 KB, headers dominate the bytes sent.
- The hybrid rule is a closed-form estimate. A hardware version needs the payload size, N, link rate and latency, and the GEMM shape, all of which are known before the layer runs.
- Tile timing is tile-granular. Elements within a tile drain over M+C−2 cycles, which is ignored.
- Swati's breakdown is all "transfer", which includes link queueing.
- Exp 6 ignores non-GEMM work and any HBM bandwidth Swati's traffic might take from the weight stream (<0.1% of weight bytes), so its gains are upper bounds.

## Status and future work

Done: all experiments (Exp 1–7, torus, skew, ablation, break-even, energy), the Zaratan H100 run, joint recalibration, controller RTL simulation and synthesis, and full verification (`tools/verify_all.py`).

Not done:
- An A100 run, as a second out-of-sample calibration check (`python3 tools/run_calibration.py` prints it once `zaratan/results/A100` exists).
- A measurement of semaphore-wait latency on a TPU-class chip, to place on the break-even scale. The 100 ns used in `experiments/exp_tpu_v4.py` is assumed.
