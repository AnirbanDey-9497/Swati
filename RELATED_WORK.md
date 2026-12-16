# Related work and positioning

## The one-paragraph answer to "isn't this FLUX / T3 / TileLink?"

Tile-level overlap of a GEMM with its collective is not new. Google's decomposition in XLA (Wang et al., ASPLOS '23), CoCoNet (ASPLOS '22), T3 (ASPLOS '24), fused computation-collective kernels from AMD (Punniyamurthy et al., SC '24), FLUX and TileLink (MLSys '25) all do it. What every one of them still needs is a **per-tile readiness signal**: a flag or semaphore written after the data, which the consumer polls before it reads the tile from memory. Systems that remove runtime signals entirely, such as Groq's TSP fabric, do so with **global time determinism**: a compile-time schedule of every link, with chips kept in lock-step by hardware clock alignment.

Swati takes a third route. On a systolic accelerator, the output-tile order of a GEMM is fixed by the dataflow, so with in-order links **the arrival order on a link implies which tile arrived**. That is order determinism, not time determinism. Readiness needs no flag, no poll, no memory round trip and no global clock, and it tolerates skew and jitter, which the functional tests exercise with up to 10 µs of random link jitter. The tile is reduced on arrival into a small accumulator bank, at a cost of about 1.5% of the array area or less.

## What Swati does **not** claim

- **Overlapping communication with the GEMM.** Prior work does this. Swati inherits it.
- **Being the first barrier-free collective.** It isn't:
  - LL/LL128 and sentinel protocols put the flag inside the data (NCCL; Shen et al. 2026).
  - SiFAR removes barriers with dual buffering and speculation.
  - Groq removes runtime synchronization through scheduling.
- **A large win where flags are already cheap.** In Exp 5, with flag polling and memory staging set to zero, Swati's lead over a fused tile push with flags drops to 1.03–1.12× (1.02× if HBM is also made 4× faster). That residual comes only from the flag bytes. A TPU-style accelerator with hardware DMA semaphores that land in on-chip SRAM sits near that corner.

## Comparison

| Work | Overlap with producer GEMM | How the receiver knows a tile is ready | Needs global timing? | Target hardware | Modelled here as |
|---|---|---|---|---|---|
| NCCL / vLLM oneshot, twoshot | No (kernel boundary) | Barriers + flags in memory | No | GPU | `oneshot`, `twoshot` |
| SiFAR (2026) | No | Dual buffers + speculative validation | No | GPU (+ NVSwitch) | `sifar`, `sifar+switch` |
| LL/LL128, sentinel (NCCL; Shen et al. 2026) | No | Flag packed in every line; poll the data | No | GPU | `ll128-push` |
| Wang et al. (ASPLOS '23), XLA | Yes (decomposed loop) | Collective-permute completion (DMA semaphore) | No | TPU / GPU | `fused-tile-flag` |
| CoCoNet (ASPLOS '22) | Yes (fused kernels) | Flags in memory | No | GPU | `fused-tile-flag` |
| T3 (ASPLOS '24) | Yes, transparent | HW tracker counts stores, then triggers DMA; near-memory reduce at destination | No | GPU + HBM-PIM | `rocc/t3-ring` |
| RoCC (ISCA '26) | Yes, per tile | ROP / memory-side reduce + doorbells | No | GPU | `rocc/t3-ring` |
| Punniyamurthy et al. (SC '24) | Yes (WG-level fusion) | GPU-initiated put + signal | No | GPU | `fused-tile-flag` |
| FLUX (2024) | Yes (fused kernel) | Signal per tile, consumer waits | No | GPU | `fused-tile-flag` |
| TileLink (MLSys '25) / Triton-distributed | Yes (compiled) | Tile-centric signal primitives / barriers | No | GPU | `fused-tile-flag` |
| Pallas TPU collectives | Yes (hand-written) | `recv_sem` DMA semaphore per transfer | No | TPU | `fused-tile-flag` with small poll (Exp 5) |
| CAIS (HPCA '26) | Yes (merging-aware TB coordination) | In-switch merge tables: switch accumulates until all expected requests arrive | No | GPU + NVSwitch (new ISA `ld.cais`/`red.cais`) | closest to `sifar+switch`; needs a switch |
| MTIA 300 (ISCA '26) | Yes (offloaded to 16 message engines) | Work-queue ordering fields (`wqe_sync`, `fence`, `rx_sync`, `sync`) + semaphores between compute and comm; near-memory reduce | No | Meta training ASIC with built-in NICs | `fused-tile-flag`-like (explicit sync, reduce near HBM) |
| TPU v4 (ISCA '23) | via XLA | Remote memory by asynchronous DMA writes only (push), DMA completion semaphores | No | TPU, 3D torus, 6 ICI links × 50 GB/s | platform for the `torus` experiments |
| ACE (ISCA '21) | Offloads collective | Collective engine at endpoint | No | Generic NPU | not modelled (different goal: free compute/memory BW) |
| Groq TSP multiprocessor (ISCA '22) | Yes (static schedule) | Compile-time schedule; no runtime signal | **Yes** (global clock, deskew) | Groq TSP / LPU | not modelled (needs whole-system determinism) |
| Cerebras WSE (data-triggered tasks) | Yes (on-wafer) | Arrival of a wavelet on a colour triggers a task | No | Wafer (PE-level) | closest in spirit; on-wafer, not chip-to-chip TP |
| **Swati** | **Yes, per tile** | **Arrival order on an in-order link + fixed systolic tile order** | **No** | **Systolic-array chips (TPU-like)** | `swati*` |

## Crisp claims for the paper

1. **Mechanism.** Tile identity is implied by arrival order, which works because systolic dataflow fixes the producer's tile order and links deliver in order. This removes the per-tile flag, the poll and the memory round trip, without needing global time determinism (unlike Groq).
2. **Where it matters.** The gain over the strongest prior design (fused tile push with flags) scales with the per-tile cost of observing a flag plus staging through memory. On the platform calibrated to SiFAR and to measured H100 data (0.77 µs flag observe, 307 ns memory staging; the directly measured H100 flag latency is even higher, about 2 µs), that is 2.4–3.5× on the All-Reduce at 8–32 KB. With free polling it is still 1.5–1.7× (the memory round trip remains), and with free polling and memory it is 1.03–1.12× (Exp 5 corners).
3. **End to end.** A decode token is 3–20% faster for Llama-8B and 2–7% for Llama-70B, depending on link and topology (Exp 6). That's the same order as published GPU results: SiFAR 9.1–18.6% throughput; Shen et al. 7–13% inter-token latency.
4. **Cost.** 0.43–1.50% of four 128×128 BF16 arrays at 45 nm. SRAM dominates, and RTL for the adder lane and controller is included (`hw/`).

## What the industrial papers add

- **TPU v4** (ISCA '23):
  - remote memory on TPUs is reached only through asynchronous DMA *writes*, so the push-only model Swati assumes is the native TPU model;
  - each chip has 6 ICI links at 50 GB/s in a 3D torus.
  - On a TPU v4-like 2×2×2 torus at 300 GB/s per chip, Swati is 1.99–2.20× faster than fused push + flags with GPU-calibrated flag costs, and 1.14–1.29× with an *assumed* cheap hardware semaphore (100 ns poll, 20 ns SRAM landing). Both use Llama-8B down_proj at 8–128 KB (`experiments/exp_tpu_v4.py`, `results/tpu_v4_point.csv`). The assumed semaphore cost is a placeholder until it is measured.
- **MTIA 300** (ISCA '26):
  - Meta's production fabric guarantees in-order packet delivery even with packet spraying. This supports Swati's main hardware assumption, in-order links, on a real system.
  - Its collective engine still orders work with explicit sync fields and semaphores and reduces near HBM, which is exactly the overhead Swati removes.
- **TPU 8i** (Google, 2026): announced as cutting inter-chip communication delay by up to 50% with a new low-latency "Boardfly" network for reasoning workloads. This is industry confirmation that small-message chip-to-chip latency is a first-order problem for decode. No collective-hardware details are public.
- **CAIS** (HPCA '26): solves a related problem with *switch* hardware (merge tables in NVSwitch). Swati needs no switch, which matters because TPU-style direct-connect tori have none.
- **NCCLX** (Meta, arXiv 2025): at 100k-GPU scale, exchanging control messages is about half of an 8 MB AllToAll's time; NCCLX removes the per-AllToAll handshake barrier with double buffering, and notes that fusing communication into GEMM kernels (FLUX, xFormers) can reduce GEMM efficiency. The same principle as Swati's two banks, at a much coarser grain. On a systolic array, Swati pushes tiles as they leave the array without changing the GEMM, so the fused baseline here is not charged that GEMM slowdown, which is generous to it.
- **Synchronization tax** (Devraj, Bowen and Singh, arXiv 2026): measures that ranks spend much of their TP communication time waiting for each other on H200 systems; this is the skew Exp 4 models.

## Threats a reviewer will raise, and the answer

- **"TPUs already have hardware semaphores, so polling is cheap."** True. Exp 5 shows the latency gain shrinks to about 1.03–1.5× there, depending on the semaphore cost. The remaining arguments are fewer bytes on the wire (no flag per tile), no landing buffer plus separate add pass, and a simpler software contract. State this upfront.
- **"Groq already does barrier-free."** It does, by making the whole system time-deterministic. Swati needs only order determinism per link, so it works with dynamic arbitration and skew between chips (functional tests with up to 10 µs of jitter).
- **"Calibrated on GPUs."** The calibration was tested out of sample on real H100s (Zaratan) and corrected when it failed at larger payloads; it now fits SiFAR and 20 H100 measurements jointly (19.5% RMS), with an A100 run held out. Exp 5 sweeps every constant over 1–2 orders of magnitude: Swati never falls below 1.22× in any single-parameter sweep.
- **"But your target is TPU-style chips, not GPUs."** Correct, and this is the main open question. The flag cost behind the 1.9–3.5× comes from GPUs (1.96 µs measured on H100). TPU kernels wait on DMA receive semaphores that the arriving bytes increment, which is close in spirit to Swati's arrival counting but per transfer, not per tile: identifying each tile that way needs a semaphore and a DMA per tile, or a wait on the whole buffer. No published number gives that wait cost. So the claim is stated as a break-even: Swati wins by ≥1.5× whenever observing a remote flag costs more than about 200–310 ns (SRAM landing), and the result is ≈1.03–1.5× if it is far cheaper.
- **"Your baselines are models, not the real systems."** Yes. They're calibrated to published measurements, and the fused baseline is built from the *same* code as Swati, so the difference between them is exactly the readiness mechanism.

## References

- S. Wang et al. "Overlap Communication with Dependent Computation via Decomposition in Large Deep Learning Models." ASPLOS 2023.
- A. Jangda et al. "Breaking the Computation and Communication Abstraction Barrier in Distributed ML Workloads" (CoCoNet). ASPLOS 2022.
- S. Pati et al. "T3: Transparent Tracking & Triggering for Fine-grained Overlap of Compute & Collectives." ASPLOS 2024.
- K. Punniyamurthy, K. Hamidouche, B. Beckmann. "Optimizing Distributed ML Communication with Fused Computation-Collective Operations." SC 2024.
- L.-W. Chang et al. "FLUX: Fast Software-based Communication Overlap on GPUs Through Kernel Fusion." arXiv:2406.06858, 2024.
- S. Zheng et al. "TileLink: Generating Efficient Compute-Communication Overlapping Kernels using Tile-Centric Primitives." MLSys 2025.
- S. Rashidi et al. "Enabling Compute-Communication Overlap in Distributed Deep Learning Training Platforms" (ACE). ISCA 2021.
- D. Abts et al. "A Software-defined Tensor Streaming Multiprocessor for Large-scale Machine Learning." ISCA 2022.
- H. Taneja, A. Saxena, A. Revinipati, J. H. Ju, N. C. Crago, M. Qureshi. "SiFAR: Synchronization-Free All-Reduce for Low-Latency LLM Inference." arXiv:2607.08973, 2026.
- S. Shen, A. Korzh, J. Bachan, T. Chen, et al., T. Hoefler. "Every μs Matters: Achieving Near Speed-of-Light Latency in GPU Collectives." arXiv:2607.16100, 2026.
- A. Devraj, L. Bowen, R. Singh. "Understanding the Synchronization Tax in GPU Scale-Up Domains." arXiv:2608.22503, 2026.
- P. Luczynski et al. "Near-Optimal Wafer-Scale Reduce." 2024 (Cerebras WSE).
- JAX Pallas documentation, "Distributed Computing in Pallas for TPUs" (remote DMA with send/recv semaphores).
- Y. Feng, D. Wong, H. Jeon. "RoCC: Harnessing Raster Operations Pipeline for Efficient Tensor Collective Communication." ISCA 2026.
- M. Si, P. Balaji, Y. Chen, C.-H. Chu, A. Gangidi, et al. "Collective Communication for 100k+ GPUs" (NCCLX). arXiv:2510.20171, 2025.
- P. Singhania, S. Singh, L. D. Hough, A. Srivastava, H. Menon, C. F. Jekel, A. Bhatele. "Understanding and Improving Communication Performance in Multi-node LLM Inference" (NVRAR). ACM CAIS 2026; arXiv:2511.09557.
- C. Zhang et al. "Towards Compute-Aware In-Switch Computing for LLMs Tensor-Parallelism on Multi-GPU Systems" (CAIS). HPCA 2026; arXiv:2605.05628.
- MTIA Team (Meta). "MTIA 300: Meta's First Training Chip Featuring Built-in NICs and Collective Offloading Engines." ISCA 2026.
- N. P. Jouppi et al. "TPU v4: An Optically Reconfigurable Supercomputer for Machine Learning with Hardware Support for Embeddings." ISCA 2023.
- Google. "TPU 8i, 8i Max and 8tx" announcement, blog.google, 2026.


## Completion counting in network interfaces

Portals 4 counting events (Barrett et al., SAND2018-12790), RDMA write-with-immediate (IETF RFC 7306; InfiniBand) and MPI's non-overtaking, tag-matched point-to-point messages (MPI 4.1) also avoid polling a flag per message. In each, the receiver still learns where data belongs from metadata carried with the message: a target address or offset, a 4-byte immediate value, or a tag. Swati sends none, because the systolic array fixes which tile the m-th message on an in-order link carries. NVSHMEM put-with-signal is a flag written after the data, which is the fused baseline's mechanism.
