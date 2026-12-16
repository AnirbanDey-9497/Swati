# Swati: project history, decisions and dead ends

This file records how the project developed: what was tried, what went wrong,
how each problem was found and who decided what. It was written on
2026-11-27 from the project files, the dated Zaratan results and the working
conversation.

Version control starts on 2026-11-27 (see the git log). Earlier work was not
under version control, so this file is the record for that period. Dated
cluster evidence is in `zaratan/evidence/` after running
`zaratan/collect_evidence.sh` on the login node.

How the work was split (also stated in the paper's disclosure): the author
proposed the project, chose the evaluation plan, ran every Zaratan
measurement and made the decisions listed below. An AI assistant (Claude,
Anthropic) wrote most of the simulator, analysis and verification code and
drafted much of the text under the author's direction.

---

## 1. Timeline

| Date | Event |
|---|---|
| 2026-10-12 | Step 1 topic exploration submitted: compute–communication overlap on systolic-array accelerators. |
| 2026-11-06 | Proposal submitted after the literature review (SiFAR, T3, RoCC, CAIS, MTIA 300, Groq TSP): narrowed to small, latency-bound decode All-Reduces, using the systolic array's fixed output order. |
| 2026-11-16 | RoCC presented in class as the literature-review talk. |
| by 2026-11-20 (Milestone 1) | Simulator and baselines built; first calibration fitted only to SiFAR's eight published 8xH200 numbers (all at 8 KB). |
| by 2026-11-25 | H100 measurements on Zaratan (4xH100, NVLink): flag ping-pong and PyTorch one-/two-shot All-Reduce at 8-128 KB. |
| 2026-11-25 | H100 results received (`zaratan/results/H100/`, file time 01:47). Used as an out-of-sample test, they show the SiFAR-only model over-predicts 32-128 KB latency by up to +347%. |
| 2026-11-25 | Joint recalibration on SiFAR + 20 H100 timings + the measured flag latency (29 targets, 19.5% RMS, every H100 point within +/-22%). |
| by 2026-11-25 | A100 job 24258506 submitted as a held-out test (never used in fitting). Scheduler estimate: Nov 26 03:00, later Nov 28 10:58. |
| by 2026-11-26 | Evaluation audit requested by the author ("wrong code, wrong baselines, wrong calculations"); corrections listed in section 3. |
| by 2026-11-26 | Paper restructured to the course rubric (5 pages, required sections, a takeaway after each result). |
| 2026-11-26 | Moved to the official IEEE CAL LaTeX template supplied by the author. |
| 2026-11-27 | RoCC (ISCA'26) read in full at the author's request; the RoCC-style baseline was checked for fairness (section 3). |
| 2026-11-27 | Related work extended with completion counting (Portals 4, RDMA write-with-immediate, MPI). |
| 2026-11-27 | 2-GPU A100 fallback job script prepared because the 4-GPU job was still queued. |
| 2026-11-30 | Independent code review; the "ideal" bound was corrected to include the bandwidth floor (section 3, item 13). |
| 2026-12-02 | Paper edits: iWarp added to related work, exactly-once delivery stated, citation fixes. |
| 2026-12-07 | Class presentation (22 slides). |
| after 2026-12-07 | Paper revised for the instructor's and peers' presentation feedback: why prior designs pay the per-tile cost, per-tile granularity, GPU vs TPU positioning, and the causal ablation. Mode-selection equations restored. |
| 2026-12-14 | Final readability edit of the paper, figure captions state each figure's point, code and data link added. The A100 held-out run did not complete before submission. |

---

## 2. Decisions

| Decision | Who | Why |
|---|---|---|
| Measure on real GPUs instead of trusting published numbers alone | Author (ran the measurements) | A model fitted to one paper's data needed checking on hardware we could run. |
| Run each Zaratan job once, with fail-fast checks, to conserve the course allocation | Author | Shared class allocation; total use so far about 36 SU. |
| Treat the H100 data first as an out-of-sample test, then refit | Author; the refit was proposed by the AI | The test failed above 32 KB, which showed a single payload size cannot separate latency from bandwidth. |
| Keep the A100 run out of every fit | Author and AI | So it remains an honest held-out test. |
| Compare against the strongest baseline (fused tile push with flags) built from Swati's own code | Proposed by the AI, accepted by the author | Makes the readiness mechanism the only difference. |
| Ask for a full audit of the evaluation before submission | Author | Led to the corrections in section 3. |
| Reject a suggested per-slot counter initialised to 1 for the local tile | Author, on the AI's analysis | It would have reintroduced the controller bug in section 3. |
| Keep the "Takeaway" line after each result despite reviewer suggestions to drop it | Author | Required by the course rubric. |
| Use the IEEE CAL template, keep the affiliation under the name, no drop cap, keep "we" | Author | Presentation choices. |
| Put the Swati engine diagram in the paper | Author | Judged it to make the architecture clearest; the AI corrected two details in it. |
| Check the RoCC baseline against the RoCC paper | Author (asked); test designed by the AI | A reviewer who knows RoCC would check it. |

---

## 3. Dead ends and corrections

1. **The first calibration was wrong by up to 7x in bandwidth.** All eight SiFAR targets were at 8 KB, so the fit could trade latency against bandwidth freely. The H100 run at 8-128 KB exposed it (+347% at 128 KB). Fixed by the joint fit. *Found by the author's measurements.*
2. **The model's flag time is 42% below the measurement** (1.14 us modelled vs 1.96 us measured one-way). Kept, because it makes the model conservative for Swati, and stated in the paper.
3. **A controller bug: a slot could complete before the chip's own tile was counted.** Found by the cycle-by-cycle controller test. The test now re-injects the bug and must report mismatches (8,905), so it cannot silently pass.
4. **One accumulator bank is not enough under link jitter.** Functional runs overflowed a single bank; two banks are enough, and the paper gives the causal-ordering argument.
5. **The dimension-wise receive buffer size is empirical.** Stress tests peaked at 21 tiles; 32 are provisioned. The paper says this is not a proven bound.
6. **Mode selection is not perfect.** It picks the faster mode in 263 of 288 mesh cases (worst loss 5.9%) and lost 6.0% in one case outside that grid. Reported, not hidden.
7. **The energy model counted the accumulator at BF16 width.** Corrected to FP32 during the evaluation audit; energy savings changed accordingly.
8. **The break-even marker mixed up two quantities** (one-way flag time vs time to notice a landed flag). Corrected to the poll-equivalent, 1.956 us - 371 ns = 1.58 us.
9. **Several numbers in the notes were stale** (TPU v4 range, number of skew settings, single-bank overflow counts, SCALE-Sim run time). Corrected during the audit; every number in the paper is now regenerated by `paper/build_assets.py` and checked by `tools/verify_all.py`.
10. **The RoCC-style ring might be charged too much memory time,** since RoCC's units sit next to L2. Tested with memory cost set to zero: the ring still takes 5.2 us at 8 KB (14 dependent hops x 371 ns), so the conclusion does not change.
11. **The 4xA100 job stayed queued for days.** A 2-GPU fallback that keeps the flag measurement was prepared.
12. **The first paper draft was 10 pages; the course limit is 5.** The long version is kept as `paper/main_long.tex`.
13. **The "ideal" bound was not a true lower bound on slow links** (found by an independent code review, 2026-11-30). It counted only the last tile's hop, so with 20 GB/s links and large payloads it sat far below what any All-Reduce can achieve. It now also includes the bandwidth floor, 2(N-1)/N x payload / bandwidth minus the GEMM overlap window. Only the low-bandwidth, large-payload "ideal" values changed; every speedup and every number in the paper is unchanged, and no scheme ever beats the corrected bound.
14. **The SiFAR in-switch model is a narrow reference, not a baseline.** It models a one-shot redundant pull (each chip sends N x K bytes) with fixed switch-port bandwidth, so it is only meaningful at 8 KB, where it serves as the out-of-sample check of the calibration. Its docstring now says so.
15. **Calibration range.** The constants are fitted on 8-128 KB; the batch sweep reaches 256 KB and the mode-selection grid includes 1 MiB (Llama-70B, batch 64). Results above 128 KB extrapolate a model that is linear in payload size; the sensitivity sweeps (links 5-800 GB/s, latency 25-3200 ns) bound the risk.

---

## 4. Five stories for the presentation

These are real turning points, each tied to evidence in this folder.

1. **"My own measurements broke my model."** The SiFAR-only fit looked fine (7.2% RMS) until the H100 run showed +347% error at 128 KB. Evidence: `zaratan/results/H100/`, Fig. 2.
2. **"A flag costs about 2 microseconds."** Measured, not assumed: 1.94-1.97 us across GPU pairs, 1.93 us even on one GPU, so the cost is fences and polling, not the link. Evidence: `flag_latency.csv`.
3. **"The test caught a real bug."** A slot could finish before the local tile was counted; the test now proves it would catch the bug again.
4. **"I made the baseline as strong as I could."** The fused baseline is Swati's own code plus a flag, a poll and a memory read, and an oracle picks its best mode.
5. **"Here is when Swati does not help."** Below roughly 100 ns to observe a flag, the gain falls under 1.25x, and with free flags and free memory staging it is only 1.03-1.12x. The break-even curve (Fig. 6) shows exactly where.
