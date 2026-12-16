# Running the out-of-sample check on Zaratan

**What it does, and what it can't do:** it validates the simulator's baselines and the costs Swati removes on real GPUs. It can't test Swati's mechanism itself: GPUs aren't systolic arrays, and NVLink doesn't promise ordered writes. On a 4-GPU node, it measures:
1. how long one GPU takes to see a flag written by another, which is the per-tile cost Swati removes, both on an idle GPU and while the GPU runs a large matrix multiply;
2. small (8–128 KB) All-Reduce latency at TP=2 and TP=4.

Every measurement is repeated (3 times for All-Reduce, 5 for flags), and the results report the median and the range. Run it on an **H100 node and an A100 node**: two GPU generations the simulator has never seen.

`tools/compare_zaratan.py` then compares those measurements with what the simulator *predicts*. The simulator was fitted only to SiFAR's H200 numbers and has never seen this data.

**Cost** (waiting in the queue is free):

| Node | Rate (4 GPUs) | Expected (4–7 min) | Hard cap (15 min) |
|---|---|---|---|
| H100 | 9.6 SU/min | about 40–70 SU | about 146 SU |
| A100 | 3.2 SU/min | about 15–25 SU | about 50 SU |
| **Both** | | **about 55–95 SU** | **about 196 SU** |

- The GPU work itself takes seconds; most of each run is Python and NCCL start-up.
- **Before measuring anything**, the job checks: the environment loads, exactly 4 GPUs of one known type, PyTorch can use all 4, CuPy sees them, and a tiny test kernel compiles, runs and returns the right answer. If any check fails, the job stops within seconds (about 1–2 SU) and the log says why.
- **Every step has a hard time limit and is force-killed if it hangs** (flag test 2 min, each All-Reduce run 4 min). Even if every step hung, the job would end before its 15-minute cap.
- **Results are saved after every measurement**, so a crash late in the run keeps everything measured before it.
- Every step has its own timeout (2–5 minutes). If anything is wrong at the start (missing environment, wrong GPUs, a driver problem), the job stops within seconds.

Everything before `sbatch` runs on the login node and costs **0 SU**.

## Steps

**1. Copy the folder to your scratch space** (the Python environment is about 5 GB; home has a 10 GB quota). On Zaratan, `ls /scratch/zt1/project/` shows your project folders, and your own folder is under `.../user/USERNAME`. From your laptop:
```
scp -r zaratan USERNAME@login.zaratan.umd.edu:/scratch/zt1/project/PROJECT/user/USERNAME/swati_zaratan
ssh USERNAME@login.zaratan.umd.edu
cd /scratch/zt1/project/PROJECT/user/USERNAME/swati_zaratan
```

**2. Set up the environment** (login node, about 10 minutes, 0 SU):
```
bash setup_env.sh
```

**3. Set the allocation.** Run `sbalance` to see which allocations you can charge. In `run_zaratan.sbatch`, replace `YOUR_ALLOCATION` with the one your professor approved for this project. Both jobs use this line.

**4. Run the preflight check** (login node, about 1 minute, 0 SU):
```
bash preflight.sh
```
It checks:
- that the account is set and appears in `sbalance`;
- that the job script parses;
- that PyTorch and CuPy import;
- a 2-process CPU dry run of the All-Reduce benchmark, which must write all 5 sizes;
- that the flag-latency kernel compiles for H100.

**Only submit when it prints `PREFLIGHT PASSED`.**

**5. Submit both jobs** (they can run at the same time):
```
sbatch run_zaratan.sbatch                    # H100 node
sbatch --gpus=a100:4 run_zaratan.sbatch      # A100 node, same script
sbatch run_zaratan_2gpu.sbatch               # fallback if 4 x A100 stays queued: 2 x A100, flags + TP=2 only, half the SU
squeue -u $USER                              # wait until both disappear from the list
tail -30 swati_*.log
```
The script detects the GPU type and writes to `results/H100/` or `results/A100/`. The last line of each log reports the run time and the approximate SU used.

**6. Bring the results back.** From your laptop:
```
scp -r USERNAME@login.zaratan.umd.edu:/scratch/zt1/project/PROJECT/user/USERNAME/swati_zaratan/results ./swati/zaratan/results
scp USERNAME@login.zaratan.umd.edu:/scratch/zt1/project/PROJECT/user/USERNAME/swati_zaratan/swati_*.log ./swati/zaratan/
```
Then run `python3 tools/compare_zaratan.py zaratan/results`, or send the `results/` folder and the log.

## If something goes wrong

- **The log ends with `STOPPING EARLY: ...`:** the job stopped within seconds and used about 1–2 SU. Fix what it names, rerun `preflight.sh`, and resubmit.
- **`symmetric memory: ...` in the log:** this PyTorch lacks the one-shot/two-shot routines. The NCCL and flag numbers are still valid; send the log anyway.
- **A step says `failed or timed out`:** the other steps still ran. Send the log before resubmitting anything.

## What gets measured

| File | What it is |
|---|---|
All files go under `results/H100/` and `results/A100/`.

| File | What it is |
|---|---|
| `topo.txt` | GPU interconnect layout (`NV#` means NVLink) |
| `flag_latency.csv` | One-way GPU-to-GPU flag latency (median and range of 5 runs): flag only, a 256 B tile plus flag, same-GPU baseline, flag latency **under GEMM load**, and a **size sweep** (0 B–64 KB plus flag) that the comparison tool fits to latency + size/bandwidth. That checks the model's link constants directly (the H100 run showed the original 15.4 GB/s was a single-block copy rate) |
| `torch_tp2.csv`, `torch_tp4.csv` | NCCL, one-shot and two-shot All-Reduce, 8–128 KB, with and without CUDA graphs (median and range of 3 repeats) |

The comparison uses the CUDA-graph timings, which leave out the 3–10 µs CPU launch overhead (SiFAR's numbers are kernel-level too).

Don't share your login or allocation. If a classmate needs cluster time, they should request their own.
