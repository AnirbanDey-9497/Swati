#!/bin/bash
# Swati out-of-sample check on one Zaratan GPU node (4 GPUs). Run preflight.sh first.
#   H100 node:  sbatch run_zaratan.sbatch                    (9.6 SU/min; expect ~40-70 SU, cap ~146)
#   A100 node:  sbatch --gpus=a100:4 run_zaratan.sbatch      (3.2 SU/min; expect ~15-25 SU, cap ~50)
# The script detects the GPU type and writes to results/H100/ or results/A100/.
#SBATCH --job-name=swati-allreduce
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --partition=gpu
#SBATCH --gpus=h100:4
#SBATCH --account=YOUR_ALLOCATION  # EDIT: an allocation you are allowed to use for this project
#SBATCH --time=00:15:00
#SBATCH --output=swati_%j.log

cd "$SLURM_SUBMIT_DIR" || exit 1
START=$(date +%s)
stop() { echo "STOPPING EARLY: $1"; echo "elapsed $(( $(date +%s) - START )) s"; exit 1; }

# ---- fail fast: anything wrong here ends the job within seconds ----
module load python 2>/dev/null; unset PYTHONPATH PYTHONHOME   # see setup_env.sh
source swati_env/bin/activate || stop "swati_env missing (run setup_env.sh on the login node)"
GT=$(nvidia-smi -L 2>/dev/null | head -1 | grep -o -E 'H100|A100')
[ -n "$GT" ] || stop "no H100 or A100 visible to nvidia-smi"
NG=$(nvidia-smi -L | grep -c "$GT")
[ "$NG" -eq 4 ] || stop "expected 4 x $GT, nvidia-smi sees $NG"
timeout -k 5 60 python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() and torch.cuda.device_count() == 4 else 1)" \
  || stop "PyTorch cannot use the 4 GPUs (driver/CUDA mismatch?)"
timeout -k 5 60 python -c "import cupy; cupy.cuda.runtime.getDeviceCount()" || stop "CuPy cannot see the GPUs"
timeout -k 5 60 python flag_pingpong.py --smoke || stop "a test kernel would not compile/run on this GPU (driver/CUDA mismatch?)"
RATE=$([ "$GT" = H100 ] && echo 576 || echo 192)          # SU per hour for 4 GPUs
OUT=results/$GT; mkdir -p "$OUT"
echo "== $NG x $GT, checks passed after $(( $(date +%s) - START )) s; writing to $OUT"

nvidia-smi topo -m | tee "$OUT/topo.txt"

# ---- 1) GPU-to-GPU flag latency, idle and under GEMM load (~30-60 s; killed after 2 min) ----
timeout -k 10 120 python flag_pingpong.py --out "$OUT/flag_latency.csv" || echo "flag test failed or timed out (see above)"

# ---- 2) All-Reduce latency, TP=2 and TP=4, 3 repeats each (~1-2 min each; each killed after 4 min) ----
for TP in 2 4; do
  CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((TP-1))) \
    timeout -k 15 240 torchrun --standalone --nproc_per_node=$TP torch_allreduce_bench.py --out "$OUT/torch_tp${TP}.csv" \
    || echo "All-Reduce benchmark TP=$TP failed or timed out (see above)"
done

S=$(( $(date +%s) - START ))
echo "== done on $GT in ${S} s, about $(( (S * RATE + 1800) / 3600 )) SU. Copy results/ and this log back."
