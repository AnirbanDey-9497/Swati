#!/bin/bash
# Run on the LOGIN node before sbatch. Uses no GPU and no SUs (~1 minute).
# It refuses to give a green light unless everything that can be tested without a GPU works.
cd "$(dirname "$0")"
ok=1
fail() { echo "  FAIL: $1"; ok=0; }
pass() { echo "  ok:   $1"; }

echo "== files"
for f in run_zaratan.sbatch torch_allreduce_bench.py flag_pingpong.py; do [ -f "$f" ] && pass "$f" || fail "$f missing"; done

echo "== job script"
grep -q "YOUR_ALLOCATION" run_zaratan.sbatch && fail "set --account= in run_zaratan.sbatch (still YOUR_ALLOCATION)" || pass "account is set: $(grep -o 'account=[^ ]*' run_zaratan.sbatch)"
acct=$(grep -o 'account=[^ ]*' run_zaratan.sbatch | cut -d= -f2)
if command -v sbalance >/dev/null; then
  sbalance 2>/dev/null | grep -q -- "$acct" && pass "you can charge '$acct' (sbalance)" \
    || echo "  WARN: '$acct' not found in sbalance output; check the spelling (a wrong account is rejected by sbatch at no cost)"
fi
bash -n run_zaratan.sbatch && pass "job script syntax" || fail "job script syntax"

echo "== python environment"
if [ -f swati_env/bin/activate ]; then
  module load python 2>/dev/null; unset PYTHONPATH PYTHONHOME   # see setup_env.sh
  source swati_env/bin/activate
  python -c "import torch, cupy" 2>/dev/null && pass "torch $(python -c 'import torch; print(torch.__version__)') and cupy import" || fail "torch/cupy import (run setup_env.sh)"
  python -m py_compile torch_allreduce_bench.py flag_pingpong.py && pass "scripts compile" || fail "scripts compile"
  python -c "import torch.distributed._symmetric_memory" 2>/dev/null && pass "one-shot/two-shot (symmetric memory) available" \
    || echo "  note: symmetric memory missing in this torch; the job will still measure NCCL"
  echo "== CPU dry run of the All-Reduce benchmark (2 processes, gloo)"
  timeout 180 torchrun --standalone --nproc_per_node=2 torch_allreduce_bench.py --out /tmp/swati_dry_$$.csv --dry-run > /tmp/swati_dry_$$.log 2>&1 \
    && [ "$(wc -l < /tmp/swati_dry_$$.csv)" -eq 6 ] && pass "dry run wrote 5 sizes" || { fail "dry run (see /tmp/swati_dry_$$.log)"; tail -5 /tmp/swati_dry_$$.log; }
  echo "== flag-latency kernel"
  timeout 120 python flag_pingpong.py --compile-only && pass "kernel check" || fail "kernel compile"
else
  fail "swati_env not found (run: bash setup_env.sh)"
fi

echo
if [ $ok -eq 1 ]; then echo "PREFLIGHT PASSED. Submit with: sbatch run_zaratan.sbatch"; else echo "PREFLIGHT FAILED. Fix the items above before submitting (nothing has been charged)."; exit 1; fi
