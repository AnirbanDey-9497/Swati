"""Compare Zaratan H100 measurements with the simulator's PREDICTIONS.

The simulator was fitted only to SiFAR's 8xH200 numbers, so these are
out-of-sample. Usage (after copying Zaratan's results/ folder to zaratan/results):
    python3 tools/compare_zaratan.py zaratan/results
Matches: PyTorch symmetric-memory one-shot -> model 'oneshot';
         two-shot -> model 'twoshot'. NCCL numbers are printed for context only
(NCCL picks ring/tree and LL/LL128/Simple itself, which the model does not mimic).
Uses the CUDA-graph timings (no launch overhead), as SiFAR's numbers are kernel times.
"""
import csv, glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from swati.platform import CALIBRATED
from swati.tiles import Tile
from swati import schemes as S


def predict(impl, n, size):
    ch = [[Tile(0, 0.0, size)] for _ in range(n)]
    fn = {"oneshot": S.oneshot, "twoshot": S.twoshot}[impl]
    return fn(CALIBRATED, ch).exposed_ns / 1e3


def main(folder):
    rows = []
    for f in sorted(glob.glob(os.path.join(folder, "torch_tp*.csv"))):
        rows += list(csv.DictReader(open(f)))
    if not rows:
        sys.exit(f"no torch_tp*.csv files in {folder}")
    topo = os.path.join(folder, "topo.txt")
    if os.path.exists(topo):
        print("GPU interconnect (nvidia-smi topo -m):")
        print("  " + "\n  ".join(open(topo).read().strip().splitlines()[:6]) + "\n")
    print(f"{'TP':>2} {'impl':8s} {'KB':>4}  {'measured us':>11}  {'model us':>8}  {'error':>6}")
    errs = []
    for r in rows:
        n, impl, size = int(r["tp"]), r["impl"], int(r["size_bytes"])
        meas = float(r["graph_us"]) if r["graph_us"] not in ("nan", "") else float(r["eager_us"])
        if impl in ("oneshot", "twoshot"):
            pred = predict(impl, n, size)
            e = (pred - meas) / meas
            errs.append(abs(e))
            print(f"{n:2d} {impl:8s} {size // 1024:4d}  {meas:11.2f}  {pred:8.2f}  {e * 100:+5.0f}%")
        else:
            print(f"{n:2d} {impl:8s} {size // 1024:4d}  {meas:11.2f}  {'-':>8}  {'(context)':>6}")
    if errs:
        rms = (sum(e * e for e in errs) / len(errs)) ** 0.5
        print(f"\nOut-of-sample RMS error over {len(errs)} points: {rms * 100:.1f}% "
              f"(in-sample fit to SiFAR was 7.2%)")
    fl = os.path.join(folder, "flag_latency.csv")
    if os.path.exists(fl):
        model = CALIBRATED.link_lat_ns + CALIBRATED.poll_ns
        print(f"\nGPU-to-GPU flag latency, one way (model: link {CALIBRATED.link_lat_ns:.0f} + poll "
              f"{CALIBRATED.poll_ns:.0f} = {model:.0f} ns):")
        for r in csv.DictReader(open(fl)):
            rng = f"  (range {r['min_ns']}-{r['max_ns']})" if "min_ns" in r else ""
            print(f"   {r['pair']:30s} {r['what']:18s} {float(r['one_way_ns']):8.1f} ns{rng}")
        sw = [(int(r["what"].split()[0]), float(r["one_way_ns"])) for r in csv.DictReader(open(fl))
              if r["pair"].endswith("size sweep")]
        if len(sw) >= 3:                              # least-squares fit: time = latency + size / bandwidth
            n_ = len(sw); mx = sum(x for x, _ in sw) / n_; my = sum(y for _, y in sw) / n_
            slope = sum((x - mx) * (y - my) for x, y in sw) / sum((x - mx) ** 2 for x, _ in sw)
            icpt = my - slope * mx
            bw = 1 / slope if slope > 0 else float("inf")      # bytes/ns = GB/s
            print(f"   Size sweep fit: latency {icpt:.0f} ns (model {model:.0f}), "
                  f"single-block copy rate {bw:.1f} GB/s (model {CALIBRATED.link_gbps:.1f} GB/s)")
        print("   Place the measured flag-only value on results/break_even.csv: Swati's lead over fused push + flags")
        print("   is >=1.25x when the flag-observe time exceeds ~50-155 ns (SRAM landing).")
    for f in sorted(glob.glob(os.path.join(folder, "nccl_tp*_*.txt"))):   # only if nccl-tests were run by hand
        lines = [l for l in open(f) if l.strip() and l.strip()[0].isdigit()]
        if lines:
            print(f"\n{os.path.basename(f)} (size B, out-of-place time us):")
            for l in lines[:5]:
                p = l.split()
                print(f"   {p[0]:>8}  {p[5]:>8}")


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "zaratan/results"
    subs = [d for d in ("H100", "A100") if os.path.isdir(os.path.join(root, d))]
    for d in subs or [None]:
        if d:
            print(f"\n==================== {d} ====================")
        main(os.path.join(root, d) if d else root)
