"""Regenerate the functional checks (results/functional_check*.txt).

Real payloads, receivers infer (round, tile) only from per-link arrival order.
Three stress cases per mode, N = 2/4/8, 1 and 2 accumulator banks. Counts are
summed over seeds. 'open' = max rounds simultaneously in flight at a chip;
'pend' (dimension-wise) = peak receive-buffer occupancy in tiles.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from swati.platform import CALIBRATED as P
from swati import functional as F

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
CASES = [  # label, T, rounds, gemm_ns, between_ns, jitter_ns, skew_ns, lat_jitter_ns, seeds
    ("64 rounds x32 tiles, 2us gap", 32, 64, 5000, 2000, 500, 2000, 0, 3),
    ("64x32, no gap, 1us GEMM, link jit 1us", 32, 64, 1000, 0, 200, 1000, 1000, 3),
    ("256x8, no gap, link jit 10us (20 seeds)", 8, 256, 1000, 0, 200, 1000, 10000, 20),
]
MODES = [("direct", F.run, "functional_check.txt"),
         ("two-hop", F.run_twohop, "functional_check_twohop.txt"),
         ("dimension-wise (torus)", F.run_dim, "functional_check_dim.txt")]


def main():
    bad_needed = []
    for mode, fn, fname in MODES:
        lines = [f"Swati {mode} functional check (calibrated platform). Real payloads; every hop infers",
                 "(round, tile) only from per-link arrival order; links deliver in order.", "",
                 f"{'case':42s} {'N':>2s} {'banks':>5s} {'tiles':>7s} {'wrong':>5s} {'order':>5s} "
                 f"{'overflow':>8s} {'done':>5s} {'open':>4s} {'pend':>4s}"]
        for lab, T, R, g, b, j, sk, lj, seeds in CASES:
            for n in (2, 4, 8):
                for banks in (2, 1):
                    agg = dict(tiles_checked=0, wrong_sums=0, order_errors=0, overflow=0, open=0, pend=0, done=True)
                    for seed in range(seeds):
                        s = fn(P, n, T, R, gemm_ns=g, between_ns=b, jitter_ns=j, start_skew_ns=sk,
                               n_banks=banks, seed=seed, tile_bytes=256, lat_jitter_ns=lj)
                        for k in ("tiles_checked", "wrong_sums", "order_errors", "overflow"):
                            agg[k] += s[k]
                        agg["open"] = max(agg["open"], s["max_rounds_in_flight"])
                        agg["pend"] = max(agg["pend"], s.get("peak_pending_msgs", 0))
                        agg["done"] &= s["all_rounds_completed"]
                    lines.append(f"{lab:42s} {n:2d} {banks:5d} {agg['tiles_checked']:7d} {agg['wrong_sums']:5d} "
                                 f"{agg['order_errors']:5d} {agg['overflow']:8d} {'yes' if agg['done'] else 'NO':>5s} "
                                 f"{agg['open']:4d} {agg['pend'] if 'dim' in mode else '-':>4}")
                    if agg["wrong_sums"] or agg["order_errors"]:
                        bad_needed.append(f"{mode} {lab} N={n} banks={banks}: WRONG RESULTS")
                    if banks == 2 and (agg["overflow"] or not agg["done"]):
                        bad_needed.append(f"{mode} {lab} N={n}: overflow with 2 banks")
        txt = "\n".join(lines) + "\n"
        open(os.path.join(OUT, fname), "w").write(txt)
        print(txt)
    print("PROBLEMS:", bad_needed or "none")
    return bad_needed


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
