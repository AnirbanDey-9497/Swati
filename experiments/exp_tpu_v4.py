"""TPU v4-like design point (RELATED_WORK.md, paper Section VII).

A 2x2x2 torus with 6 ICI links of 50 GB/s per chip (300 GB/s total, TPU v4,
Jouppi et al. ISCA'23), Llama-3.1-8B down_proj at TP=8, batch 1/2/4/8/16
(8-128 KB). Two synchronization assumptions for the fused tile push + flags:
  gpu-calibrated : the CALIBRATED poll (768 ns) and memory staging (307 ns)
  cheap-semaphore: an ASSUMED hardware semaphore, 100 ns to observe, tiles
                   landing in SRAM (20 ns). A placeholder until measured.
Writes results/tpu_v4_point.csv and prints the speedup ranges.
"""
import csv, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from swati.platform import CALIBRATED
from swati.workloads import row_parallel_gemms
from swati.tiles import tile_schedule
from swati import schemes as S

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
BASELINES = ["oneshot", "twoshot", "sifar", "rocc/t3-ring", "recursive-doubling", "ll128-push", "fused-tile-flag"]
CASES = {"gpu-calibrated": {}, "cheap-semaphore": {"poll_ns": 100.0, "mem_lat_ns": 20.0}}


def main():
    rows, rng = [], {}
    for case, kw in CASES.items():
        p = CALIBRATED.with_(link_gbps=300.0, topology="torus", **kw)
        for b in (1, 2, 4, 8, 16):
            g = row_parallel_gemms("llama-3.1-8b", 8, b)[1]
            ch = [tile_schedule(g, p)] * 8
            R = {s: S.SCHEMES[s](p, ch) for s in BASELINES + ["swati-hybrid"]}
            best = min(BASELINES, key=lambda s: R[s].exposed_ns)
            sp = R[best].exposed_ns / R["swati-hybrid"].exposed_ns
            rows.append([case, b, g.out_bytes // 1024, best, round(R[best].exposed_ns / 1e3, 3),
                         round(R["swati-hybrid"].exposed_ns / 1e3, 3), R["swati-hybrid"].extra["mode"], round(sp, 2)])
            rng.setdefault(case, []).append(sp)
    with open(os.path.join(OUT, "tpu_v4_point.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "batch", "payload_KB", "best_baseline", "best_us", "swati_us", "swati_mode", "speedup"])
        w.writerows(rows)
    for r in rows:
        print(*r)
    for case, v in rng.items():
        print(f"{case}: {min(v):.2f}-{max(v):.2f}x")


if __name__ == "__main__":
    main()
