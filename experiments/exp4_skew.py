"""Experiment 4: skew between chips, and tail latency.

Chips in a TP group do not finish their GEMMs at the same time (HBM refresh,
clock domains, host jitter). Each trial shifts chip i's whole tile schedule by
a random delay d_i. Two skew models:
  uniform   : d_i ~ U(0, S)
  straggler : one random chip is late by S, the others on time
For each S, 400 trials; we report p50 and p99 of
  exposed = time from the LAST chip finishing its GEMM to every chip done
            (what the next layer waits for), and
  blocked = mean over chips of (chip done - its own GEMM end), i.e. how long
            an average chip sits idle after its GEMM.
Workload: Llama-3.1-8B down_proj, TP=8, full mesh, 8 and 32 KB, calibrated (106 GB/s) and low-bandwidth (20 GB/s).
"""
import csv, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from swati.platform import CALIBRATED, LOW_BW_GBPS
from swati.workloads import row_parallel_gemms
from swati.tiles import tile_schedule, Tile
from swati import schemes as S

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
BASE = ["oneshot", "twoshot", "sifar", "recursive-doubling", "ll128-push", "rocc/t3-ring", "fused-tile-flag"]
SKEWS_US = [0.0, 0.5, 1.0, 2.0, 5.0]
TRIALS = 400


def shifted(tiles, d):
    return [Tile(t.idx, t.ready_ns + d, t.nbytes) for t in tiles]


def trial(plat, tiles, delays):
    ch = [shifted(tiles, d) for d in delays]
    out = {}
    for s in BASE + ["swati-hybrid"]:
        r = S.SCHEMES[s](plat, ch)
        blocked = float(np.mean([dn - ge for dn, ge in zip(r.done, r.gemm_end)]))
        out[s] = (r.exposed_ns, blocked)
    return out


def main():
    rng = np.random.default_rng(42)
    rows = []
    summary = {}
    for bw in (CALIBRATED.link_gbps, LOW_BW_GBPS):
        plat = CALIBRATED.with_(link_gbps=bw)
        for batch in (1, 4):
            g = row_parallel_gemms("llama-3.1-8b", 8, batch)[1]
            tiles = tile_schedule(g, plat)
            for model in ("uniform", "straggler"):
                for sk in SKEWS_US:
                    acc = {s: ([], []) for s in BASE + ["swati-hybrid"]}
                    for _ in range(TRIALS if sk > 0 else 1):
                        if model == "uniform":
                            d = rng.uniform(0, sk * 1e3, 8)
                        else:
                            d = np.zeros(8); d[rng.integers(8)] = sk * 1e3
                        for s, (e, b) in trial(plat, tiles, d).items():
                            acc[s][0].append(e); acc[s][1].append(b)
                    for s, (e, b) in acc.items():
                        e, b = np.array(e) / 1e3, np.array(b) / 1e3
                        rows.append([bw, g.out_bytes // 1024, model, sk, s,
                                     round(np.percentile(e, 50), 3), round(np.percentile(e, 99), 3),
                                     round(np.percentile(b, 50), 3), round(np.percentile(b, 99), 3)])
                    best = min(BASE, key=lambda s: np.percentile(acc[s][0], 99))
                    summary[(bw, g.out_bytes // 1024, model, sk)] = (
                        best, np.percentile(acc[best][0], 99) / 1e3, np.percentile(acc["swati-hybrid"][0], 99) / 1e3,
                        np.percentile(acc[best][1], 50) / 1e3, np.percentile(acc["swati-hybrid"][1], 50) / 1e3)
    with open(os.path.join(OUT, "exp4_skew.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["link_gbps", "payload_KB", "skew_model", "skew_us", "scheme", "exposed_p50_us",
                    "exposed_p99_us", "blocked_p50_us", "blocked_p99_us"])
        w.writerows(rows)
    with open(os.path.join(OUT, "exp4_summary.txt"), "w") as f:
        f.write("p99 exposed latency (us): best baseline (by p99) vs Swati hybrid; and median idle time per chip\n")
        f.write(f"{'link':>6} {'KB':>3} {'model':>9} {'skew':>5}  {'best baseline':>16} {'base p99':>8} {'swati p99':>9} {'ratio':>6}"
                f"  {'base idle':>9} {'swati idle':>10}\n")
        for (bw, kb, m, sk), (b, bp, sp, bb, sb) in summary.items():
            f.write(f"{bw:6.1f} {kb:3d} {m:>9} {sk:5.1f}  {b:>16} {bp:8.2f} {sp:9.2f} {bp/sp:6.2f}  {bb:9.2f} {sb:10.2f}\n")
    print(open(os.path.join(OUT, "exp4_summary.txt")).read())
    plot(rows)


def plot(rows):
    """p99 / p50 exposed latency vs skew, uniform model."""
    INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e6e5df"
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "savefig.dpi": 200})
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2), sharey=False)
    col = {"fused-tile-flag": "#e34948", "rocc/t3-ring": "#eda100", "ll128-push": "#008300",
           "sifar": "#1baf7a", "swati-hybrid": "#6250d6"}
    lab = {"fused-tile-flag": "Fused tile push + flags", "rocc/t3-ring": "RoCC/T3-style ring",
           "ll128-push": "LL128 push", "sifar": "SiFAR-style", "swati-hybrid": "Swati hybrid"}
    for ax, (bw, kb) in zip(axes, [(CALIBRATED.link_gbps, 8), (CALIBRATED.link_gbps, 32), (LOW_BW_GBPS, 8), (LOW_BW_GBPS, 32)]):
        for s in col:
            for q, ls in ((6, "-"), (5, (0, (2, 2)))):
                ys = [r[q] for r in rows if r[0] == bw and r[1] == kb and r[2] == "uniform" and r[4] == s]
                ax.plot(SKEWS_US, ys, linestyle=ls, color=col[s], lw=2 if q == 6 else 1.2, marker="o" if q == 6 else None,
                        ms=4, label=f"{lab[s]} ({'p99' if q == 6 else 'p50'})" if ax is axes[0] else None)
        ax.set_title(f"{kb} KB, {bw:g} GB/s", fontsize=9, loc="left")
        ax.set_xlabel("Skew S (µs), d_i ~ U(0,S)"); ax.set_ylabel("Exposed latency (µs)")
        ax.set_ylim(bottom=0)
        ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.legend(frameon=False, fontsize=7.5, ncol=5, loc="upper left", bbox_to_anchor=(0.01, 0.92))
    fig.suptitle("Exp 4: All-Reduce latency after the slowest chip's GEMM, under random skew "
                 "(solid with markers = p99, dashed = p50; 400 trials)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.8))
    fig.savefig(os.path.join(OUT, "exp4_skew.png"))


if __name__ == "__main__":
    if "--plot-only" in sys.argv:          # redraw from the saved CSV
        rows = []
        for r in csv.DictReader(open(os.path.join(OUT, "exp4_skew.csv"))):
            rows.append([float(r["link_gbps"]), int(r["payload_KB"]), r["skew_model"], float(r["skew_us"]),
                         r["scheme"], float(r["exposed_p50_us"]), float(r["exposed_p99_us"]),
                         float(r["blocked_p50_us"]), float(r["blocked_p99_us"])])
        plot(rows)
    else:
        main()
