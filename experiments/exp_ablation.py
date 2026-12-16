"""Ablation: where does Swati's speedup come from?  +  break-even flag cost.

Waterfall, starting from a post-GEMM push collective and adding one Swati
ingredient at a time. Every step uses the same per-tile push code (direct or
two-hop, the faster of the two), so only the named ingredient changes:
  A  post-GEMM push with flags  : tiles sent only after the whole GEMM ends;
                                   per-tile flag (64 B) + poll + memory read
  B  + overlap with the GEMM    : tiles sent as they finish (= fused tile push
                                   with flags, the FLUX/TileLink design point)
  C  + no flag poll             : readiness free, data still lands in memory
  D  + no memory round trip     : reduce on arrival, flag bytes still sent
  E  + no flag bytes            : arrival order identifies the tile (= Swati)

Break-even: the flag-observe (poll) time at which Swati's lead over the fused
baseline falls to 1.10x, 1.25x and 1.5x, with memory staging at the calibrated
307 ns and at 0 ns (SRAM landing buffer).
"""
import csv, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from swati.platform import CALIBRATED, LOW_BW_GBPS
from swati.workloads import row_parallel_gemms
from swati.tiles import tile_schedule, Tile
from swati import schemes as S

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def best_push(plat, ch, rx, hdr):
    return min(S.swati(plat, ch, rx_ns=rx, hdr=hdr).exposed_ns,
               S.swati_twohop(plat, ch, rx_ns=rx, hdr=hdr).exposed_ns)


def steps(plat, g):
    tiles = tile_schedule(g, plat)
    ge = tiles[-1].ready_ns
    post = [[Tile(t.idx, ge, t.nbytes) for t in tiles]] * 8       # all tiles ready at GEMM end
    ch = [tiles] * 8
    P, M, H = plat.poll_ns, plat.mem_lat_ns, plat.ctrl_bytes
    return [("A  post-GEMM push + flags", best_push(plat, post, P + M, H)),
            ("B  + overlap with GEMM", best_push(plat, ch, P + M, H)),
            ("C  + no flag poll", best_push(plat, ch, M, H)),
            ("D  + no memory round trip", best_push(plat, ch, 0.0, H)),
            ("E  + no flag bytes (Swati)", best_push(plat, ch, 0.0, 0))]


def speedup_vs_fused(plat, g):
    ch = [tile_schedule(g, plat)] * 8
    return S.fused_flag(plat, ch).exposed_ns / S.swati_hybrid(plat, ch).exposed_ns


def break_even(base, g, target):
    lo, hi = 0.0, 20000.0
    if speedup_vs_fused(base.with_(poll_ns=lo), g) >= target:
        return 0.0
    if speedup_vs_fused(base.with_(poll_ns=hi), g) < target:
        return float("inf")
    for _ in range(40):
        mid = (lo + hi) / 2
        if speedup_vs_fused(base.with_(poll_ns=mid), g) >= target:
            hi = mid
        else:
            lo = mid
    return hi


def main():
    rows, fig_data = [], {}
    for bw in (CALIBRATED.link_gbps, LOW_BW_GBPS):
        plat = CALIBRATED.with_(link_gbps=bw)
        for batch in (1, 4):
            g = row_parallel_gemms("llama-3.1-8b", 8, batch)[1]
            st = steps(plat, g)
            fig_data[(bw, g.out_bytes // 1024)] = st
            for name, v in st:
                rows.append([bw, g.out_bytes // 1024, name, round(v / 1e3, 3), round(st[0][1] / v, 2)])
    with open(os.path.join(OUT, "ablation.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["link_gbps", "payload_KB", "step", "exposed_us", "speedup_vs_A"]); w.writerows(rows)

    be = []
    for bw in (CALIBRATED.link_gbps, LOW_BW_GBPS):
        for mem in (CALIBRATED.mem_lat_ns, 0.0):
            base = CALIBRATED.with_(link_gbps=bw, mem_lat_ns=mem)
            for batch in (1, 4):
                g = row_parallel_gemms("llama-3.1-8b", 8, batch)[1]
                be.append([bw, mem, g.out_bytes // 1024, round(break_even(base, g, 1.10)),
                           round(break_even(base, g, 1.25)), round(break_even(base, g, 1.5))])
    with open(os.path.join(OUT, "break_even.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["link_gbps", "mem_staging_ns", "payload_KB", "poll_ns_for_1.10x", "poll_ns_for_1.25x", "poll_ns_for_1.5x"])
        w.writerows(be)

    with open(os.path.join(OUT, "ablation_summary.txt"), "w") as f:
        f.write("Ablation (exposed us; speedup relative to step A)\n")
        for r in rows:
            f.write(f"{r[0]:6.1f} GB/s {r[1]:3d} KB  {r[2]:30s} {r[3]:7.3f}  {r[4]:5.2f}x\n")
        f.write("\nBreak-even flag-observe time (ns): Swati leads fused push + flags by at least 1.10x / 1.25x / 1.5x\n"
                "when observing a flag takes longer than this (0 = always)\n")
        for r in be:
            f.write(f"{r[0]:6.1f} GB/s  memory staging {r[1]:4.0f} ns  {r[2]:3d} KB:  {r[3]:6} / {r[4]:6} / {r[5]:6}\n")
    print(open(os.path.join(OUT, "ablation_summary.txt")).read())

    INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e6e5df"
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "savefig.dpi": 200})
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.4), sharey=False)
    cols = ["#8a8984", "#e34948", "#eda100", "#1baf7a", "#6250d6"]
    for ax, ((bw, kb), st) in zip(axes, fig_data.items()):
        vals = [v / 1e3 for _, v in st]
        ax.bar(range(5), vals, color=cols, width=0.7, edgecolor="white", linewidth=2)
        for i, v in enumerate(vals):
            ax.text(i, v * 1.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=INK)
        ax.set_xticks(range(5), ["A\npost-GEMM\n+flags", "B\n+overlap", "C\n−poll", "D\n−memory", "E\n−flag bytes\n(Swati)"],
                      fontsize=7.5)
        ax.set_title(f"{kb} KB, {bw:g} GB/s", fontsize=9, loc="left")
        ax.set_ylabel("Exposed latency (µs)")
        ax.set_ylim(0, max(vals) * 1.18)
        ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.suptitle("Ablation: adding Swati's ingredients one at a time (Llama-3.1-8B down_proj, TP=8, mesh). "
                 "B is the fused tile push + flags baseline.", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(OUT, "ablation.png"))


if __name__ == "__main__":
    main()
