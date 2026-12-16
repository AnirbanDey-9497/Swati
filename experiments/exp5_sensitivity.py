"""Experiment 5: sensitivity of Swati's advantage to the calibrated constants.

One parameter is swept at a time, the others held at the base platform. Two
bases: CALIBRATED (joint fit to SiFAR + Zaratan H100, 106 GB/s) and LOW_BW
(same, with the 20 GB/s single-block copy rate measured on H100). Workload: Llama-3.1-8B down_proj,
TP=8, full mesh, batch 1 (8 KB) and batch 4 (32 KB).

Speedup = best baseline's exposed latency / Swati hybrid's exposed latency.
Baselines: oneshot, twoshot, SiFAR-style, recursive doubling, LL128 push,
RoCC/T3-style ring.

A final "corners" table removes the baselines' costs entirely (zero polling,
zero flag cost, zero memory staging, i.e. free synchronization) to show how
much of Swati's advantage survives from overlap alone.
"""
import csv, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from swati.platform import CALIBRATED, LOW_BW, PLATFORMS
from swati.workloads import row_parallel_gemms
from swati.tiles import tile_schedule
from swati import schemes as S

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
BASELINES = ["oneshot", "twoshot", "sifar", "recursive-doubling", "ll128-push", "rocc/t3-ring", "fused-tile-flag"]
BASES = PLATFORMS

SWEEPS = {
    "link_gbps": ("Link bandwidth (GB/s)", [5, 10, 20.1, 50, 105.8, 200, 400, 800], True),
    "link_lat_ns": ("Link latency (ns)", [25, 50, 100, 200, 371, 800, 1600, 3200], True),
    "poll_ns": ("Flag poll / observe time (ns)", [0, 50, 100, 200, 400, 768, 1600, 3200], False),
    "mem_lat_ns": ("Memory staging latency (ns)", [0, 25, 50, 100, 307, 600, 1200], False),
    "flag_ns_per_peer": ("Flag cost per peer (ns)", [0, 10, 38, 100, 200, 400], False),
    "hbm_gbps": ("HBM bandwidth (GB/s) - sets GEMM length", [700, 1400, 2800, 5600, 11200, 22400], True),
}


def evaluate(plat, batch):
    g = row_parallel_gemms("llama-3.1-8b", 8, batch)[1]
    ch = [tile_schedule(g, plat)] * 8
    base = {s: S.SCHEMES[s](plat, ch).exposed_ns for s in BASELINES}
    best = min(base, key=base.get)
    hy = S.swati_hybrid(plat, ch)
    ide = S.ideal(plat, ch).exposed_ns
    return dict(best=best, best_ns=base[best], swati_ns=hy.exposed_ns, mode=hy.extra["mode"],
                ideal_ns=ide, speedup=base[best] / hy.exposed_ns, **{f"{s}_ns": v for s, v in base.items()})


def main():
    rows = []
    for bname, bplat in BASES.items():
        for param, (lab, vals, _) in SWEEPS.items():
            for v in vals:
                for batch in (1, 4):
                    r = evaluate(bplat.with_(**{param: v}), batch)
                    rows.append([bname, param, v, batch * 8] + [r["best"], round(r["best_ns"] / 1e3, 4),
                                 round(r["swati_ns"] / 1e3, 4), r["mode"], round(r["ideal_ns"] / 1e3, 4),
                                 round(r["speedup"], 3)])
    hdr = ["base", "param", "value", "payload_KB", "best_baseline", "best_us", "swati_hybrid_us",
           "hybrid_mode", "ideal_us", "speedup"]
    with open(os.path.join(OUT, "exp5_sensitivity.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(hdr); w.writerows(rows)

    # ---- corners: give the baselines free synchronization and memory ----
    corners = []
    for bname, bplat in BASES.items():
        for label, kw in [("as calibrated", {}),
                          ("free polling + flags", dict(poll_ns=0, flag_ns_per_peer=0)),
                          ("free polling + flags + memory", dict(poll_ns=0, flag_ns_per_peer=0, mem_lat_ns=0)),
                          ("free sync/memory, 4x faster HBM", dict(poll_ns=0, flag_ns_per_peer=0, mem_lat_ns=0,
                                                                   hbm_gbps=4 * bplat.hbm_gbps))]:
            for batch in (1, 4):
                r = evaluate(bplat.with_(**kw), batch)
                corners.append([bname, label, batch * 8, r["best"], round(r["best_ns"] / 1e3, 3),
                                round(r["swati_ns"] / 1e3, 3), r["mode"], round(r["speedup"], 2)])
    with open(os.path.join(OUT, "exp5_corners.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["base", "corner", "payload_KB", "best_baseline", "best_us", "swati_hybrid_us", "mode", "speedup"])
        w.writerows(corners)

    # ---- figure: speedup vs each parameter ----
    INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e6e5df"
    b0, b1 = list(BASES)
    col = {(b0, 8): "#2a78d6", (b0, 32): "#2a78d6", (b1, 8): "#eb6834", (b1, 32): "#eb6834"}
    ls = {8: "-", 32: "--"}
    mk = {8: "o", 32: "s"}
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "savefig.dpi": 200})
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2))
    for ax, (param, (lab, vals, logx)) in zip(axes.flat, SWEEPS.items()):
        for bname in (list(BASES)[:1] if param == "link_gbps" else BASES):
            for kb in (8, 32):
                pts = [(r[2], r[9]) for r in rows if r[0] == bname and r[1] == param and r[3] == kb]
                ax.plot([p[0] for p in pts], [p[1] for p in pts], ls[kb], marker=mk[kb], ms=4, lw=2,
                        color=col[(bname, kb)] if param != "link_gbps" else "#1f1f1e",
                        label=f"{bname}, {kb} KB")
            base_v = getattr(BASES[bname], param)
            ax.axvline(base_v, color=col[(bname, 8)], lw=0.8, alpha=0.35)
        ax.axhline(1, color=INK, lw=1)
        ax.set_yscale("log")
        if logx:
            ax.set_xscale("log")
        else:
            ax.set_xscale("symlog", linthresh=min(v for v in vals if v > 0))
            ax.set_xlim(0, max(vals) * 1.15)
        if param == "link_gbps":
            ax.text(0.03, 0.04, "sweeping bandwidth makes both bases identical", transform=ax.transAxes,
                    fontsize=7.5, color=MUTED)
        ax.set_xlabel(lab); ax.set_ylabel("Speedup over best baseline")
        ax.grid(True, which="major", color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.set_yticks([0.5, 1, 2, 5, 10, 20]); ax.set_yticklabels(["0.5", "1", "2", "5", "10", "20"])
        ax.set_ylim(0.5, 30)
    h, l = axes.flat[1].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8.5, ncol=4, loc="upper left", bbox_to_anchor=(0.01, 0.935))
    fig.suptitle("Exp 5: Swati hybrid's speedup when one constant is changed (others at base; faint line = base value)\n"
                 "Llama-3.1-8B down_proj, TP=8, full mesh. Below the black line, a baseline wins.", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(os.path.join(OUT, "exp5_sensitivity.png"))

    mins = {}
    for r in rows:
        key = (r[0], r[1])
        if key not in mins or r[9] < mins[key][0]:
            mins[key] = (r[9], r[2], r[3], r[4])
    with open(os.path.join(OUT, "exp5_summary.txt"), "w") as f:
        f.write("Minimum speedup per sweep (value, payload KB, best baseline there)\n")
        for (b, p), (s, v, kb, bb) in mins.items():
            f.write(f"{b:24s} {p:18s} min {s:6.2f}x at {v} ({kb} KB, vs {bb})\n")
        f.write("\nCorners\n")
        for c in corners:
            f.write("  ".join(str(x) for x in c) + "\n")
    print(open(os.path.join(OUT, "exp5_summary.txt")).read())


if __name__ == "__main__":
    main()
