"""Experiments 1-3 repeated on a TPU-style torus (2x1x1, 2x2x1, 2x2x2).

The chip's total link bandwidth is split across 6 ICI ports; each torus
neighbour gets 2 ports in a size-2 dimension. Baselines use their natural torus
mappings (ring on a Gray-code Hamiltonian cycle, recursive-doubling partners are
neighbours, everything else routed dimension-order). Swati adds a torus-native
dimension-wise mode; on a torus the hybrid picks the fastest of direct,
two-hop and dimension-wise from an offline-profiled table.
"""
import csv, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from swati.platform import CALIBRATED, LOW_BW_GBPS, MAIN_LABEL, LOW_LABEL
from swati.workloads import row_parallel_gemms
from swati.tiles import tile_schedule
from swati import schemes as S
from exp123 import BASELINES, LABEL, CATS, CAT_COLOR, CAT_LABEL, SCH_COLOR, SCH_MARK, INK, MUTED, GRID, OUT, write_csv

LABEL = dict(LABEL, **{"swati-dim": "Swati dimension-wise"})
SWATI = ["swati", "swati-2hop", "swati-dim", "swati-hybrid"]


def run(g, plat, names):
    ch = [tile_schedule(g, plat)] * g.tp
    return {s: S.SCHEMES[s](plat, ch) for s in names}


def main():
    names = BASELINES + SWATI + ["ideal"]
    rows = []
    links = {MAIN_LABEL: CALIBRATED.link_gbps, LOW_LABEL: LOW_BW_GBPS}
    curves = {}
    # batch sweep at TP=8, both topologies (mesh for comparison), both layers
    for topo in ("torus", "mesh"):
        for lname, bw in links.items():
            p = CALIBRATED.with_(link_gbps=bw, topology=topo)
            for model in ("llama-3.1-8b", "llama-3.1-70b"):
                for li, layer in ((0, "o_proj"), (1, "down_proj")):
                    sp = []
                    for b in (1, 2, 4, 8, 12, 16):
                        g = row_parallel_gemms(model, 8, b)[li]
                        R = run(g, p, names)
                        best = min(BASELINES, key=lambda s: R[s].exposed_ns)
                        h = R["swati-hybrid"]
                        sp.append(R[best].exposed_ns / h.exposed_ns)
                        rows.append([topo, lname, model, layer, b, g.out_bytes // 1024, best,
                                     round(R[best].exposed_ns / 1e3, 3)]
                                    + [round(R[s].exposed_ns / 1e3, 3) for s in SWATI]
                                    + [h.extra.get("mode", ""), round(R["ideal"].exposed_ns / 1e3, 3),
                                       round(R[best].exposed_ns / h.exposed_ns, 2)])
                    curves[(topo, lname, model, layer)] = sp
    write_csv("torus_batch_sweep.csv",
              ["topology", "link", "model", "layer", "batch", "payload_KB", "best_baseline", "best_baseline_us",
               "swati_direct_us", "swati_2hop_us", "swati_dim_us", "swati_hybrid_us", "hybrid_mode",
               "ideal_us", "hybrid_speedup"], rows)

    # TP scaling on the torus, batch 1, calibrated platform
    tp_rows, tp_res = [], {}
    p = CALIBRATED.with_(topology="torus")
    for tp in (2, 4, 8):
        g = row_parallel_gemms("llama-3.1-8b", tp, 1)[1]
        R = run(g, p, names)
        tp_res[tp] = R
        for s in names:
            tp_rows.append([tp, s, R[s].extra.get("mode", ""), round(R[s].exposed_ns / 1e3, 3),
                            round(sum(R[s].bytes_sent) / tp / 1024, 1)])
    write_csv("torus_tp_scaling.csv", ["tp", "scheme", "hybrid_mode", "exposed_us", "KB_injected_per_chip"], tp_rows)

    # ---- figure: speedup vs batch, torus, down_proj and o_proj (8B), two link rates
    batches = [1, 2, 4, 8, 12, 16]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    ymax = max(max(v) for k, v in curves.items() if k[0] == "torus") * 1.15
    styles = {("llama-3.1-8b", "down_proj"): ("#2a78d6", "o", "-"), ("llama-3.1-8b", "o_proj"): ("#2a78d6", "o", (0, (2, 2))),
              ("llama-3.1-70b", "down_proj"): ("#eb6834", "s", "-"), ("llama-3.1-70b", "o_proj"): ("#eb6834", "s", (0, (2, 2)))}
    for ax, lname in zip(axes, links):
        ax.axhline(1.0, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
        ax.text(9.6, 1.08, "break-even", ha="center", va="bottom", fontsize=8, color=MUTED)
        ends = []
        for (model, layer), (c, m, ls) in styles.items():
            ys = curves[("torus", lname, model, layer)]
            ax.plot(batches, ys, color=c, marker=m, markersize=7, linewidth=2, linestyle=ls, label=f"{model} {layer}")
            ends.append(ys[-1])
        ends.sort(); last = None; off = 0
        for e in ends:                              # stagger labels that would collide
            off = off + 1 if last is not None and abs(e - last) < 0.035 * ymax else 0
            ax.annotate(f"{e:.1f}×", (16, e), xytext=(8 + 24 * off, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK)
            last = e
        ax.set_title(f"torus 2×2×2, {lname}", fontsize=11, color=INK)
        ax.set_xlabel("Batch size (TP=8)"); ax.set_xticks(batches); ax.set_xlim(-0.5, 19)
        ax.set_ylim(0, ymax)
        ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    axes[0].set_ylabel("Swati hybrid speedup over best baseline (×)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.suptitle("Torus: Swati vs the best baseline (dashed = o_proj, solid = down_proj)", y=1.11, fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "torus_batch_sweep.png"), bbox_inches="tight")
    plt.close(fig)

    # ---- figure: mesh vs torus speedup, 8B down_proj
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, lname in zip(axes, links):
        ax.axhline(1.0, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
        for topo, c, m in (("mesh", "#6250d6", "D"), ("torus", "#1baf7a", "^")):
            ys = curves[(topo, lname, "llama-3.1-8b", "down_proj")]
            ax.plot(batches, ys, color=c, marker=m, markersize=7, linewidth=2, label=f"{topo}")
            dy = 7 if topo == "torus" else -7
            ax.annotate(f"{ys[0]:.1f}×", (1, ys[0]), xytext=(-8, dy), textcoords="offset points", ha="right",
                        va="center", fontsize=8, color=INK)
            ax.annotate(f"{ys[-1]:.1f}×", (16, ys[-1]), xytext=(8, dy), textcoords="offset points",
                        va="center", fontsize=8, color=INK)
        ax.set_title(lname, fontsize=11, color=INK)
        ax.set_xlabel("Batch size (TP=8)"); ax.set_xticks(batches); ax.set_xlim(-2, 19)
        ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    axes[0].set_ylabel("Swati hybrid speedup over best baseline (×)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.suptitle("Full mesh vs TPU-style torus, Llama-3.1-8B down_proj", y=1.11, fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "mesh_vs_torus.png"), bbox_inches="tight")
    plt.close(fig)
    return rows


if __name__ == "__main__":
    rows = main()
    print("wrote results/torus_*, mesh_vs_torus.png")
