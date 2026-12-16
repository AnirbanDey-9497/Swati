"""Experiments 1-3 from the Swati proposal.

Exp 1  Latency breakdown at TP=8 for 8/16/32 KB payloads (stacked by sync,
       transfer, memory, reduction).
Exp 2  TP scaling (2, 4, 8): All-Reduce latency, and bytes sent per chip.
Exp 3  Batch-size sweep (1-16) at TP=8: Swati's speedup over the best
       realizable baseline, for direct push alone and for the hybrid.

All schemes share the platform calibrated jointly to SiFAR's 8xH200 numbers and
Zaratan H100 measurements (swati.platform.CALIBRATED), plus a low-bandwidth
stress case (LOW_BW, 20 GB/s).
"Exposed latency" = time from the last chip finishing its GEMM to every chip
holding the reduced output.
"""
import csv, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from swati.platform import CALIBRATED, LOW_BW, MAIN_LABEL, LOW_LABEL, PLATFORMS
from swati.workloads import row_parallel_gemms
from swati.tiles import tile_schedule
from swati import schemes as S

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(OUT, exist_ok=True)

BASELINES = ["oneshot", "twoshot", "sifar", "recursive-doubling", "ll128-push", "rocc/t3-ring", "fused-tile-flag"]
SWATI = ["swati", "swati-2hop", "swati-hybrid"]
LABEL = {"oneshot": "Oneshot", "twoshot": "Twoshot", "sifar": "SiFAR-style",
         "recursive-doubling": "Recursive doubling", "ll128-push": "Flag-in-data push (LL128)",
         "rocc/t3-ring": "RoCC/T3-style ring", "fused-tile-flag": "Fused tile push + flags (FLUX/TileLink-style)", "sifar+switch": "SiFAR + in-switch (ref.)",
         "swati": "Swati direct", "swati-2hop": "Swati two-hop", "swati-hybrid": "Swati hybrid",
         "ideal": "Ideal bound"}
CATS = ["sync", "transfer", "memory", "reduction"]
CAT_LABEL = {"sync": "Synchronization", "transfer": "Transfer (incl. link queueing)",
             "memory": "Memory", "reduction": "Reduction"}
MUTED_REF = "#8a8984"
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
CAT_COLOR = dict(zip(CATS, PAL[:4]))
# colour follows the scheme (validated 8-slot categorical palette, fixed order)
SCH_COLOR = {"oneshot": PAL[0], "twoshot": PAL[1], "sifar": PAL[2], "rocc/t3-ring": PAL[3],
             "recursive-doubling": PAL[4], "ll128-push": PAL[5], "swati": PAL[6],
             "swati-2hop": PAL[6], "swati-hybrid": PAL[6], "fused-tile-flag": PAL[7], "ideal": MUTED_REF}
SCH_MARK = {"oneshot": "o", "twoshot": "s", "sifar": "^", "rocc/t3-ring": "D",
            "recursive-doubling": "v", "ll128-push": "X", "swati": "P", "swati-2hop": "*",
            "swati-hybrid": "P", "fused-tile-flag": "h", "ideal": "_"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e6e5df"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "white",
                     "axes.facecolor": "white", "savefig.dpi": 200})


def chips_for(g, plat):
    t = tile_schedule(g, plat)
    return [t for _ in range(g.tp)]


def run_all(g, plat, schemes):
    ch = chips_for(g, plat)
    return {s: S.SCHEMES[s](plat, ch) for s in schemes}


def write_csv(name, header, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


# ------------------------------------------------------------------ Exp 1
def exp1(plat=CALIBRATED, tag=""):
    schemes = BASELINES + ["swati", "swati-2hop", "swati-hybrid", "ideal", "sifar+switch"]
    rows, data = [], {}
    for batch in (1, 2, 4):
        g = row_parallel_gemms("llama-3.1-8b", 8, batch)[1]           # down_proj
        res = run_all(g, plat, schemes)
        data[g.out_bytes] = res
        for s, r in res.items():
            rows.append([g.out_bytes // 1024, s, r.extra.get("mode", ""), round(r.exposed_ns / 1e3, 3)]
                        + [round(r.breakdown[c] / 1e3, 3) for c in CATS])
    write_csv(f"exp1_breakdown{tag}.csv", ["payload_KB", "scheme", "hybrid_mode", "exposed_us"]
              + [c + "_us" for c in CATS], rows)

    show = BASELINES + ["swati", "swati-2hop", "ideal", "sifar+switch"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.6), sharey=True)
    xmax = max(data[k][s].exposed_ns for k in data for s in show) / 1e3 * 1.2
    for ax, (kb, res) in zip(axes, sorted(data.items())):
        pick = "swati" if res["swati-hybrid"].extra["mode"] == "direct" else "swati-2hop"
        y = list(range(len(show)))[::-1]
        for yi, s in zip(y, show):
            left = 0.0
            for c in CATS:
                w = res[s].breakdown[c] / 1e3
                if w > 0:
                    ax.barh(yi, w, left=left, height=0.62, color=CAT_COLOR[c], edgecolor="white", linewidth=2)
                left += w
            txt = f"{res[s].exposed_ns/1e3:.2f}" + ("  ◀ hybrid" if s == pick else "")
            ax.text(res[s].exposed_ns / 1e3 + xmax * 0.015, yi, txt, va="center", fontsize=9, color=INK)
        ax.set_yticks(y, [LABEL[s] for s in show])
        ax.set_xlim(0, xmax)
        ax.set_title(f"{kb // 1024} KB payload", color=INK, fontsize=11)
        ax.set_xlabel("Exposed All-Reduce latency (µs)")
        ax.grid(axis="x", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=CAT_COLOR[c]) for c in CATS]
    fig.legend(handles, [CAT_LABEL[c] for c in CATS], loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(f"Exp 1: latency breakdown, Llama-3.1-8B down_proj, TP=8, link {plat.link_gbps:.0f} GB/s"
                 "   (◀ = mode the hybrid picks; in-switch bar needs NVSwitch)", y=1.08, fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"exp1_breakdown{tag}.png"), bbox_inches="tight")
    plt.close(fig)
    return data


# ------------------------------------------------------------------ Exp 2
def exp2(plat=CALIBRATED, tag=""):
    schemes = BASELINES + SWATI + ["ideal"]
    rows, res = [], {}
    for model in ("llama-3.1-8b", "llama-3.1-70b"):
        for tp in (2, 4, 8):
            g = row_parallel_gemms(model, tp, 1)[1]
            r = run_all(g, plat, schemes)
            res[(model, tp)] = r
            for s in schemes:
                rows.append([model, tp, g.out_bytes // 1024, s, r[s].extra.get("mode", ""),
                             round(r[s].exposed_ns / 1e3, 3), round(sum(r[s].bytes_sent) / tp / 1024, 1)])
    write_csv(f"exp2_tp_scaling{tag}.csv", ["model", "tp", "payload_KB", "scheme", "hybrid_mode",
                                            "exposed_us", "KB_sent_per_chip"], rows)

    def panel(fig_name, metric, ylabel, title, shown, styles=None):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
        for ax, model in zip(axes, ("llama-3.1-8b", "llama-3.1-70b")):
            ends = []
            for s in shown:
                ys = [metric(res[(model, tp)][s], tp) for tp in (2, 4, 8)]
                ls = (styles or {}).get(s, "-")
                ax.plot([2, 4, 8], ys, color=SCH_COLOR[s], marker=SCH_MARK[s], markersize=8,
                        linewidth=2, linestyle=ls, label=LABEL[s])
                ends.append((ys[-1], s))
            # stagger end labels that would collide
            ends.sort()
            span = max(e for e, _ in ends) or 1
            last_y = None; off = 0
            for e, s in ends:
                off = off + 1 if last_y is not None and abs(e - last_y) < 0.035 * span else 0
                ax.annotate(f"{e:.1f}", (8, e), xytext=(6 + 24 * off, 0), textcoords="offset points",
                            va="center", fontsize=8, color=INK)
                last_y = e
            kb = row_parallel_gemms(model, 8, 1)[1].out_bytes // 1024
            ax.set_title(f"{model} ({kb} KB payload)", fontsize=11, color=INK)
            ax.set_xticks([2, 4, 8]); ax.set_xlabel("Tensor-parallel degree")
            ax.set_xlim(1.6, 9.8)
            ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
        axes[0].set_ylabel(ylabel)
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.10))
        fig.suptitle(title, y=1.17, fontsize=11, color=INK)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, fig_name), bbox_inches="tight")
        plt.close(fig)

    panel(f"exp2_latency_vs_tp{tag}.png", lambda r, tp: r.exposed_ns / 1e3, "Exposed latency (µs)",
          f"Exp 2a: All-Reduce latency vs TP degree (batch 1, link {plat.link_gbps:.0f} GB/s)",
          BASELINES + ["swati-hybrid", "ideal"])
    panel(f"exp2_bytes_vs_tp{tag}.png", lambda r, tp: sum(r.bytes_sent) / tp / 1024, "KB sent per chip",
          "Exp 2b: link traffic per chip vs TP degree (batch 1)",
          ["oneshot", "twoshot", "recursive-doubling", "ll128-push", "rocc/t3-ring", "swati", "swati-2hop"],
          styles={"swati-2hop": (0, (4, 2))})
    return res


# ------------------------------------------------------------------ Exp 3
def exp3():
    batches = [1, 2, 4, 8, 12, 16]
    plats = PLATFORMS
    rows, curves = [], {}
    for pname, plat in plats.items():
        for model in ("llama-3.1-8b", "llama-3.1-70b"):
            sp = {"swati": [], "swati-hybrid": []}
            for b in batches:
                g = row_parallel_gemms(model, 8, b)[1]
                r = run_all(g, plat, BASELINES + SWATI + ["ideal"])
                best = min(BASELINES, key=lambda s: r[s].exposed_ns)
                for v in sp:
                    sp[v].append(r[best].exposed_ns / r[v].exposed_ns)
                oracle = min(r["swati"].exposed_ns, r["swati-2hop"].exposed_ns)
                rows.append([pname, model, b, g.out_bytes // 1024, best, round(r[best].exposed_ns / 1e3, 3),
                             round(r["swati"].exposed_ns / 1e3, 3), round(r["swati-2hop"].exposed_ns / 1e3, 3),
                             round(r["swati-hybrid"].exposed_ns / 1e3, 3), r["swati-hybrid"].extra["mode"],
                             "yes" if abs(r["swati-hybrid"].exposed_ns - oracle) < 1e-6 else "no",
                             round(r["ideal"].exposed_ns / 1e3, 3),
                             round(r[best].exposed_ns / r["swati-hybrid"].exposed_ns, 2)])
            curves[(pname, model)] = sp
    write_csv("exp3_batch_sweep.csv",
              ["platform", "model", "batch", "payload_KB", "best_baseline", "best_baseline_us",
               "swati_direct_us", "swati_2hop_us", "swati_hybrid_us", "hybrid_mode",
               "hybrid_picked_faster_mode", "ideal_us", "hybrid_speedup"], rows)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    mcol = {"llama-3.1-8b": "#2a78d6", "llama-3.1-70b": "#eb6834"}
    mmark = {"llama-3.1-8b": "o", "llama-3.1-70b": "s"}
    ymax = max(max(v) for c in curves.values() for v in c.values()) * 1.15
    for ax, pname in zip(axes, plats):
        ax.axhline(1.0, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
        ax.text(9.6, 1.08, "break-even", va="bottom", ha="center", fontsize=8, color=MUTED)
        for model in ("llama-3.1-8b", "llama-3.1-70b"):
            for v, ls, lw in (("swati-hybrid", "-", 2), ("swati", (0, (2, 2)), 1.5)):
                ys = curves[(pname, model)][v]
                ax.plot(batches, ys, color=mcol[model], marker=mmark[model] if v == "swati-hybrid" else None,
                        markersize=8, linewidth=lw, linestyle=ls,
                        label=f"{model}, {'hybrid' if v == 'swati-hybrid' else 'direct only'}")
                if v == "swati-hybrid":
                    dy = 7 if model == "llama-3.1-70b" else -7
                    for b, y in zip(batches, ys):
                        if b in (1, 16):
                            ax.annotate(f"{y:.1f}×", (b, y), xytext=(-10 if b == 1 else 10, dy),
                                        textcoords="offset points", ha="right" if b == 1 else "left",
                                        va="center", fontsize=8, color=INK)
        ax.set_title(pname, fontsize=11, color=INK)
        ax.set_xlabel("Batch size (TP=8)"); ax.set_xticks(batches); ax.set_xlim(-1.5, 18.5)
        ax.set_ylim(0, ymax)
        ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    axes[0].set_ylabel("Speedup over best baseline (×)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.suptitle("Exp 3: Swati vs the best baseline as batch (payload) grows; dashed = direct push only",
                 y=1.11, fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "exp3_batch_sweep.png"), bbox_inches="tight")
    plt.close(fig)
    return rows


if __name__ == "__main__":
    for f in os.listdir(OUT):
        if f.startswith(("exp1_", "exp2_", "exp3_")):
            os.remove(os.path.join(OUT, f))
    exp1(); exp1(LOW_BW, tag="_lowbw")
    exp2(); exp2(LOW_BW, tag="_lowbw")
    exp3()
    print("wrote results/exp1_*, exp2_*, exp3_*")
