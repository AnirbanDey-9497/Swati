"""What Swati's faster All-Reduce buys, in units a system designer cares about.

1. Model sweep: token-latency reduction for Llama 1B, 3B, 8B, 70B, 405B
   (TP=8, batch 1, context 4K, mesh, calibrated and low-bandwidth platforms).
2. TP scaling: decode time per token at TP 1, 2, 4, 8, 16 (batch 1, context
   4K, mesh, both platforms). Does adding chips keep helping?
3. Iso-latency batch: for a latency target equal to the baseline's token time
   at batch b, the largest batch Swati can serve within the same target
   (Llama-3.1-8B, TP=8, calibrated platform, context 4K).
4. Reasoning response: seconds saved on a 10,000-token response (batch 1,
   average context 8K), TP=8.
Same token model as Exp 6 (HBM-bound weights + KV cache + exposed All-Reduces;
no other per-layer overhead, so gains are upper bounds).
"""
import csv, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from swati.platform import CALIBRATED, LOW_BW_GBPS, MAIN_LABEL, LOW_LABEL
from exp6_e2e import token_time, OUT, INK, MUTED, GRID

LINKS = {MAIN_LABEL: CALIBRATED.link_gbps, LOW_LABEL: LOW_BW_GBPS}
MODELS = ["llama-3.2-1b", "llama-3.2-3b", "llama-3.1-8b", "llama-3.1-70b", "llama-3.1-405b"]


def main():
    lines = []
    # 1. models
    m_rows = []
    for lname, bw in LINKS.items():
        plat = CALIBRATED.with_(link_gbps=bw)
        for m in MODELS:
            r = token_time(m, 1, 4096, plat, tp=8)
            m_rows.append([lname, m, round(r["t_base"] / 1e3, 1), round(r["t_sw"] / 1e3, 1),
                           round(100 * (1 - r["t_sw"] / r["t_base"]), 1), round(100 * r["ar_base"] / r["t_base"], 1)])
    with open(os.path.join(OUT, "useful_models.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["link", "model", "token_baseline_us", "token_swati_us", "reduction_pct", "allreduce_share_pct"])
        w.writerows(m_rows)
    lines.append("1. Token-latency reduction by model (TP=8, batch 1, context 4K, mesh)")
    for r in m_rows:
        lines.append(f"   {r[0]:24s} {r[1]:15s} {r[2]:8.1f} -> {r[3]:8.1f} us   -{r[4]:4.1f}%   (All-Reduce {r[5]:4.1f}% of baseline)")

    # 2. TP scaling
    t_rows = {}
    for lname, bw in LINKS.items():
        plat = CALIBRATED.with_(link_gbps=bw)
        for m in ("llama-3.1-8b", "llama-3.1-70b"):
            for tp in (1, 2, 4, 8, 16):
                r = token_time(m, 1, 4096, plat, tp=tp)
                t_rows[(lname, m, tp)] = (r["t_base"] / 1e3, r["t_sw"] / 1e3)
    with open(os.path.join(OUT, "useful_tp_scaling.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["link", "model", "tp", "token_baseline_us", "token_swati_us"])
        for (l, m, tp), (b, s) in t_rows.items():
            w.writerow([l, m, tp, round(b, 1), round(s, 1)])
    lines.append("\n2. TP scaling, time per token (us), batch 1, context 4K, full mesh")
    for (l, m, tp), (b, s) in t_rows.items():
        lines.append(f"   {l:24s} {m:15s} TP={tp:2d}  baseline {b:8.1f}  Swati {s:8.1f}")
    for lname in LINKS:
        for m in ("llama-3.1-8b", "llama-3.1-70b"):
            bb = min((t_rows[(lname, m, tp)][0], tp) for tp in (1, 2, 4, 8, 16))
            ss = min((t_rows[(lname, m, tp)][1], tp) for tp in (1, 2, 4, 8, 16))
            lines.append(f"   best TP for {m} at {lname}: baseline TP={bb[1]} ({bb[0]:.0f} us), Swati TP={ss[1]} ({ss[0]:.0f} us)")

    # 3. iso-latency batch
    plat = CALIBRATED
    batches = list(range(1, 65))
    tb = {b: token_time("llama-3.1-8b", b, 4096, plat, tp=8) for b in batches}
    iso = []
    for b in (4, 8, 16, 32):
        target = tb[b]["t_base"]
        best = max(x for x in batches if tb[x]["t_sw"] <= target)
        iso.append([b, round(target / 1e3, 1), best])
    lines.append(f"\n3. Iso-latency batch (Llama-3.1-8B, TP=8, {MAIN_LABEL}, context 4K)")
    for b, t, s in iso:
        lines.append(f"   baseline batch {b:2d} -> {t:7.1f} us/token; Swati serves batch {s:2d} within the same latency "
                     f"({s / b:.1f}x the requests)")

    # 4. reasoning response
    lines.append("\n4. A 10,000-token reasoning response (batch 1, avg context 8K, TP=8, mesh)")
    for lname, bw in LINKS.items():
        plat = CALIBRATED.with_(link_gbps=bw)
        for m in ("llama-3.1-8b", "llama-3.1-70b"):
            r = token_time(m, 1, 8192, plat, tp=8)
            lines.append(f"   {lname:24s} {m:15s} {r['t_base'] * 1e4 / 1e9:5.2f} s -> {r['t_sw'] * 1e4 / 1e9:5.2f} s "
                         f"(saves {(r['t_base'] - r['t_sw']) * 1e4 / 1e9:.2f} s)")
    txt = "\n".join(lines) + "\n"
    open(os.path.join(OUT, "useful_summary.txt"), "w").write(txt)
    print(txt)

    # figure: TP scaling
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "savefig.dpi": 200})
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2))
    for ax, (lname, m) in zip(axes, [(l, m) for m in ("llama-3.1-8b", "llama-3.1-70b") for l in LINKS]):
        tps = [1, 2, 4, 8, 16]
        b = [t_rows[(lname, m, t)][0] for t in tps]; s = [t_rows[(lname, m, t)][1] for t in tps]
        ax.plot(tps, b, "-o", color="#e34948", lw=2, ms=5, label="Best baseline")
        ax.plot(tps, s, "-o", color="#6250d6", lw=2, ms=5, label="Swati hybrid")
        ax.set_xscale("log", base=2); ax.set_xticks(tps, [str(t) for t in tps])
        ax.set_yscale("log")
        ax.set_xlabel("Tensor-parallel degree"); ax.set_ylabel("Time per token (µs)")
        ax.set_title(f"{m}, {lname}", fontsize=9, loc="left")
        ax.annotate(f"{b[-1]:.0f}", (16, b[-1]), xytext=(6, 4), textcoords="offset points", fontsize=8, color=INK)
        ax.annotate(f"{s[-1]:.0f}", (16, s[-1]), xytext=(6, -10), textcoords="offset points", fontsize=8, color=INK)
        ax.set_xlim(0.8, 24)
        ax.grid(color=GRID, lw=0.6, which="both"); ax.set_axisbelow(True)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0.01, 0.92), fontsize=9)
    fig.suptitle("Does adding chips keep helping? Decode time per token vs TP degree "
                 "(batch 1, context 4K, full mesh)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.85))
    fig.savefig(os.path.join(OUT, "useful_tp_scaling.png"))


if __name__ == "__main__":
    main()
