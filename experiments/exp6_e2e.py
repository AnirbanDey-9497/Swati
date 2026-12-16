"""Experiment 6: end-to-end decode time per token.

Per chip, per transformer layer (TP=8, Megatron-style sharding):
  * every weight matrix of the layer (QKV, O, gate+up, down), 1/TP of it,
    streamed from HBM -- decode GEMMs are memory-bound;
  * this chip's share of the KV cache (batch x context x 2 x kv_heads/TP x
    head_dim x 2 B), also streamed from HBM;
  * the exposed latency of the two TP All-Reduces (after o_proj and after
    down_proj), from the same simulator as Exp 1-5;
  * an optional fixed per-layer overhead (norms, RoPE, softmax, scheduling).
Plus the LM head (vocab x hidden / TP from HBM) once per token.

Token time = n_layers x layer time + LM head. The gain from Swati is the change
in token time when every All-Reduce uses Swati hybrid instead of the best
baseline for that All-Reduce (chosen per All-Reduce, i.e. generous to
baselines).

What this leaves out (each makes the reported gain an upper bound):
  * time a real chip spends on non-GEMM work, unless the overhead knob is set;
  * HBM bandwidth that Swati's pushes and accumulators might take from the
    weight stream during the GEMM (Swati's traffic is <0.1% of weight bytes).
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
from exp123 import BASELINES, OUT, INK, MUTED, GRID

ARCH = {  # hidden, intermediate, layers, q_heads, kv_heads, head_dim, vocab
    "llama-3.1-8b": (4096, 14336, 32, 32, 8, 128, 128256),
    "llama-3.1-70b": (8192, 28672, 80, 64, 8, 128, 128256),
}
EXTRA_ARCH = {  # used by exp_usefulness.py; 1B/3B tie the embedding and LM head
    "llama-3.2-1b": (2048, 8192, 16, 32, 8, 64, 128256),
    "llama-3.2-3b": (3072, 8192, 28, 24, 8, 128, 128256),
    "llama-3.1-405b": (16384, 53248, 126, 128, 8, 128, 128256),
}
ALL_ARCH = {**ARCH, **EXTRA_ARCH}
TP = 8
B2 = 2  # BF16


def layer_weight_bytes(model, tp=TP):
    """Per-chip weight bytes of one layer. KV-head projections are replicated
    when TP exceeds the number of KV heads."""
    h, f, _, qh, kvh, hd, _ = ALL_ARCH[model]
    q = h * qh * hd / tp
    kv = h * 2 * hd * max(kvh / tp, 1)
    o = qh * hd * h / tp
    mlp = 3 * h * f / tp
    return (q + kv + o + mlp) * B2


def kv_bytes(model, batch, ctx, tp=TP):
    _, _, _, _, kvh, hd, _ = ALL_ARCH[model]
    return batch * ctx * 2 * max(1, kvh // tp) * hd * B2


def token_time(model, batch, ctx, plat, overhead_ns=0.0, tp=TP):
    h, _, L, _, _, _, vocab = ALL_ARCH[model]
    hbm = plat.hbm_gbps
    t_w = layer_weight_bytes(model, tp) / hbm
    t_kv = kv_bytes(model, batch, ctx, tp) / hbm
    ar_base, ar_sw, picks = 0.0, 0.0, []
    for g in (row_parallel_gemms(model, tp, batch) if tp > 1 else []):
        ch = [tile_schedule(g, plat)] * tp
        base = {s: S.SCHEMES[s](plat, ch).exposed_ns for s in BASELINES}
        best = min(base, key=base.get)
        ar_base += base[best]
        ar_sw += S.swati_hybrid(plat, ch).exposed_ns
        picks.append(best)
    lm = vocab * h * B2 / tp / hbm
    t_base = L * (t_w + t_kv + ar_base + overhead_ns) + lm
    t_sw = L * (t_w + t_kv + ar_sw + overhead_ns) + lm
    return dict(t_base=t_base, t_sw=t_sw, ar_base=L * ar_base, ar_sw=L * ar_sw,
                compute=L * (t_w + t_kv) + lm, picks="/".join(picks))


def main():
    rows = []
    links = {MAIN_LABEL: CALIBRATED.link_gbps, LOW_LABEL: LOW_BW_GBPS}
    for topo in ("mesh", "torus"):
        for lname, bw in links.items():
            plat = CALIBRATED.with_(link_gbps=bw, topology=topo)
            for model in ARCH:
                for batch in (1, 4, 16):
                    for ctx in (1024, 8192):
                        for ovh in (0.0, 2000.0):
                            r = token_time(model, batch, ctx, plat, ovh)
                            rows.append([topo, lname, model, batch, ctx, ovh / 1e3,
                                         round(r["compute"] / 1e3, 1), round(r["ar_base"] / 1e3, 1),
                                         round(r["ar_sw"] / 1e3, 1), round(r["t_base"] / 1e3, 1),
                                         round(r["t_sw"] / 1e3, 1),
                                         round(100 * r["ar_base"] / r["t_base"], 1),
                                         round(100 * (1 - r["t_sw"] / r["t_base"]), 1),
                                         round(r["t_base"] / r["t_sw"], 3), r["picks"]])
    hdr = ["topology", "link", "model", "batch", "context", "other_overhead_us_per_layer", "hbm_time_us",
           "allreduce_baseline_us", "allreduce_swati_us", "token_baseline_us", "token_swati_us",
           "allreduce_share_of_baseline_pct", "token_latency_reduction_pct", "token_speedup",
           "best_baseline_o/down"]
    with open(os.path.join(OUT, "exp6_e2e.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(hdr); w.writerows(rows)

    # summary
    with open(os.path.join(OUT, "exp6_summary.txt"), "w") as f:
        for topo in ("mesh", "torus"):
            for lname in links:
                for model in ARCH:
                    sel = [r for r in rows if r[0] == topo and r[1] == lname and r[2] == model]
                    red = [r[12] for r in sel]
                    sh = [r[11] for r in sel]
                    f.write(f"{topo:5s} {lname:24s} {model:14s} token-latency reduction {min(red):5.1f}-{max(red):5.1f}%"
                            f"   (All-Reduce share of baseline token time {min(sh):4.1f}-{max(sh):4.1f}%)\n")
    print(open(os.path.join(OUT, "exp6_summary.txt")).read())

    # figure: stacked token time, mesh, ctx 1024, no overhead
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "savefig.dpi": 200})
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.6))
    C_HBM, C_AR = "#c9c8c2", "#e34948"
    for ax, (model, lname) in zip(axes, [(m, l) for m in ARCH for l in links]):
        sel = [r for r in rows if r[0] == "mesh" and r[1] == lname and r[2] == model and r[4] == 1024 and r[5] == 0]
        x = []
        lab = []
        for i, r in enumerate(sel):
            for j, (tot, ar, nm) in enumerate([(r[9], r[7], "base"), (r[10], r[8], "Swati")]):
                xi = i * 3 + j
                ax.bar(xi, tot - ar, color=C_HBM, width=0.9, edgecolor="white", linewidth=1)
                ax.bar(xi, ar, bottom=tot - ar, color=C_AR if nm == "base" else "#6250d6", width=0.9,
                       edgecolor="white", linewidth=1)
                x.append(xi); lab.append(f"b{r[3]}\n{nm}")
            ax.text(i * 3 + 0.5, r[9] * 1.02, f"-{r[12]:.1f}%", ha="center", fontsize=8, color=INK)
        ax.set_xticks(x, lab, fontsize=7)
        ax.set_title(f"{model}, {lname}", fontsize=9, loc="left")
        ax.set_ylabel("Time per token (µs)")
        ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=C_HBM, label="Weights + KV cache from HBM"),
                            Patch(color=C_AR, label="Exposed All-Reduce, best baseline"),
                            Patch(color="#6250d6", label="Exposed All-Reduce, Swati hybrid")],
                   frameon=False, fontsize=8.5, ncol=3, loc="upper left", bbox_to_anchor=(0.01, 0.93))
    fig.suptitle("Exp 6: decode time per token, TP=8 full mesh, context 1024, no other per-layer overhead "
                 "(upper bound on the gain)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(os.path.join(OUT, "exp6_e2e.png"))


if __name__ == "__main__":
    main()
