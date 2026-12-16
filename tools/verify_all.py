"""One command that re-checks every result in the project.

Each check is derived independently of the experiment scripts (hand formulas,
source numbers, re-computation from scratch) and prints PASS/FAIL.
Run from the repo root:  python3 tools/verify_all.py
"""
import csv, math, os, random, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from swati.platform import CALIBRATED, LOW_BW_GBPS, MAIN_LABEL, LOW_LABEL, PLATFORMS
from swati.workloads import row_parallel_gemms
from swati.tiles import tile_schedule
from swati import schemes as S
from swati.des import Sim, TorusNet, torus_dims

R = os.path.join(ROOT, "results")
fails = []


n_checks = 0


def check(ok, msg):
    global n_checks
    n_checks += 1
    print(("PASS  " if ok else "FAIL  ") + msg)
    if not ok:
        fails.append(msg)


def sub(cmd, cwd=ROOT):
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def rows(name):
    return list(csv.DictReader(open(os.path.join(R, name))))


def chips(model, layer, tp, batch, plat):
    g = row_parallel_gemms(model, tp, batch)[layer]
    return g, [tile_schedule(g, plat)] * tp


print("== 1. Calibration inputs match the SiFAR paper text (arXiv 2607.08973) ==")
from swati import calibrate as C
SOURCE = {"oneshot TP2 total": 3.36, "oneshot TP4 total": 4.66, "oneshot TP4 no barriers": 2.33,
          "oneshot TP8 data transfer": 4.01, "twoshot TP8 total": 5.11, "twoshot TP8 barriers": 3.15,
          "twoshot TP8 data transfer": 1.96, "twoshot TP4 total": 4.38}
tg = {lab: m for lab, m, *_ in C.targets(False)}
check(all(abs(tg.get(k, -1) - v) < 1e-9 for k, v in SOURCE.items()) and len(tg) == 8,
      "8 calibration targets equal the numbers quoted in SiFAR Sec. 1/3.2/3.3/6.1")
check(C.SIFAR_MEASURED == {2: 2.36, 4: 2.39, 8: 2.44}, "out-of-sample SiFAR latencies equal SiFAR Sec. 6.1")
H100 = os.path.join(ROOT, "zaratan", "results", "H100")
p, jrows, rms = C.fit_joint(H100)
check(all(abs(getattr(p, k) - getattr(CALIBRATED, k)) / max(getattr(CALIBRATED, k), 1) < 0.03
          for k in ("link_lat_ns", "mem_lat_ns", "link_gbps", "poll_ns", "flag_ns_per_peer")),
      f"joint re-fit (SiFAR + Zaratan H100) reproduces the CALIBRATED constants within 3% (RMS {rms*100:.1f}%)")
h = [(m, v) for lab, m, v in jrows if lab.startswith("H100") and "flag" not in lab]
check(len(h) == 20 and all(abs(v - m) / m < 0.25 for m, v in h),
      f"model within 25% of all 20 measured H100 All-Reduce points (worst {max(abs(v-m)/m for m, v in h)*100:.0f}%)")

print("\n== 2. Tile order/timing vs SCALE-Sim ==")
code, out = sub([sys.executable, "tools/validate_tiles.py"])
check(code == 0 and out.count("'every_tile_matches': True") == 4, "closed-form tile schedule matches SCALE-Sim on 4 shapes")

print("\n== 3. Experiments 1-3 audit (hand formulas, bytes, breakdowns, bounds) ==")
code, out = sub([sys.executable, "tools/audit_exp123.py"])
check(code == 0 and "FAILURES: 0" in out, "tools/audit_exp123.py reports 0 failures")

print("\n== 4. Functional correctness (real payloads, order inference, banks) ==")
code, out = sub([sys.executable, "tools/run_functional.py"])
check(code == 0 and "PROBLEMS: none" in out, "0 wrong sums, 0 order errors; 2 banks never overflow (all modes)")
d = open(os.path.join(R, "functional_check.txt")).read()
one_bank = [l.split() for l in d.splitlines() if l.startswith("256x8")]
one_bank = [t for t in one_bank if t[-9] in ("4", "8") and t[-8] == "1"]
check(len(one_bank) == 2 and all(int(t[-4]) > 0 and t[-3] == "NO" for t in one_bank),
      "direct mode with 1 bank does overflow under heavy jitter (so 2 banks are needed)")

print("\n== 5. RTL ==")
code, out = sub([sys.executable, "test_rtl.py"], cwd=os.path.join(ROOT, "hw"))
check(code == 0, "fp32_add within 1 ulp, bf16_mul exact (2,000 vectors each, iverilog)")
code, out = sub([sys.executable, "test_ctrl.py"], cwd=os.path.join(ROOT, "hw"))
check(code == 0 and "controller mismatches: 0" in out,
      "controller RTL matches the reference cycle by cycle (N=2/4/8, 15 random runs, local+peer same-cycle cases)")
code, out = sub([sys.executable, "test_ctrl.py", "--mutant"], cwd=os.path.join(ROOT, "hw"))
check(code == 0 and "mutant mismatches:" in out,
      "the controller test catches the original bug re-injected (slot completes at N-1 contributions)")

print("\n== 6. Results CSVs are current (random rows recomputed from scratch) ==")
random.seed(0)
BASE = ["oneshot", "twoshot", "sifar", "recursive-doubling", "ll128-push", "rocc/t3-ring", "fused-tile-flag"]
ok = True
for r in random.sample(rows("exp3_batch_sweep.csv"), 8):
    pl = PLATFORMS[r["platform"]]
    g, ch = chips(r["model"], 1, 8, int(r["batch"]), pl)
    best = min(S.SCHEMES[s](pl, ch).exposed_ns for s in BASE) / 1e3
    hy = S.swati_hybrid(pl, ch).exposed_ns / 1e3
    ok &= abs(best - float(r["best_baseline_us"])) < 2e-3 and abs(hy - float(r["swati_hybrid_us"])) < 2e-3
check(ok, "exp3_batch_sweep.csv: 8 random rows recomputed")
ok = True
for r in random.sample(rows("torus_batch_sweep.csv"), 8):
    pl = PLATFORMS[r["link"]].with_(topology=r["topology"])
    g, ch = chips(r["model"], 0 if r["layer"] == "o_proj" else 1, 8, int(r["batch"]), pl)
    best = min(S.SCHEMES[s](pl, ch).exposed_ns for s in BASE) / 1e3
    hy = S.swati_hybrid(pl, ch).exposed_ns / 1e3
    ok &= abs(best - float(r["best_baseline_us"])) < 2e-3 and abs(hy - float(r["swati_hybrid_us"])) < 2e-3
check(ok, "torus_batch_sweep.csv: 8 random rows recomputed")

print("\n== 7. Mesh hybrid rule (README: faster mode in 263/288 configurations, worst miss 5.9%) ==")
tot = hit = 0; worst = 0.0
for bw in (5, 10, 20.1, 50, 105.8, 200):
    pl = CALIBRATED.with_(link_gbps=bw)
    for model in ("llama-3.1-8b", "llama-3.1-70b"):
        for li in (0, 1):
            for tp in (2, 4, 8):
                for b in (1, 4, 16, 64):
                    g, ch = chips(model, li, tp, b, pl)
                    a, c = S.swati(pl, ch).exposed_ns, S.swati_twohop(pl, ch).exposed_ns
                    h = S.swati_hybrid(pl, ch).exposed_ns
                    tot += 1; hit += abs(h - min(a, c)) < 1e-6
                    worst = max(worst, h / min(a, c) - 1)
print(f"      measured: {hit}/{tot} configurations, worst miss {worst*100:.1f}%")
check(hit == 263 and tot == 288 and worst <= 0.06, "hybrid rule: 263/288 picks, worst miss <= 6% (as stated in README)")

print("\n== 8. Torus geometry ==")
check(torus_dims(8) == (2, 2, 2) and torus_dims(4) == (2, 2, 1), "TP=8 -> 2x2x2, TP=4 -> 2x2x1")
tn = TorusNet(Sim(), 8, CALIBRATED.with_(topology="torus"))
check(max(tn.hops(0, j) for j in range(8)) == 3 and all(tn.hops(i, i ^ (1 << d)) == 1 for i in range(8) for d in range(3)),
      "2x2x2 diameter is 3 hops; XOR partners are one-hop neighbours")
cyc, i = [0], 0
for _ in range(7):
    i = tn.ring_next(i); cyc.append(i)
check(sorted(cyc) == list(range(8)) and tn.ring_next(cyc[-1]) == 0 and all(tn.hops(a, b) == 1 for a, b in zip(cyc, cyc[1:] + [0])),
      "ring is a Hamiltonian cycle of one-hop neighbours")
pl = CALIBRATED.with_(topology="torus")
g, ch = chips("llama-3.1-8b", 1, 8, 4, pl)
r = S.swati_dim(pl, ch)
check(all(abs(b - 3 * g.out_bytes) < 1 for b in r.bytes_sent), "dimension-wise sends log2(8) x payload per chip")

print("\n== 9. Exp 5 sensitivity ==")
ex5 = rows("exp5_sensitivity.csv")
base_rows = [r for r in ex5 if r["param"] == "link_gbps" and float(r["value"]) == CALIBRATED.link_gbps and r["base"] == MAIN_LABEL]
e3 = {int(r["payload_KB"]): float(r["hybrid_speedup"]) for r in rows("exp3_batch_sweep.csv")
      if r["model"] == "llama-3.1-8b" and r["platform"] == MAIN_LABEL}
check(all(abs(float(r["speedup"]) - e3[int(r["payload_KB"])]) < 0.01 for r in base_rows),
      "Exp 5 at the calibrated point equals Exp 3 at the same payload")
gaps = []
for v in (0, 100, 400, 1600):
    pp = CALIBRATED.with_(poll_ns=v)
    g, ch = chips("llama-3.1-8b", 1, 8, 1, pp)
    gaps.append(S.fused_flag(pp, ch).exposed_ns - S.swati_hybrid(pp, ch).exposed_ns)
check(all(b >= a - 1e-6 for a, b in zip(gaps, gaps[1:])), "Swati's lead over fused push grows with flag-poll time")
pz = CALIBRATED.with_(poll_ns=0, mem_lat_ns=0, flag_ns_per_peer=0, ctrl_bytes=0, link_gbps=100.0)
g, ch = chips("llama-3.1-8b", 1, 8, 1, pz)
check(abs(S.fused_flag(pz, ch).exposed_ns - min(S.swati(pz, ch).exposed_ns, S.swati_twohop(pz, ch).exposed_ns)) < 1e-6,
      "with free flags/memory and zero-byte flags, the advantage disappears exactly")

print("\n== 10. Exp 6 end-to-end ==")
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import exp6_e2e as E6
for model, ref in (("llama-3.1-8b", 8.03e9), ("llama-3.1-70b", 70.55e9)):
    h, f, L, qh, kvh, hd, V = E6.ARCH[model]
    per_layer = E6.layer_weight_bytes(model) * E6.TP / 2 + 2 * h          # + 2 RMSNorm vectors
    total = L * per_layer + 2 * V * h + h                                     # + embed, LM head, final norm
    check(abs(total - ref) / ref < 0.01, f"{model}: modelled parameters {total/1e9:.2f}B vs published {ref/1e9:.2f}B")
r = [x for x in rows("exp6_e2e.csv") if x["topology"] == "mesh" and x["link"] == MAIN_LABEL
     and x["model"] == "llama-3.1-8b" and x["batch"] == "1" and x["context"] == "1024"
     and float(x["other_overhead_us_per_layer"]) == 0][0]
pl = CALIBRATED
w = (4096 * 6144 + 4096 * 4096 + 3 * 4096 * 14336) * 2 / 8 / 2800           # ns per layer
kv = 1 * 1024 * 2 * 1 * 128 * 2 / 2800
ar_b = sum(min(S.SCHEMES[s](pl, chips("llama-3.1-8b", li, 8, 1, pl)[1]).exposed_ns for s in BASE) for li in (0, 1))
ar_s = sum(S.swati_hybrid(pl, chips("llama-3.1-8b", li, 8, 1, pl)[1]).exposed_ns for li in (0, 1))
lm = 128256 * 4096 * 2 / 8 / 2800
tb, ts = (32 * (w + kv + ar_b) + lm) / 1e3, (32 * (w + kv + ar_s) + lm) / 1e3
check(abs(tb - float(r["token_baseline_us"])) < 0.2 and abs(ts - float(r["token_swati_us"])) < 0.2,
      f"hand-computed token time {tb:.1f} / {ts:.1f} us matches CSV {r['token_baseline_us']} / {r['token_swati_us']}")
lo = [float(x["token_latency_reduction_pct"]) for x in rows("exp6_e2e.csv") if x["model"] == "llama-3.1-8b"]
check(0 < min(lo) and max(lo) < 25, f"8B token-latency gains {min(lo):.1f}-{max(lo):.1f}% are the same order as "
      "published GPU results (SiFAR 9-19%, Shen et al. 7-13%)")

print("\n== 11. Hardware cost table is self-consistent ==")
hw = rows("hw_cost.csv")
import re as _re
arr_mm2 = float(_re.search(r"= ([\d.]+) mm\^2 at 45 nm", open(os.path.join(R, "hw_cost.txt")).read()).group(1))
ok = all(abs(float(x["total_mm2"]) / arr_mm2 * 100 - float(x["pct_of_4_arrays"])) < 0.002 for x in hw)
check(ok, f"percent = total / {arr_mm2} mm^2 (four arrays) for every row")
check(max(float(x["pct_of_4_arrays"]) for x in hw) < 1.5, "every mode below 1.5% of four 128x128 arrays (largest 1.498%)")
dim_buf = [x for x in hw if x["mode"].startswith("dimension")][0]
_pend = [int(x) for x in _re.findall(r"yes\s+\d+\s+(\d+)\s*$", open(os.path.join(R, "functional_check_dim.txt")).read(), _re.M)]
check("32-tile" in dim_buf["mode"] and max(_pend) <= 32,
      f"dimension-wise receive buffer (32 tiles) covers the {max(_pend)}-tile peak seen in stress tests")

print("\n== 12. Exp 4 skew ==")
e4 = rows("exp4_skew.csv")
ok = True
for key in {(r["link_gbps"], r["payload_KB"], r["skew_model"], r["skew_us"]) for r in e4}:
    grp = [r for r in e4 if (r["link_gbps"], r["payload_KB"], r["skew_model"], r["skew_us"]) == key]
    sw = [r for r in grp if r["scheme"] == "swati-hybrid"][0]
    best = min(float(r["exposed_p99_us"]) for r in grp if r["scheme"] != "swati-hybrid")
    ok &= float(sw["exposed_p99_us"]) < best
check(ok, "Swati's p99 latency is below every baseline's p99 at every skew level (40 settings)")
from swati.tiles import Tile
pl = CALIBRATED
g, ch = chips("llama-3.1-8b", 1, 8, 1, pl)
late = [[Tile(t.idx, t.ready_ns + (3000.0 if i == 0 else 0.0), t.nbytes) for t in ch[0]] for i in range(8)]
r = S.sifar(pl, late)
check(max(r.extra["retries"]) <= 1, "SiFAR model retries at most once per chip under skew (no blind retry storms)")

print("\n== 13. Ablation and break-even ==")
ab = rows("ablation.csv")
ok = True
for key in {(r["link_gbps"], r["payload_KB"]) for r in ab}:
    v = [float(r["exposed_us"]) for r in ab if (r["link_gbps"], r["payload_KB"]) == key]
    ok &= all(b <= a + 1e-9 for a, b in zip(v, v[1:]))
check(ok, "each ablation step is never slower than the previous one")
for r in [x for x in ab if x["step"].startswith("E")]:
    bw = float(r["link_gbps"]); pl = CALIBRATED.with_(link_gbps=bw)
    g, ch = chips("llama-3.1-8b", 1, 8, 1 if r["payload_KB"] == "8" else 4, pl)
    best = min(S.swati(pl, ch).exposed_ns, S.swati_twohop(pl, ch).exposed_ns) / 1e3
    ok &= abs(best - float(r["exposed_us"])) < 2e-3
check(ok, "last ablation step equals Swati's best mode exactly")
ok = True
for r in [x for x in ab if x["step"].startswith("B")]:
    bw = float(r["link_gbps"]); pl = CALIBRATED.with_(link_gbps=bw)
    g, ch = chips("llama-3.1-8b", 1, 8, 1 if r["payload_KB"] == "8" else 4, pl)
    ok &= abs(S.fused_flag(pl, ch).exposed_ns / 1e3 - float(r["exposed_us"])) < 2e-3
check(ok, "ablation step B equals the fused tile push + flags baseline exactly")
be = rows("break_even.csv")
check(all(float(r["poll_ns_for_1.10x"]) <= float(r["poll_ns_for_1.25x"]) <= float(r["poll_ns_for_1.5x"]) for r in be),
      "break-even poll costs increase with the required speedup")

print("\n== 14. Usefulness ==")
for model, ref, tied in (("llama-3.2-1b", 1.236e9, True), ("llama-3.2-3b", 3.213e9, True),
                         ("llama-3.1-405b", 405.85e9, False)):
    h, f, L, qh, kvh, hd, V = E6.ALL_ARCH[model]
    per_layer = h * (qh + 2 * kvh) * hd + qh * hd * h + 3 * h * f + 2 * h
    total = L * per_layer + (1 if tied else 2) * V * h + h
    check(abs(total - ref) / ref < 0.01, f"{model}: modelled parameters {total/1e9:.2f}B vs published {ref/1e9:.2f}B")
um = rows("useful_models.csv")
for lk in {r["link"] for r in um}:
    red = [float(r["reduction_pct"]) for r in um if r["link"] == lk]
    check(all(a >= b for a, b in zip(red, red[1:])), f"token-latency gain shrinks as models grow ({lk})")
ut = rows("useful_tp_scaling.csv")
check(all(r["token_baseline_us"] == r["token_swati_us"] for r in ut if r["tp"] == "1"),
      "TP=1 has no All-Reduce, so Swati and baseline are identical")

print("\n== 15. Energy ==")
en = rows("energy.csv")
check(all(r["swati_mode"] == r["fused_mode"] for r in en), "energy compares both designs in the same mode")
check(all(int(r["wire_bytes_fused"]) - int(r["wire_bytes_swati"]) == 64 * int(r["flags_per_chip"]) for r in en),
      "the only extra wire bytes in the fused design are its 64 B flags")

print("\n== 16. Paper ==")
tv = rows("tpu_v4_point.csv")
check(len(tv) == 10 and all(float(r["speedup"]) > 1 for r in tv), "TPU v4-like design point exists and Swati wins in every case")
code, out = sub([sys.executable, os.path.join("paper", "build_assets.py")])
check(code == 0 and "numbers written" in out,
      "every number and figure in the paper regenerates from the results, and all of its asserts pass")

print(f"\nTOTAL CHECKS: {n_checks}   TOTAL FAILURES: {len(fails)}")
for f in fails:
    print("  -", f)
sys.exit(1 if fails else 0)
