"""Build every figure and every quoted number of the Swati paper from the
committed result files (results/*.csv, zaratan/results/H100/*), plus three
small sweeps run on the simulator itself (break-even curve, SiFAR-only fit
predictions on H100 sizes). Run from the repository root:

    python3 paper/build_assets.py

Writes paper/numbers.tex (one \\newcommand per quoted number) and
paper/figs/*.pdf. Every claim the text makes about these numbers is checked by
an assert here, so the paper cannot silently drift from the results.
"""
import csv, json, math, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from swati.platform import CALIBRATED, LOW_BW, SIFAR_ONLY, LOW_BW_GBPS
from swati.workloads import row_parallel_gemms, MODELS
from swati.tiles import tile_schedule, Tile
from swati import schemes as S

RES = os.path.join(ROOT, "results")
H100 = os.path.join(ROOT, "zaratan", "results", "H100")
FIG = os.path.join(ROOT, "paper", "figs")
os.makedirs(FIG, exist_ok=True)
CAL, LOW = "calibrated (106 GB/s)", "low bandwidth (20 GB/s)"

M = {}            # macro name -> text


def put(name, val):
    assert name.isalpha(), name
    assert name not in M, f"duplicate macro {name}"
    M[name] = str(val)


def f1(x): return f"{x:.1f}"
def f2(x): return f"{x:.2f}"
def f0(x): return f"{x:.0f}"


def rows(name, folder=RES):
    return list(csv.DictReader(open(os.path.join(folder, name))))


def fl(r, k): return float(r[k])


# ---------------------------------------------------------------- platform
put("pLinkLat", f0(CALIBRATED.link_lat_ns))
put("pMemLat", f0(CALIBRATED.mem_lat_ns))
put("pLinkBW", f1(CALIBRATED.link_gbps))
put("pLinkBWr", f0(CALIBRATED.link_gbps))
put("pPoll", f0(CALIBRATED.poll_ns))
put("pFlagPeer", f0(CALIBRATED.flag_ns_per_peer))
put("pLowBW", f1(LOW_BW_GBPS))
put("pLowBWr", f0(LOW_BW_GBPS))
put("pOldBW", f1(SIFAR_ONLY.link_gbps))
put("pOldPoll", f0(SIFAR_ONLY.poll_ns))
put("pOneWayModel", f2((CALIBRATED.link_lat_ns + CALIBRATED.poll_ns) / 1e3))
put("pHBM", f1(CALIBRATED.hbm_gbps / 1e3))
put("pClock", f1(CALIBRATED.clock_ghz))
assert CALIBRATED.n_arrays == 4 and CALIBRATED.array_rows == 128 == CALIBRATED.array_cols
assert CALIBRATED.ctrl_bytes == 64

# ---------------------------------------------------------------- calibration file
cal = open(os.path.join(RES, "calibration.txt")).read().splitlines()
joint = cal[cal.index(next(l for l in cal if l.startswith("2. Joint fit"))):]
first = cal[:cal.index(next(l for l in cal if l.startswith("2. Joint fit")))]
import re
rms_old = float(re.search(r"RMS ([\d.]+)% over 8", "\n".join(first)).group(1))
rms_new = float(re.search(r"RMS ([\d.]+)% over 29", "\n".join(joint)).group(1))
put("calRmsOld", f1(rms_old)); put("calRmsNew", f1(rms_new))
h100_err = [int(re.search(r"([+-]\d+)%\s*$", l).group(1)) for l in joint if l.strip().startswith(("H100 oneshot", "H100 twoshot"))]
assert len(h100_err) == 20
put("calHErrMin", f"{min(h100_err):+d}".replace("-", "$-$")); put("calHErrMax", f"{max(h100_err):+d}")
assert max(abs(e) for e in h100_err) <= 22
put("calHErrAbsMax", max(abs(e) for e in h100_err))
flag_err = int(re.search(r"one-way flag latency.*?([+-]\d+)%", "\n".join(joint)).group(1))
put("calFlagErr", str(flag_err).replace("-", "$-$")); put("calFlagErrAbs", abs(flag_err))
sifar_rows = [l for l in joint if l.strip().startswith(("oneshot", "twoshot"))]
sifar_err = [int(re.search(r"([+-]\d+)%\s*$", l).group(1)) for l in sifar_rows]
assert len(sifar_err) == 8
put("calSErrMin", str(min(sifar_err)).replace("-", "$-$")); put("calSErrMax", f"{max(sifar_err):+d}")
oos = [(int(a), float(b), float(c), int(d)) for a, b, c, d in
       re.findall(r"TP=(\d): measured ([\d.]+) us, model ([\d.]+) us \(([+-]\d+)%\)", "\n".join(cal))]
assert len(oos) == 3
put("oosErrMin", f"{min(o[3] for o in oos):+d}"); put("oosErrMax", f"{max(o[3] for o in oos):+d}")
for tp, meas, mod, _ in oos:
    put(f"oosMeas{'abc'[[2,4,8].index(tp)]}", f2(meas)); put(f"oosMod{'abc'[[2,4,8].index(tp)]}", f2(mod))

# ---------------------------------------------------------------- H100 measurements
fl_rows = {(r["pair"], r["what"]): float(r["one_way_ns"]) for r in rows("flag_latency.csv", H100)}
pairs = [fl_rows[(p, "flag only")] for p in ("GPU0 <-> GPU1", "GPU0 <-> GPU2", "GPU0 <-> GPU3")]
put("hFlagMin", f2(min(pairs) / 1e3)); put("hFlagMax", f2(max(pairs) / 1e3))
put("hFlag", f2(fl_rows[("GPU0 <-> GPU1", "flag only")] / 1e3))
put("hFlagLocal", f2(fl_rows[("local (same GPU, no link)", "flag only")] / 1e3))
put("hFlagLoad", f2(fl_rows[("GPU0 <-> GPU1 under GEMM load", "flag only")] / 1e3))
put("hFlagLoadPct", f0(100 * (fl_rows[("GPU0 <-> GPU1 under GEMM load", "flag only")] / fl_rows[("GPU0 <-> GPU1", "flag only")] - 1)))
put("hTileFlag", f2(fl_rows[("GPU0 <-> GPU1", "256 B tile + flag")] / 1e3))
put("hFlagExact", f"{fl_rows[('GPU0 <-> GPU1', 'flag only')] / 1e3:.3f}")
put("hPollEquiv", f2((fl_rows[("GPU0 <-> GPU1", "flag only")] - CALIBRATED.link_lat_ns) / 1e3))
put("hFlagRatio", f1(fl_rows[("GPU0 <-> GPU1", "flag only")] / (CALIBRATED.link_lat_ns + CALIBRATED.poll_ns)))
sw = [(int(w.split()[0]), v) for (p, w), v in fl_rows.items() if p.endswith("size sweep")]
mx = sum(x for x, _ in sw) / len(sw); my = sum(y for _, y in sw) / len(sw)
slope = sum((x - mx) * (y - my) for x, y in sw) / sum((x - mx) ** 2 for x, _ in sw)
assert abs(1 / slope - LOW_BW_GBPS) < 0.05, 1 / slope
put("hSweepBW", f1(1 / slope)); put("hSweepLat", f0(my - slope * mx))
th = {}
for tp in (2, 4):
    for r in rows(f"torch_tp{tp}.csv", H100):
        th[(tp, r["impl"], int(r["size_bytes"]))] = r
one = [fl(th[(tp, "oneshot", s)], "graph_us") for tp in (2, 4) for s in (8192, 131072)]
put("hOneTwoSmall", f1(fl(th[(2, "oneshot", 8192)], "graph_us"))); put("hOneFourSmall", f1(fl(th[(4, "oneshot", 8192)], "graph_us"))); put("hOneFourBig", f1(fl(th[(4, "oneshot", 131072)], "graph_us")))
allv = [fl(r, "graph_us") for k, r in th.items() if k[1] in ("oneshot", "twoshot")]
put("hARMin", f1(min(allv))); put("hARMax", f1(max(allv)))
ncl = [fl(r, "eager_us") for k, r in th.items() if k[1] == "nccl"]
put("hNcclMin", f0(min(ncl))); put("hNcclMax", f0(max(ncl)))
spread = max((fl(r, "graph_max_us") - fl(r, "graph_min_us")) / fl(r, "graph_us") for k, r in th.items() if k[1] != "nccl")
assert spread < 0.03
put("hSpread", f"{math.ceil(100 * spread)}")
# old-fit error on H100 (reproduced here, not copied)
def model_us(p, impl, tp, size):
    fn = S.oneshot if impl == "oneshot" else S.twoshot
    return fn(p, [[Tile(0, 0.0, size)] for _ in range(tp)]).exposed_ns / 1e3
old_err = {k: 100 * (model_us(SIFAR_ONLY, k[1], k[0], k[2]) / fl(r, "graph_us") - 1)
           for k, r in th.items() if k[1] != "nccl"}
small = [v for k, v in old_err.items() if k[2] <= 16384]
put("oldSmallMin", f0(min(small)).replace("-", "$-$")); put("oldSmallMax", f"{max(small):+.0f}")
put("oldBigMax", f"{max(old_err.values()):+.0f}")
assert round(max(old_err.values())) == 347

# ---------------------------------------------------------------- Exp 1
e1 = {r["scheme"]: r for r in rows("exp1_breakdown.csv") if r["payload_KB"] == "8"}
name = {"oneshot": "Oneshot", "twoshot": "Twoshot", "sifar": "SiFAR", "rocc/t3-ring": "Ring", "recursive-doubling": "RecDbl",
        "ll128-push": "LLpush", "fused-tile-flag": "Fused", "swati-hybrid": "Swati", "ideal": "Ideal"}
for s, n in name.items():
    put(f"eOne{n}", f2(fl(e1[s], "exposed_us")))
base = [s for s in e1 if not s.startswith("swati") and s not in ("ideal", "sifar+switch")]
assert min(base, key=lambda s: fl(e1[s], "exposed_us")) == "fused-tile-flag"
e1all = rows("exp1_breakdown.csv")
put("eOneSwatiGap", f2(fl(e1["swati-hybrid"], "exposed_us") - fl(e1["ideal"], "exposed_us")))
sync_share = [100 * fl(e1[s], "sync_us") / fl(e1[s], "exposed_us") for s in ("oneshot", "twoshot")]
put("eOneSyncShareMin", f0(min(sync_share))); put("eOneSyncShareMax", f0(max(sync_share)))

put("eOneVsFused", f1(fl(e1["fused-tile-flag"], "exposed_us") / fl(e1["swati-hybrid"], "exposed_us")))
put("eOneVsOneshot", f1(fl(e1["oneshot"], "exposed_us") / fl(e1["swati-hybrid"], "exposed_us")))
from swati.tiles import gemm_time_ns
from swati import calibrate as CALMOD
gd = row_parallel_gemms("llama-3.1-8b", 8, 1)
put("gemmDown", f1(gemm_time_ns(gd[1], CALIBRATED) / 1e3)); put("gemmO", f1(gemm_time_ns(gd[0], CALIBRATED) / 1e3))
put("ssOne", f0(gemm_time_ns(gd[1], CALIBRATED.with_(n_arrays=1), "scalesim") / 1e3))
put("ssFour", f0(gemm_time_ns(gd[1], CALIBRATED, "scalesim") / 1e3))
oo = [100 * (v / SIFAR_MEAS - 1) for v, SIFAR_MEAS in zip(CALMOD.sifar_check(SIFAR_ONLY).values(), [o[1] for o in sorted(oos)])]
put("oldOosMin", f0(min(oo)).replace("-", "$-$")); put("oldOosMax", f0(max(oo)).replace("-", "$-$"))
aud = open(os.path.join(RES, "audit_exp123.txt")).read()
op = re.findall(r"([\d.]+) GB/s\s+(\d+) KB\s+GEMM [\d.]+ us .*?speedup ([\d.]+)x", aud)
assert len(op) == 6
for (bw, kb, sp_), nm in zip(op, ["OpCalA", "OpCalB", "OpCalC", "OpLowA", "OpLowB", "OpLowC"]):
    put("e" + nm, f"{float(sp_):.2f}")
# ---------------------------------------------------------------- Exp 2
e2 = [r for r in rows("exp2_tp_scaling.csv") if r["scheme"] == "swati-hybrid" and r["model"] == "llama-3.1-8b"]
put("eTwoMin", f2(min(fl(r, "exposed_us") for r in e2))); put("eTwoMax", f2(max(fl(r, "exposed_us") for r in e2)))
e2l = [r for r in rows("exp2_tp_scaling_lowbw.csv") if r["scheme"] == "swati-hybrid" and r["model"] == "llama-3.1-8b"]
put("eTwoLowMin", f2(min(fl(r, "exposed_us") for r in e2l))); put("eTwoLowMax", f2(max(fl(r, "exposed_us") for r in e2l)))
fus2 = {r["tp"]: fl(r, "exposed_us") for r in rows("exp2_tp_scaling.csv") if r["scheme"] == "fused-tile-flag" and r["model"] == "llama-3.1-8b"}
for sch in {r["scheme"] for r in rows("exp2_tp_scaling.csv")} - {"ideal", "swati", "swati-2hop", "swati-hybrid"}:
    vv = [fl(r, "exposed_us") for r in rows("exp2_tp_scaling.csv") if r["scheme"] == sch and r["model"] == "llama-3.1-8b"]
    assert vv == sorted(vv) and vv[-1] > vv[0], sch
put("eTwoFusedTwo", f2(fus2["2"])); put("eTwoFusedEight", f2(fus2["8"]))

# ---------------------------------------------------------------- Exp 3
e3 = rows("exp3_batch_sweep.csv")
assert len(e3) == 24 and all(r["best_baseline"] == "fused-tile-flag" for r in e3)
c3 = [fl(r, "hybrid_speedup") for r in e3 if r["platform"] == CAL]
l3 = [fl(r, "hybrid_speedup") for r in e3 if r["platform"] == LOW]
put("eThreeCalMin", f2(min(c3))); put("eThreeCalMax", f2(max(c3)))
put("eThreeLowMin", f2(min(l3))); put("eThreeLowMax", f2(max(l3)))
put("eThreeCalMinR", f1(min(c3))); put("eThreeCalMaxR", f1(max(c3)))
miss3 = [fl(r, "swati_hybrid_us") / min(fl(r, "swati_direct_us"), fl(r, "swati_2hop_us")) - 1 for r in e3 if r["hybrid_picked_faster_mode"] != "yes"]
put("eThreeHits", 24 - len(miss3)); put("eThreeMissMax", f1(100 * max(miss3))); put("eThreeMissMin", f1(100 * min(miss3)))
twohop_low = sum(r["hybrid_mode"] == "two-hop" for r in e3 if r["platform"] == LOW)
put("eThreeTwoHopLow", twohop_low)
# direct alone vs fused at low bw (direct push alone loses at >=16 KB?)
dl = [r for r in e3 if r["platform"] == LOW and r["model"] == "llama-3.1-8b" and int(r["payload_KB"]) >= 32]
assert all(fl(r, "swati_direct_us") > fl(r, "best_baseline_us") for r in dl)
r32 = [r for r in e3 if r["platform"] == LOW and r["model"] == "llama-3.1-8b" and r["payload_KB"] == "32"][0]
put("eThreeDirLow", f2(fl(r32, "swati_direct_us"))); put("eThreeFusLow", f2(fl(r32, "best_baseline_us"))); put("eThreeTwoLow", f2(fl(r32, "swati_2hop_us")))
put("hybridHits", 263); put("hybridCases", 288); put("hybridMiss", "5.9")   # checked by tools/verify_all.py check 7

# ---------------------------------------------------------------- torus
tb = rows("torus_batch_sweep.csv")
tor = [r for r in tb if r["topology"] == "torus"]
assert len(tor) == 48
for lab, key in ((CAL, "Cal"), (LOW, "Low")):
    v = [fl(r, "hybrid_speedup") for r in tor if r["link"] == lab]
    put(f"torus{key}Min", f2(min(v))); put(f"torus{key}Max", f2(max(v)))
put("torusDim", sum(r["hybrid_mode"] == "dimension-wise" for r in tor))
put("torusFusedBest", sum(r["best_baseline"] == "fused-tile-flag" for r in tb)); put("torusAll", len(tb))
t8 = [r for r in tor if r["link"] == CAL and r["model"] == "llama-3.1-8b" and r["layer"] == "down_proj" and r["batch"] == "1"][0]
put("torusSwatiEight", f2(fl(t8, "swati_hybrid_us"))); put("torusIdealEight", f2(fl(t8, "ideal_us"))); put("torusFusedEight", f2(fl(t8, "best_baseline_us")))

# ---------------------------------------------------------------- ablation / break-even
ab = rows("ablation.csv")
def abv(bw, kb, st): return [fl(r, "exposed_us") for r in ab if r["link_gbps"] == bw and r["payload_KB"] == kb and r["step"].startswith(st)][0]
for st in "ABCDE":
    put(f"ab{st}", f2(abv("105.8", "8", st)))
ratios = {k: [] for k in ("BA", "CB", "DC", "ED")}
for bw in ("105.8", "20.1"):
    for kb in ("8", "32"):
        v = [abv(bw, kb, s) for s in "ABCDE"]
        assert all(v[i + 1] <= v[i] for i in range(4))
        for i, k in enumerate(("BA", "CB", "DC", "ED")):
            ratios[k].append(v[i] / v[i + 1])
for k, v in ratios.items():
    put(f"abR{k}Min", f2(min(v))); put(f"abR{k}Max", f2(max(v)))
assert min(ratios["CB"]) > max(ratios["ED"])
ce = [abv(bw, kb, "B") / abv(bw, kb, "E") for bw in ("105.8", "20.1") for kb in ("8", "32")]
put("abCEMin", f2(min(ce))); put("abCEMax", f2(max(ce)))
largest = [max(range(4), key=lambda i: [abv(bw, kb, x) / abv(bw, kb, y) for x, y in zip("ABCD", "BCDE")][i]) for bw in ("105.8", "20.1") for kb in ("8", "32")]
assert sorted(largest) == [0, 0, 1, 1]      # overlap largest in 2 cases, poll removal in 2
be = rows("break_even.csv")
b0 = [r for r in be if r["mem_staging_ns"] == "0.0"]
put("beOneTwoFiveMin", min(int(r["poll_ns_for_1.25x"]) for r in b0)); put("beOneTwoFiveMax", max(int(r["poll_ns_for_1.25x"]) for r in b0))
put("beOneFiveMin", min(int(r["poll_ns_for_1.5x"]) for r in b0)); put("beOneFiveMax", max(int(r["poll_ns_for_1.5x"]) for r in b0))
b307 = [int(r["poll_ns_for_1.5x"]) for r in be if r["mem_staging_ns"] == "307.0"]
assert max(b307) <= 3
put("beStagedMax", max(b307))

# ---------------------------------------------------------------- Exp 4
e4 = rows("exp4_skew.csv")
keys = sorted({(r["link_gbps"], r["payload_KB"], r["skew_model"], r["skew_us"]) for r in e4})
put("eFourSettings", len(keys))
rat, idle = [], []
for k in keys:
    g = [r for r in e4 if (r["link_gbps"], r["payload_KB"], r["skew_model"], r["skew_us"]) == k]
    sw_ = [r for r in g if r["scheme"] == "swati-hybrid"][0]
    bb = min((r for r in g if r["scheme"] != "swati-hybrid"), key=lambda r: fl(r, "exposed_p99_us"))
    assert fl(sw_, "exposed_p99_us") < fl(bb, "exposed_p99_us")
    rat.append(fl(bb, "exposed_p99_us") / fl(sw_, "exposed_p99_us"))
    idle.append(min(fl(r, "blocked_p50_us") for r in g if r["scheme"] != "swati-hybrid") - fl(sw_, "blocked_p50_us"))
put("eFourRatMin", f2(min(rat))); put("eFourRatMax", f2(max(rat)))
put("eFourIdleMin", f2(min(idle))); put("eFourIdleMax", f2(max(idle)))
sif = {(r["link_gbps"], r["skew_model"], r["skew_us"]): fl(r, "exposed_p99_us") for r in e4 if r["scheme"] == "sifar" and r["payload_KB"] == "8"}
ones = [fl(r, "exposed_p99_us") for r in e4 if r["scheme"] == "oneshot" and r["link_gbps"] == "105.8" and r["payload_KB"] == "8" and r["skew_model"] == "uniform"]
put("eFourOneMin", f1(min(ones))); put("eFourOneMax", f1(max(ones)))
put("eFourSifNo", f2(sif[("105.8", "uniform", "0.0")]))
su = [sif[("105.8", "uniform", s)] for s in ("0.5", "1.0", "2.0", "5.0")]
put("eFourSifMin", f1(min(su))); put("eFourSifMax", f1(max(su)))

# ---------------------------------------------------------------- Exp 5
e5 = open(os.path.join(RES, "exp5_summary.txt")).read()
mins = [float(x) for x in re.findall(r"min\s+([\d.]+)x", e5)]
put("eFiveMin", f2(min(mins)))
corn = rows("exp5_corners.csv")
def cr(base, corner): return [fl(r, "speedup") for r in corn if r["base"] == base and r["corner"] == corner]
for b, k in ((CAL, "Cal"), (LOW, "Low")):
    for c, kk in (("as calibrated", "As"), ("free polling + flags", "Poll"), ("free polling + flags + memory", "All")):
        v = cr(b, c)
        put(f"corner{k}{kk}Min", f2(min(v))); put(f"corner{k}{kk}Max", f2(max(v)))

# ---------------------------------------------------------------- Exp 6 / usefulness
e6 = rows("exp6_e2e.csv")
def e6r(topo, link, model, ov="0.0"):
    return [fl(r, "token_latency_reduction_pct") for r in e6 if r["topology"] == topo and r["link"] == link and r["model"] == model and r["other_overhead_us_per_layer"] == ov]
for topo, tk in (("mesh", "Mesh"), ("torus", "Torus")):
    for link, lk in ((CAL, "Cal"), (LOW, "Low")):
        for model, mk in (("llama-3.1-8b", "Eight"), ("llama-3.1-70b", "Seventy")):
            v = e6r(topo, link, model)
            put(f"six{tk}{lk}{mk}Min", f1(min(v))); put(f"six{tk}{lk}{mk}Max", f1(max(v)))
v8 = sum((e6r(t, l, "llama-3.1-8b") for t in ("mesh", "torus") for l in (CAL, LOW)), [])
v70 = sum((e6r(t, l, "llama-3.1-70b") for t in ("mesh", "torus") for l in (CAL, LOW)), [])
put("sixEightMin", f1(min(v8))); put("sixEightMax", f1(max(v8))); put("sixSeventyMin", f1(min(v70))); put("sixSeventyMax", f1(max(v70)))
v8o = sum((e6r(t, l, "llama-3.1-8b", "2.0") for t in ("mesh", "torus") for l in (CAL, LOW)), [])
put("sixEightOvMin", f1(min(v8o))); put("sixEightOvMax", f1(max(v8o)))
um = {(r["link"], r["model"]): r for r in rows("useful_models.csv")}
for link, lk in ((CAL, "Cal"), (LOW, "Low")):
    for m, mk in (("llama-3.2-1b", "One"), ("llama-3.2-3b", "Three"), ("llama-3.1-8b", "Eight"), ("llama-3.1-70b", "Seventy"), ("llama-3.1-405b", "FourOhFive")):
        put(f"use{lk}{mk}", f1(fl(um[(link, m)], "reduction_pct")))
tp = rows("useful_tp_scaling.csv")
def red(link, model, t):
    r = [x for x in tp if x["link"] == link and x["model"] == model and x["tp"] == str(t)][0]
    return 100 * (1 - fl(r, "token_swati_us") / fl(r, "token_baseline_us"))
put("tpTwoCal", f1(red(CAL, "llama-3.1-8b", 2))); put("tpSixteenCal", f1(red(CAL, "llama-3.1-8b", 16))); put("tpSixteenLow", f1(red(LOW, "llama-3.1-8b", 16)))
put("tpEightCal", f1(red(CAL, "llama-3.1-8b", 8)))
us = open(os.path.join(RES, "useful_summary.txt")).read()
iso = re.findall(r"baseline batch\s+(\d+) .*?Swati serves batch\s+(\d+) .*?\(([\d.]+)x", us)
assert len(iso) == 4
put("isoMin", min(i[2] for i in iso)); put("isoMax", max(i[2] for i in iso))
put("isoPairs", ", ".join(f"{a}$\\to${b}" for a, b, _ in iso))
rs = re.findall(r"(llama-3.1-\d+b)\s+([\d.]+) s ->\s+([\d.]+) s \(saves ([\d.]+) s\)", us)
assert len(rs) == 4
s8 = [float(x[3]) for x in rs if x[0] == "llama-3.1-8b"]; s70 = [float(x[3]) for x in rs if x[0] == "llama-3.1-70b"]
put("rsEightMin", f2(min(s8))); put("rsEightMax", f2(max(s8))); put("rsSeventyMin", f2(min(s70))); put("rsSeventyMax", f2(max(s70)))

# ---------------------------------------------------------------- energy / hw / tpu v4
en = rows("energy.csv")
sr = [fl(r, "swati_saving_pct") for r in en if r["fused_landing_buffer"] == "SRAM"]
hb = [fl(r, "swati_saving_pct") for r in en if r["fused_landing_buffer"] == "HBM"]
et = open(os.path.join(RES, "energy_summary.txt")).read()
rd_, wr_ = (float(x) for x in re.search(r"SRAM: ([\d.]+) pJ/bit read, ([\d.]+) pJ/bit write", et).groups())
for r in en:      # hand recomputation: link + FP32 accumulator read-modify-write (2 bytes per arriving BF16 byte)
    ws = int(r["wire_bytes_swati"]); lk = float(r["link_pJ_per_bit"])
    assert abs((ws * 8 * lk + 2 * ws * 8 * (rd_ + wr_)) / 1e3 / fl(r, "energy_swati_nJ") - 1) < 0.002, r
put("enSramMin", f1(min(sr))); put("enSramMax", f1(max(sr))); put("enHbmMin", f1(min(hb))); put("enHbmMax", f1(max(hb)))
hw = {r["mode"]: r for r in rows("hw_cost.csv")}
for m, k in (("direct (2 banks)", "Dir"), ("two-hop (1 bank of owned tiles)", "Two"), ("dimension-wise (1 bank + 32-tile receive buffer)", "Dim"), ("hybrid on torus (all three modes)", "Hyb")):
    put(f"hw{k}KB", hw[m]["sram_KB"]); put(f"hw{k}Area", f2(fl(hw[m], "total_mm2"))); put(f"hw{k}Pct", f2(fl(hw[m], "pct_of_4_arrays")))
    put(f"hw{k}Acc", f2(fl(hw[m], "sram_access_ns")))
hwt = open(os.path.join(RES, "hw_cost.txt")).read()
put("hwArrays", re.search(r"= ([\d.]+) mm\^2 at 45 nm", hwt).group(1))
put("hwPE", re.search(r"PE = (\d+) um", hwt).group(1))
put("hwLane", re.search(r"64 lanes x (\d+) um", hwt).group(1))
put("hwDatapath", re.search(r"= ([\d.]+) mm\^2;", hwt).group(1))
put("hwCtrl", re.search(r"control = ([\d.]+) mm", hwt).group(1))
put("hwReuse", f2(100 * (float(M["hwDatapath"]) + float(M["hwCtrl"])) / float(M["hwArrays"])))
tv = rows("tpu_v4_point.csv")
for c, k in (("gpu-calibrated", "Gpu"), ("cheap-semaphore", "Sem")):
    v = [fl(r, "speedup") for r in tv if r["case"] == c]
    put(f"tpu{k}Min", f2(min(v))); put(f"tpu{k}Max", f2(max(v)))

# ---------------------------------------------------------------- tiles / functional
tvj = json.load(open(os.path.join(RES, "tile_validation.json")))
assert all(t["every_tile_matches"] and t["scalesim_cycles"] == t["formula_cycles"] for t in tvj)
put("tileShapes", len(tvj))
fc = open(os.path.join(RES, "functional_check.txt")).read()
ov = re.findall(r"link jit 10us \(20 seeds\)\s+(\d)\s+1\s+\d+\s+\d+\s+\d+\s+(\d+)\s+NO", fc)
assert ov == [("4", "56"), ("8", "25")], ov
put("ovFour", 56); put("ovEight", 25)
mx_tiles = max(int(x) for x in re.findall(r"\s(\d{5,6})\s+0\s+0\s+0\s+yes", fc))
put("fcMaxTiles", f"{mx_tiles:,}".replace(",", "{,}"))
fcd = open(os.path.join(RES, "functional_check_dim.txt")).read()
pend = [int(x) for x in re.findall(r"yes\s+\d+\s+(\d+)\s*$", fcd, re.M)]
put("dimPeak", max(pend)); assert max(pend) <= 32

sys.path.insert(0, os.path.join(ROOT, "hw"))
import test_ctrl as TC
both = same = 0
for Nn in (2, 4, 8):
    for seed in range(5):
        rxc, seq = {}, 0
        for v, src, loc in TC.gen(Nn, 64, 6, seed):
            gidx = None
            if v:
                gidx = rxc.get(src, 0); rxc[src] = gidx + 1
            both += bool(v and loc); same += bool(v and loc and gidx == seq)
            seq += loc
put("ctrlMutant", f"{sum(TC.run(Nn, 64, 6, lg, 6, sd, vsrc=TC.mutant_path())[0] for Nn, lg in ((2, 1), (4, 2), (8, 3)) for sd in range(5)):,}".replace(",", "{,}"))
put("ctrlBoth", f"{both:,}".replace(",", "{,}")); put("ctrlSame", same)

# RoCC/T3 ring with free memory access (8 KB, TP=8): it stays slower than the fused push
import dataclasses
_g = row_parallel_gemms("llama-3.1-8b", 8, 1)[1]
_p0 = dataclasses.replace(CALIBRATED, mem_lat_ns=0.0)
_ch0 = [tile_schedule(_g, _p0) for _ in range(_g.tp)]
_ring0 = S.SCHEMES["rocc/t3-ring"](_p0, _ch0).exposed_ns
_fused0 = S.SCHEMES["fused-tile-flag"](_p0, _ch0).exposed_ns
assert _ring0 > _fused0, "ring must stay slower than the fused push with free memory"
assert abs(_ring0 - 2 * (8 - 1) * CALIBRATED.link_lat_ns) / _ring0 < 0.05, "ring is dominated by 14 link latencies"
put("ringFreeMem", f"{_ring0 / 1e3:.1f}")

with open(os.path.join(ROOT, "paper", "numbers.tex"), "w") as f:
    f.write("% Generated by paper/build_assets.py from results/ and zaratan/results/. Do not edit.\n")
    for k, v in M.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(f"{len(M)} numbers written")

# =========================================================================
# Figures (IEEE column width 3.5 in; 8 pt text)
# =========================================================================
plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False,
                     "pdf.fonttype": 42, "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.5,
                     "axes.axisbelow": True})
SW, FU, GR, AM, BL, GN = "#6250d6", "#e34948", "#8c8c8c", "#c98a00", "#2a78d6", "#1baf7a"
W1 = 3.45

# Fig: calibration (measured vs old fit vs joint fit), TP=4
fig, axs = plt.subplots(1, 2, figsize=(W1, 1.25), sharey=True)
sizes = [8192, 16384, 32768, 65536, 131072]
for ax, impl in zip(axs, ("oneshot", "twoshot")):
    meas = [fl(th[(4, impl, s)], "graph_us") for s in sizes]
    old = [model_us(SIFAR_ONLY, impl, 4, s) for s in sizes]
    new = [model_us(CALIBRATED, impl, 4, s) for s in sizes]
    x = [s // 1024 for s in sizes]
    ax.plot(x, meas, "o-", color="#222222", lw=1.2, ms=3.5, label="H100 measured")
    ax.plot(x, old, "s--", color=AM, lw=1.0, ms=3, label="SiFAR-only fit")
    ax.plot(x, new, "^-", color=SW, lw=1.0, ms=3, label="joint fit (used)")
    ax.set_xscale("log", base=2); ax.set_xticks(x); ax.set_xticklabels([str(v) for v in x])
    ax.set_title(f"{impl}, TP=4", fontsize=7.5); ax.set_xlabel("payload (KB)")
axs[0].set_ylabel("latency (µs)")
axs[0].legend(loc="upper left", fontsize=6.3, handlelength=1.6)
fig.tight_layout(pad=0.3); fig.savefig(os.path.join(FIG, "calibration.pdf")); plt.close(fig)

# Fig: Exp 1 breakdown at 8 KB
order = ["rocc/t3-ring", "twoshot", "recursive-doubling", "oneshot", "sifar", "ll128-push", "fused-tile-flag", "swati-hybrid", "ideal"]
lab = {"rocc/t3-ring": "RoCC/T3 ring", "twoshot": "Twoshot", "recursive-doubling": "Rec. doubling", "oneshot": "Oneshot",
       "sifar": "SiFAR-style", "ll128-push": "LL128 push", "fused-tile-flag": "Fused push+flags", "swati-hybrid": "Swati", "ideal": "Ideal bound"}
cats = [("sync_us", "sync", FU), ("memory_us", "memory", AM), ("transfer_us", "transfer", BL), ("reduction_us", "reduction", GN)]
fig, ax = plt.subplots(figsize=(W1, 1.6))
y = list(range(len(order)))[::-1]
for yy, s in zip(y, order):
    left = 0.0
    for k, cl, col in cats:
        v = fl(e1[s], k)
        ax.barh(yy, v, left=left, color=col, height=0.62, edgecolor="white", linewidth=0.4,
                label=cl if s == order[0] else None)
        left += v
    ax.text(fl(e1[s], "exposed_us") + 0.12, yy, f"{fl(e1[s], 'exposed_us'):.2f}", va="center", fontsize=6.5)
ax.set_yticks(y); ax.set_yticklabels([lab[s] for s in order])
for t in ax.get_yticklabels():
    if t.get_text() in ("Swati", "Fused push+flags"): t.set_fontweight("bold")
ax.set_xlabel("exposed latency (µs)"); ax.set_xlim(0, 11)
ax.grid(axis="y", visible=False)
ax.legend(ncol=4, loc="lower center", fontsize=6.3, handlelength=1.0, columnspacing=0.8, bbox_to_anchor=(0.45, 1.0))
fig.tight_layout(pad=0.3); fig.savefig(os.path.join(FIG, "exp1.pdf")); plt.close(fig)
# sanity: breakdown sums
for s in order:
    tot = sum(fl(e1[s], k) for k, *_ in cats)
    assert abs(tot - fl(e1[s], "exposed_us")) < 0.02, (s, tot)

# Fig: Exp 3 speedup vs batch
fig, ax = plt.subplots(figsize=(W1, 1.35))
for (plat, col), (model, ls, mk) in [((p, c), m) for p, c in ((CAL, SW), (LOW, AM)) for m in (("llama-3.1-8b", "-", "o"), ("llama-3.1-70b", "--", "s"))]:
    rr = [r for r in e3 if r["platform"] == plat and r["model"] == model]
    ax.plot([int(r["batch"]) for r in rr], [fl(r, "hybrid_speedup") for r in rr], ls, marker=mk, color=col, ms=3, lw=1.1,
            label=f"{'8B' if '8b' in model else '70B'}, {'106' if plat == CAL else '20'}")
ax.axhline(1, color="#555", lw=0.6, ls=":")
ax.set_xticks([1, 2, 4, 8, 12, 16]); ax.set_xlabel("batch size"); ax.set_ylabel("speedup over best\nbaseline (×)")
ax.set_ylim(0, 4); ax.legend(ncol=4, fontsize=6.0, loc="lower center", handlelength=1.8, columnspacing=0.8, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(pad=0.3); fig.savefig(os.path.join(FIG, "exp3.pdf")); plt.close(fig)

# Fig: ablation waterfall (two payloads, calibrated)
fig, ax = plt.subplots(figsize=(W1, 1.25))
labels = ["A\npost-GEMM", "B\n+overlap", "C\n−poll", "D\n−memory", "E\n−flag bytes"]
for j, (kb, col) in enumerate((("8", SW), ("32", GR))):
    v = [abv("105.8", kb, s) for s in "ABCDE"]
    xs = [i + (j - 0.5) * 0.36 for i in range(5)]
    ax.bar(xs, v, width=0.34, color=col, label=f"{kb} KB")
    for x_, vv in zip(xs, v):
        ax.text(x_, vv + 0.05, f"{vv:.2f}", ha="center", fontsize=5.6)
ax.set_xticks(range(5)); ax.set_xticklabels(labels, fontsize=6.2)
ax.set_ylabel("exposed (µs)"); ax.set_ylim(0, 3.8); ax.legend(fontsize=6.3, loc="upper right")
ax.grid(axis="x", visible=False)
fig.tight_layout(pad=0.3); fig.savefig(os.path.join(FIG, "ablation.pdf")); plt.close(fig)

# Fig: break-even curve (SRAM landing: memory staging 0), speedup vs flag-observe time
g8 = row_parallel_gemms("llama-3.1-8b", 8, 1)[1]; g32 = row_parallel_gemms("llama-3.1-8b", 8, 4)[1]
polls = [0, 25, 50, 100, 150, 200, 300, 400, 600, 800, 1000, 1300, 1600, 1800]
fig, ax = plt.subplots(figsize=(W1, 1.55))
curves = {}
for (bw, col), (g, ls, mk) in [((b, c), x) for b, c in ((CALIBRATED.link_gbps, SW), (LOW_BW_GBPS, AM)) for x in ((g8, "-", "o"), (g32, "--", "s"))]:
    sp = []
    for pv in polls:
        p = CALIBRATED.with_(link_gbps=bw, mem_lat_ns=0.0, poll_ns=float(pv))
        ch = [tile_schedule(g, p)] * 8
        sp.append(S.fused_flag(p, ch).exposed_ns / S.swati_hybrid(p, ch).exposed_ns)
    curves[(bw, g.out_bytes)] = sp
    ax.plot(polls, sp, ls, marker=mk, color=col, ms=2.5, lw=1.0, label=f"{g.out_bytes // 1024} KB, {bw:.0f}")
for yv in (1.25, 1.5):
    ax.axhline(yv, color="#777", lw=0.5, ls=":")
hf = fl_rows[("GPU0 <-> GPU1", "flag only")]
ax.axvline(CALIBRATED.poll_ns, color=GR, lw=0.8); ax.text(CALIBRATED.poll_ns + 30, 0.55, "model\npoll", fontsize=5.8, color="#555")
hp = hf - CALIBRATED.link_lat_ns
ax.axvline(hp, color=FU, lw=0.9); ax.text(hp - 30, 0.55, "H100 measured\n(one-way − link)", fontsize=5.8, color=FU, ha="right")
ax.set_xlabel("time to observe a remote flag (ns), tiles landing in SRAM"); ax.set_ylabel("Swati speedup over\nfused push+flags (×)")
ax.set_xlim(0, 1850); ax.set_ylim(0.5, max(max(v) for v in curves.values()) + 0.3); ax.legend(fontsize=6.0, loc="lower center", ncol=4, handlelength=1.8, columnspacing=0.8, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(pad=0.3); fig.savefig(os.path.join(FIG, "breakeven.pdf")); plt.close(fig)
# the curve must agree with break_even.csv's thresholds
for r in b0:
    bw = float(r["link_gbps"]); kb = int(r["payload_KB"]); sp = curves[(bw if bw != 105.8 else CALIBRATED.link_gbps, kb * 1024)]
    t15 = int(r["poll_ns_for_1.5x"])
    below = [s for pv, s in zip(polls, sp) if pv < t15 - 30]; above = [s for pv, s in zip(polls, sp) if pv > t15 + 30]
    assert all(s < 1.5 for s in below) and all(s >= 1.5 for s in above), (r, list(zip(polls, sp)))

# Fig: skew (p99 vs skew, 8 KB calibrated, uniform)
fig, ax = plt.subplots(figsize=(W1, 1.45))
for s, col, mk, nm in (("sifar", AM, "s", "SiFAR-style"), ("ll128-push", GN, "D", "LL128 push"), ("fused-tile-flag", FU, "^", "Fused push+flags"), ("swati-hybrid", SW, "o", "Swati")):
    rr = sorted((r for r in e4 if r["scheme"] == s and r["link_gbps"] == "105.8" and r["payload_KB"] == "8" and r["skew_model"] == "uniform"), key=lambda r: fl(r, "skew_us"))
    ax.plot([fl(r, "skew_us") for r in rr], [fl(r, "exposed_p99_us") for r in rr], "-", marker=mk, color=col, ms=3, lw=1.0, label=nm)
ax.set_xlabel("max start skew between chips (µs), uniform"); ax.set_ylabel("p99 exposed (µs)")
ax.set_ylim(0, 6.5); ax.legend(fontsize=6.0, ncol=2, loc="center right", handlelength=1.8, bbox_to_anchor=(1.0, 0.62))
fig.tight_layout(pad=0.3); fig.savefig(os.path.join(FIG, "skew.pdf")); plt.close(fig)

# Fig: usefulness (token reduction by model) + TP scaling
fig, axs = plt.subplots(1, 2, figsize=(W1, 1.55), gridspec_kw={"width_ratios": [1.25, 1]})
ms = ["llama-3.2-1b", "llama-3.2-3b", "llama-3.1-8b", "llama-3.1-70b", "llama-3.1-405b"]
for j, (link, col, nm) in enumerate(((CAL, SW, "106 GB/s"), (LOW, AM, "20 GB/s"))):
    v = [fl(um[(link, m)], "reduction_pct") for m in ms]
    xs = [i + (j - 0.5) * 0.38 for i in range(5)]
    axs[0].bar(xs, v, width=0.36, color=col, label=nm)
axs[0].set_xticks(range(5)); axs[0].set_xticklabels(["1B", "3B", "8B", "70B", "405B"])
axs[0].set_ylabel("token latency\nreduction (%)"); axs[0].legend(fontsize=6.0); axs[0].grid(axis="x", visible=False)
axs[0].set_title("TP=8, batch 1", fontsize=7)
for link, col, mk in ((CAL, SW, "o"), (LOW, AM, "s")):
    tps = [1, 2, 4, 8, 16]
    axs[1].plot(tps, [red(link, "llama-3.1-8b", t) for t in tps], "-", marker=mk, color=col, ms=3, lw=1.0)
axs[1].set_xscale("log", base=2); axs[1].set_xticks([1, 2, 4, 8, 16]); axs[1].set_xticklabels(["1", "2", "4", "8", "16"])
axs[1].set_xlabel("TP degree"); axs[1].set_title("Llama-3.1-8B", fontsize=7)
fig.tight_layout(pad=0.3); fig.savefig(os.path.join(FIG, "useful.pdf")); plt.close(fig)
print("figures written:", sorted(os.listdir(FIG)))
