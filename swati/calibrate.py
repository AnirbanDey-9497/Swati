"""Calibrate the memory-based baselines against SiFAR's 8xH200 measurements.

SiFAR (arXiv 2607.08973) reports, for 8 KB All-Reduce on 8xH200 NVSwitch:
oneshot totals at TP=2/4, oneshot without barriers at TP=4, oneshot data transfer
at TP=8, and twoshot total, barrier and data-transfer time at TP=8, plus the
twoshot total at TP=4. We fit five platform parameters so our oneshot/twoshot
models reproduce these, then check SiFAR's own reported latencies (which use
in-switch reduction) as an out-of-sample test.
"""
import numpy as np
from scipy.optimize import least_squares

from .platform import Platform
from .tiles import Tile
from . import schemes as S

K = 8192
# (label, measured_us, function(platform) -> model_us)
def _chips(n):
    return [[Tile(0, 0.0, K)] for _ in range(n)]

def _phase_sum(r, cat):
    return sum(e - s for c, s, e in r.extra["phases"] if c == cat)

def targets(mid_barrier):
    ts = lambda p, n: S.twoshot(p, _chips(n), mid_barrier=mid_barrier)
    return [
        ("oneshot TP2 total", 3.36, lambda p: S.oneshot(p, _chips(2)).exposed_ns / 1e3),
        ("oneshot TP4 total", 4.66, lambda p: S.oneshot(p, _chips(4)).exposed_ns / 1e3),
        ("oneshot TP4 no barriers", 2.33,
         lambda p: S.oneshot(p, _chips(4), top_barrier=False, bottom_barrier=False).exposed_ns / 1e3),
        ("oneshot TP8 data transfer", 4.01,
         lambda p: (_phase_sum(S.oneshot(p, _chips(8)), "pull") + _phase_sum(S.oneshot(p, _chips(8)), "reduction")) / 1e3),
        ("twoshot TP8 total", 5.11, lambda p: ts(p, 8).exposed_ns / 1e3),
        ("twoshot TP8 barriers", 3.15, lambda p: _phase_sum(ts(p, 8), "sync") / 1e3),
        ("twoshot TP8 data transfer", 1.96,
         lambda p: (_phase_sum(ts(p, 8), "pull") + _phase_sum(ts(p, 8), "reduction")) / 1e3),
        ("twoshot TP4 total", 4.38, lambda p: ts(p, 4).exposed_ns / 1e3),
    ]

SIFAR_MEASURED = {2: 2.36, 4: 2.39, 8: 2.44}   # SiFAR (with in-switch reduction), 8 KB

NAMES = ["link_lat_ns", "mem_lat_ns", "link_gbps", "poll_ns", "flag_ns_per_peer"]

def _plat(x):
    return Platform(**dict(zip(NAMES, x)))

def fit(mid_barrier=False):
    tg = targets(mid_barrier)
    def resid(x):
        p = _plat(x)
        return np.array([(f(p) - m) / m for _, m, f in tg])
    x0 = [500, 300, 20, 100, 100]
    lo = [10, 0, 1, 0, 0]
    hi = [3000, 3000, 1000, 2000, 1000]
    r = least_squares(resid, x0, bounds=(lo, hi), diff_step=0.05)
    p = _plat(r.x)
    rows = [(lab, m, f(p)) for lab, m, f in tg]
    return p, rows, float(np.sqrt(np.mean(r.fun ** 2)))

def sifar_check(p):
    return {n: S.sifar_switch(p, _chips(n)).exposed_ns / 1e3 for n in (2, 4, 8)}


# --------------------------------------------------------------------------
# Joint calibration: SiFAR's 8 H200 numbers (all at 8 KB) + Zaratan H100
# measurements (one-shot and two-shot at TP=2/4, 8-128 KB, CUDA-graph timing)
# + the measured one-way GPU-to-GPU flag latency. SiFAR alone has a single
# payload size, so it cannot separate fixed latency from per-byte cost; the
# H100 size range pins the bandwidth. A100 results are kept out of the fit
# as an out-of-sample test.
# --------------------------------------------------------------------------
import csv as _csv, os as _os

def h100_targets(folder):
    rows = []
    for tp in (2, 4):
        f = _os.path.join(folder, f"torch_tp{tp}.csv")
        if not _os.path.exists(f):
            continue
        for r in _csv.DictReader(open(f)):
            if r["impl"] not in ("oneshot", "twoshot"):
                continue
            size, meas = int(r["size_bytes"]), float(r["graph_us"])
            fn = S.oneshot if r["impl"] == "oneshot" else S.twoshot
            rows.append((f"H100 {r['impl']} TP{tp} {size // 1024} KB", meas,
                         (lambda p, fn=fn, tp=tp, size=size:
                          fn(p, [[Tile(0, 0.0, size)] for _ in range(tp)]).exposed_ns / 1e3)))
    fl = _os.path.join(folder, "flag_latency.csv")
    if _os.path.exists(fl):
        for r in _csv.DictReader(open(fl)):
            if r["pair"] == "GPU0 <-> GPU1" and r["what"] == "flag only":
                rows.append(("H100 one-way flag latency", float(r["one_way_ns"]) / 1e3,
                             lambda p: (p.link_lat_ns + p.poll_ns) / 1e3))
    return rows

def fit_joint(folder, mid_barrier=False):
    tg = targets(mid_barrier) + h100_targets(folder)
    def resid(x):
        p = _plat(x)
        return np.array([(f(p) - m) / m for _, m, f in tg])
    best = None
    for x0 in ([500, 300, 20, 100, 100], [200, 100, 150, 1000, 40], [800, 50, 300, 1500, 20]):
        r = least_squares(resid, x0, bounds=([10, 0, 1, 0, 0], [3000, 3000, 2000, 4000, 1000]), diff_step=0.05)
        if best is None or r.cost < best.cost:
            best = r
    p = _plat(best.x)
    rows = [(lab, m, f(p)) for lab, m, f in tg]
    return p, rows, float(np.sqrt(np.mean(best.fun ** 2)))
