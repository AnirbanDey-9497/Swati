"""Calibrate the platform and print fit quality.

1. SiFAR-only fit (8 numbers, all 8 KB on 8xH200): the original calibration.
2. Joint fit: SiFAR + Zaratan H100 measurements (zaratan/results/H100). This
   is the platform used by every experiment (swati.platform.CALIBRATED).
3. Out-of-sample checks: SiFAR's own in-switch latencies, and the Zaratan A100
   results if present (never used in any fit).
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from swati import calibrate as C
from swati.platform import CALIBRATED
from swati.tiles import Tile
from swati import schemes as S
import csv

H100 = os.path.join(ROOT, "zaratan", "results", "H100")
A100 = os.path.join(ROOT, "zaratan", "results", "A100")


def show(title, p, rows, rms):
    print(f"\n{title}")
    print(f"  link_lat={p.link_lat_ns:.0f} ns  mem_lat={p.mem_lat_ns:.0f} ns  link={p.link_gbps:.1f} GB/s  "
          f"poll={p.poll_ns:.0f} ns  flag/peer={p.flag_ns_per_peer:.0f} ns   RMS {rms*100:.1f}% over {len(rows)} targets")
    for lab, m, v in rows:
        print(f"  {lab:34s} {m:8.2f} {v:8.2f} {(v-m)/m*100:+6.0f}%")


p0, r0, rms0 = C.fit(False)
show("1. SiFAR-only fit (8 KB only, 8xH200)", p0, r0, rms0)
print("  On H100 32-128 KB this fit is off by up to +347%: one payload size cannot separate latency from bandwidth.")
p1, r1, rms1 = C.fit_joint(H100)
show("2. Joint fit: SiFAR + Zaratan H100 (used everywhere as CALIBRATED)", p1, r1, rms1)

print("\n3. Out-of-sample checks with CALIBRATED")
for n, v in C.sifar_check(CALIBRATED).items():
    m = C.SIFAR_MEASURED[n]
    print(f"  SiFAR in-switch TP={n}: measured {m:.2f} us, model {v:.2f} us ({(v-m)/m*100:+.0f}%)")
if os.path.isdir(A100):
    errs = []
    for tp in (2, 4):
        f = os.path.join(A100, f"torch_tp{tp}.csv")
        if not os.path.exists(f):
            continue
        for r in csv.DictReader(open(f)):
            if r["impl"] in ("oneshot", "twoshot"):
                fn = S.oneshot if r["impl"] == "oneshot" else S.twoshot
                v = fn(CALIBRATED, [[Tile(0, 0.0, int(r["size_bytes"]))] for _ in range(tp)]).exposed_ns / 1e3
                m = float(r["graph_us"]); errs.append((v - m) / m)
                print(f"  A100 {r['impl']} TP{tp} {int(r['size_bytes'])//1024:3d} KB: measured {m:.2f}, model {v:.2f} ({(v-m)/m*100:+.0f}%)")
    if errs:
        print(f"  A100 out-of-sample RMS error: {(sum(e*e for e in errs)/len(errs))**0.5*100:.1f}% over {len(errs)} points")
else:
    print("  (A100 results not available yet)")
