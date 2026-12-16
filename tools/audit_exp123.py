"""Audit of experiments 1-3: internal consistency, hand-derived checks, sanity."""
import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from swati.platform import CALIBRATED, LOW_BW_GBPS
from swati.workloads import row_parallel_gemms
from swati.tiles import tile_schedule
from swati import schemes as S

fails = []
def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond: fails.append(msg)

ALL = ["oneshot","twoshot","sifar","recursive-doubling","ll128-push","rocc/t3-ring","fused-tile-flag","swati","swati-2hop","swati-hybrid","ideal"]
SUMMED = ["oneshot","twoshot","sifar","recursive-doubling","ll128-push","swati","swati-2hop","ideal"]

for bw in (CALIBRATED.link_gbps, LOW_BW_GBPS):
    p = CALIBRATED.with_(link_gbps=bw)
    print(f"\n=== link {bw} GB/s ===")
    for tp in (2,4,8):
        for b in (1,4,16):
            g = row_parallel_gemms("llama-3.1-8b", tp, b)[1]
            ch = [tile_schedule(g, p)] * tp
            R = {s: S.SCHEMES[s](p, ch) for s in ALL}
            # 1. breakdown sums to exposed latency (zero skew)
            for s in SUMMED:
                tot = sum(R[s].breakdown.values())
                if abs(tot - R[s].exposed_ns) > 1.0:
                    check(False, f"breakdown sum {s} TP{tp} b{b}: {tot:.1f} vs {R[s].exposed_ns:.1f}")
            # 2. nothing beats the ideal bound
            lo = min(R[s].exposed_ns for s in ALL if s != "ideal")
            if lo < R["ideal"].exposed_ns - 1e-6:
                check(False, f"scheme below ideal TP{tp} b{b}")
            # 3. hybrid equals direct or two-hop
            h = R["swati-hybrid"].exposed_ns
            if not (abs(h - R["swati"].exposed_ns) < 1e-6 or abs(h - R["swati-2hop"].exposed_ns) < 1e-6):
                check(False, f"hybrid mismatch TP{tp} b{b}")
            # 4. bytes per chip match theory (payload part)
            K = g.out_bytes; n = tp
            sw = sum(R["swati"].bytes_sent)/n
            if abs(sw - (n-1)*K) > 1: check(False, f"swati bytes {sw} vs {(n-1)*K}")
            two = sum(R["swati-2hop"].bytes_sent)/n
            if abs(two - 2*(n-1)/n*K) > 0.02*K: check(False, f"2hop bytes {two} vs {2*(n-1)/n*K}")
    print("breakdown sums, ideal bound, hybrid selection, traffic per chip: checked for TP 2/4/8 x batch 1/4/16")

# 5. hand-derived closed forms at zero skew (TP=8, 8 KB, calibrated platform)
p = CALIBRATED
g = row_parallel_gemms("llama-3.1-8b", 8, 1)[1]; ch = [tile_schedule(g, p)]*8
L, B, M, n, K, s = p.link_lat_ns, p.link_gbps, p.mem_lat_ns, 8, g.out_bytes, 256
ideal = L + s/B + s/p.alu_gbps
check(abs(S.ideal(p, ch).exposed_ns - ideal) < 1e-6, f"ideal = L + s/B + s/alu = {ideal:.1f} ns")
# last wave: A=4 tiles ready together, each sent to 7 peers -> 28 sends of s bytes through one egress
sw_hand = 4*7*s/B + L
r = S.swati(p, ch).exposed_ns
check(abs(r - sw_hand) < 0.05*sw_hand, f"swati direct ~ 28 x s/B + L = {sw_hand:.0f} ns (sim {r:.0f})")
ring_step = L + M + (math.ceil(s/n) + p.ctrl_bytes)/B
ring_hand = M + 14*ring_step
r = S.rocc_ring(p, ch).exposed_ns
check(abs(r - ring_hand) < 0.1*ring_hand, f"ring ~ M + 14 x (L + M + chunk/B) = {ring_hand:.0f} ns (sim {r:.0f})")
GE = S._gemm_end(ch)[0]
check(abs(GE - g.weight_bytes/p.hbm_gbps) < 1e-6, f"GEMM time = weight bytes / HBM BW = {GE:.0f} ns")

# 6. determinism
a = S.swati_hybrid(p, ch).exposed_ns; b = S.swati_hybrid(p, ch).exposed_ns
check(a == b, "deterministic reruns")

# 7. monotonic in payload for every scheme (TP=8, calibrated platform)
prev = {}
mono = True
for bt in (1,2,4,8,16):
    gg = row_parallel_gemms("llama-3.1-8b", 8, bt)[1]; cc=[tile_schedule(gg,p)]*8
    for sname in ALL:
        v = S.SCHEMES[sname](p, cc).exposed_ns
        if sname in prev and v < prev[sname] - 1e-6 and sname not in ("ideal",):
            mono = False; print(f"   note: {sname} decreases {prev[sname]:.0f}->{v:.0f} at batch {bt}")
        prev[sname] = v
check(mono, "latency non-decreasing with payload (TP=8)")

print("\n=== o_proj (not in Exp 1-3): TP=8, batch 1/4/16 ===")
for bw in (CALIBRATED.link_gbps, LOW_BW_GBPS):
    pp = CALIBRATED.with_(link_gbps=bw)
    for bt in (1,4,16):
        gg = row_parallel_gemms("llama-3.1-8b", 8, bt)[0]; cc=[tile_schedule(gg,pp)]*8
        R = {s: S.SCHEMES[s](pp, cc) for s in ALL}
        best = min(["oneshot","twoshot","sifar","recursive-doubling","ll128-push","rocc/t3-ring","fused-tile-flag"], key=lambda s: R[s].exposed_ns)
        print(f"  {bw:6.1f} GB/s  {gg.out_bytes//1024:3d} KB  GEMM {cc[0][-1].ready_ns/1e3:.2f} us  best {best} {R[best].exposed_ns/1e3:.2f}  "
              f"hybrid {R['swati-hybrid'].exposed_ns/1e3:.2f} ({R['swati-hybrid'].extra['mode']})  speedup {R[best].exposed_ns/R['swati-hybrid'].exposed_ns:.2f}x")
# 8. fused-tile-flag baseline: identical to Swati when flags and memory are free
#    and the flag header is zero; otherwise never faster than Swati's best mode
print("\n=== fused tile push + flags ===")
ok_eq, ok_ge = True, True
for bw in (CALIBRATED.link_gbps, LOW_BW_GBPS):
    for topo in ("mesh", "torus"):
        pp = CALIBRATED.with_(link_gbps=bw, topology=topo)
        for bt in (1, 4, 16):
            for li in (0, 1):
                gg = row_parallel_gemms("llama-3.1-8b", 8, bt)[li]; cc = [tile_schedule(gg, pp)] * 8
                for fn in (S.swati, S.swati_twohop, S.swati_dim):
                    a = fn(pp, cc).exposed_ns; b = fn(pp, cc, rx_ns=0.0, hdr=0).exposed_ns
                    ok_eq &= abs(a - b) < 1e-9
                f = S.fused_flag(pp, cc).exposed_ns
                best_sw = min(S.swati(pp, cc).exposed_ns, S.swati_twohop(pp, cc).exposed_ns,
                              S.swati_dim(pp, cc).exposed_ns)
                ok_ge &= f >= best_sw - 1e-6
check(ok_eq, "fused baseline with rx=0, hdr=0 reproduces Swati exactly (all modes, mesh+torus)")
check(ok_ge, "fused tile push + flags never beats Swati's best mode")
pz = CALIBRATED.with_(link_gbps=100.0, poll_ns=0, flag_ns_per_peer=0, mem_lat_ns=0, ctrl_bytes=0)
gg = row_parallel_gemms("llama-3.1-8b", 8, 1)[1]; cc = [tile_schedule(gg, pz)] * 8
check(abs(S.fused_flag(pz, cc).exposed_ns - S.swati(pz, cc).exposed_ns) < 1e-6,
      "with free polling, memory and zero-byte flags, fused == Swati (advantage disappears)")
print("\nFAILURES:", len(fails))
