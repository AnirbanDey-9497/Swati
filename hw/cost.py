"""Swati hardware cost at 45 nm (Nangate45 synthesis + CACTI 7).

Datapath: 64 reduction lanes (BF16 in, FP32 accumulate). 64 lanes x 2 B x
1.5 GHz = 192 GB/s of incoming data, above the 106 GB/s calibrated link rate.
SRAM: accumulators in FP32, sized for the decode design point of a 32 KB BF16
payload (16K elements) at TP=8, split into 4 sub-banks with 512-bit ports
(4 x 512 bits = 64 FP32 lanes per cycle). Reference: 4 systolic arrays of
128x128 BF16 MAC PEs, synthesized from the same RTL style on the same library.
"""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cacti_run as C

def syn_area(top):
    txt = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"area_{top}.txt")).read()
    return float(re.search(r"Chip area.*?([0-9.]+)\s*$", txt, re.M).group(1)) / 1e6   # um^2 -> mm^2

LANES, SUBBANKS = 64, 4
PAYLOAD_ELEMS = 32 * 1024 // 2          # 32 KB of BF16
ACC = PAYLOAD_ELEMS * 4                 # FP32 accumulators for one layer's output = 64 KB
N = 8
# Dimension-wise receive buffer: 32 tiles of 1 KB (32 KB payload = batch 4, 128-wide tiles).
# Peak occupancy in tools/run_functional.py stress tests is 21 tiles; 32 gives ~1.5x margin.
RXBUF = 32 * 1024

def sram(total_bytes, tag):
    if total_bytes == 0:
        return 0.0, 0.0
    per = total_bytes // SUBBANKS
    a, t, leak = C.run(f"{tag}_{per}", per, block=64, bus=512)
    return SUBBANKS * a, t

lane = syn_area("swati_lane")
ctrl = syn_area("swati_ctrl")
pe = syn_area("pe_mac")
array_ref = 4 * 128 * 128 * pe

modes = {
    # name: (accumulator bytes, receive-buffer bytes)
    "direct (2 banks)": (2 * ACC, 0),
    "two-hop (1 bank of owned tiles)": (ACC // N, 0),
    "dimension-wise (1 bank + 32-tile receive buffer)": (ACC, RXBUF),
    "hybrid on mesh (direct + two-hop)": (2 * ACC, 0),
    "hybrid on torus (all three modes)": (2 * ACC, RXBUF),
}
print(f"Reference: 4 x 128x128 BF16 MAC arrays = {array_ref:.1f} mm^2 at 45 nm (PE = {pe*1e6:.0f} um^2)")
print(f"Datapath: {LANES} lanes x {lane*1e6:.0f} um^2 = {LANES*lane:.4f} mm^2;  control = {ctrl:.4f} mm^2\n")
rows = []
print(f"{'mode':52s}{'SRAM KB':>8s}{'SRAM mm2':>10s}{'total mm2':>11s}{'% of arrays':>13s}{'access ns':>11s}")
for name, (acc, rx) in modes.items():
    a1, t1 = sram(acc, "acc")
    a2, t2 = sram(rx, "rx")
    total = a1 + a2 + LANES * lane + ctrl
    pct = 100 * total / array_ref
    rows.append((name, (acc + rx) // 1024, a1 + a2, total, pct, max(t1, t2)))
    print(f"{name:52s}{(acc+rx)//1024:8d}{a1+a2:10.3f}{total:11.3f}{pct:12.2f}%{max(t1,t2):11.3f}")
with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "hw_cost.csv"), "w") as f:
    f.write("mode,sram_KB,sram_mm2,total_mm2,pct_of_4_arrays,sram_access_ns\n")
    for r in rows:
        f.write(",".join([r[0]] + [f"{x:.4f}" if isinstance(x, float) else str(x) for x in r[1:]]) + "\n")
