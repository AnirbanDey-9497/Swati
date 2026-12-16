"""Data movement and energy per All-Reduce: Swati vs fused tile push + flags.

Counted exactly from the simulator (bytes on the wire per chip) and from the
dataflow (what lands in memory):
  fused push + flags : every received tile is written to a landing buffer and
                       read back before the add; every tile carries a 64 B flag
                       that is written and then read (polled at least once)
  Swati              : no landing buffer, no flag bytes; tiles go straight to
                       the accumulator
Both designs run in the same mode (Swati hybrid's choice: direct or two-hop),
so the only differences are the flag bytes and the landing buffer. Both do
the same accumulator read-modify-write at FP32 width, so it is counted for both. Energy constants:
  on-chip SRAM : CACTI 7, 45 nm, 16 KB sub-bank, 64 B access (computed here)
  HBM landing  : 3.9 pJ/bit   (ASSUMED, typical HBM2E/HBM3 access energy)
  link         : 5 pJ/bit     (ASSUMED, short-reach SerDes; 2-10 pJ/bit range shown)
Output: per chip, per All-Reduce, TP=8, Llama-3.1-8B down_proj.
"""
import csv, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hw"))
from swati.platform import CALIBRATED, LOW_BW_GBPS
from swati.workloads import row_parallel_gemms
from swati.tiles import tile_schedule
from swati import schemes as S

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
HBM_PJ_BIT = 3.9
LINKS_PJ_BIT = (2.0, 5.0, 10.0)


def main():
    import cacti_run
    rd, wr = cacti_run.energy("energy16k", 16 * 1024)          # pJ per 64 B access
    sram_rd, sram_wr = rd / 512, wr / 512                       # pJ per bit
    rows = []
    for bw in (CALIBRATED.link_gbps, LOW_BW_GBPS):
        plat = CALIBRATED.with_(link_gbps=bw)
        for batch in (1, 4):
            g = row_parallel_gemms("llama-3.1-8b", 8, batch)[1]
            ch = [tile_schedule(g, plat)] * 8
            T = len(ch[0])
            sw = S.swati_hybrid(plat, ch)
            # fused push + flags in the SAME mode as Swati, so only flags/landing differ
            rx = plat.poll_ns + plat.mem_lat_ns
            fn = S.swati if sw.extra["mode"] == "direct" else S.swati_twohop
            fu = fn(plat, ch, rx_ns=rx, hdr=plat.ctrl_bytes)
            fu.extra["mode"] = sw.extra["mode"]
            wire_sw = sum(sw.bytes_sent) / 8
            wire_fu = sum(fu.bytes_sent) / 8
            # received data bytes per chip ~= sent (symmetric); flags: count tiles received
            data_rx = wire_sw
            n_flags = round((wire_fu - wire_sw) / plat.ctrl_bytes)
            # accumulator read-modify-write at FP32 width (accumulators hold FP32,
            # twice the BF16 bytes that arrive); identical in both designs
            acc_bits = 2 * data_rx * 8
            for landing, (lr, lw) in (("SRAM", (sram_rd, sram_wr)), ("HBM", (HBM_PJ_BIT, HBM_PJ_BIT))):
                land_bits = data_rx * 8 + n_flags * plat.ctrl_bytes * 8
                for lk in LINKS_PJ_BIT:
                    e_sw = wire_sw * 8 * lk + acc_bits * (sram_rd + sram_wr)
                    e_fu = (wire_fu * 8 * lk + acc_bits * (sram_rd + sram_wr)
                            + land_bits * (lr + lw))
                    rows.append([bw, g.out_bytes // 1024, sw.extra["mode"], fu.extra["mode"], landing, lk,
                                 int(wire_sw), int(wire_fu), n_flags, round(e_sw / 1e3, 2), round(e_fu / 1e3, 2),
                                 round(100 * (1 - e_sw / e_fu), 1)])
    with open(os.path.join(OUT, "energy.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["link_gbps", "payload_KB", "swati_mode", "fused_mode", "fused_landing_buffer", "link_pJ_per_bit",
                    "wire_bytes_swati", "wire_bytes_fused", "flags_per_chip", "energy_swati_nJ", "energy_fused_nJ",
                    "swati_saving_pct"])
        w.writerows(rows)
    lines = [f"CACTI 45 nm SRAM: {sram_rd:.3f} pJ/bit read, {sram_wr:.3f} pJ/bit write (16 KB sub-bank, 64 B access)",
             f"Assumed: HBM {HBM_PJ_BIT} pJ/bit; link {LINKS_PJ_BIT} pJ/bit", "",
             "Per chip, per All-Reduce (TP=8, Llama-3.1-8B down_proj): energy saving of Swati vs fused push + flags"]
    for r in rows:
        lines.append(f"  {r[0]:5.1f} GB/s {r[1]:3d} KB  landing in {r[4]:4s} link {r[5]:4.1f} pJ/b: "
                     f"wire {r[6]}B vs {r[7]}B ({r[8]} flags)  {r[9]:7.2f} vs {r[10]:7.2f} nJ  -> {r[11]:5.1f}% less")
    txt = "\n".join(lines) + "\n"
    open(os.path.join(OUT, "energy_summary.txt"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
