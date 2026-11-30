"""Platform parameters shared by every scheme, so comparisons are like-for-like.

Units: time in ns, bandwidth in GB/s (= bytes/ns), sizes in bytes.
"""
from dataclasses import dataclass, replace


@dataclass
class Platform:
    # ---- chip (systolic-array accelerator) ----
    n_arrays: int = 4            # systolic arrays per chip
    array_rows: int = 128
    array_cols: int = 128
    clock_ghz: float = 1.5
    hbm_gbps: float = 2800.0     # weight streaming bandwidth for decode GEMMs

    # ---- interconnect: each chip has direct links to every peer (full mesh
    #      within the TP group); egress and ingress are each serialized ----
    link_gbps: float = 100.0     # per-chip egress (and ingress) bandwidth
    link_lat_ns: float = 500.0   # one-way latency of a message, first byte

    # ---- memory staging used by memory-based collectives ----
    mem_lat_ns: float = 300.0    # write a buffer so DMA/peers can see it, or read it back

    # ---- synchronization (flags / barriers) ----
    poll_ns: float = 100.0       # time to observe a flag after it lands
    flag_ns_per_peer: float = 50.0  # per-peer cost to post and check a flag

    # ---- reduction ----
    alu_gbps: float = 1000.0     # adder throughput, bytes/ns of incoming data
    ctrl_bytes: int = 64         # size of a flag / doorbell / request

    # ---- optional in-switch reduction (only for the SiFAR+switch reference) ----
    switch_lat_ns: float = 0.0   # extra latency for reducing inside the switch
    switch_gbps: float = 100.0   # in-switch reduction path runs at hardware rate

    # ---- topology of the TP group: "mesh" (every peer one hop away) or
    #      "torus" (TPU-style; link_gbps is split across 6 ICI ports) ----
    topology: str = "mesh"

    @property
    def peak_gflops(self):
        return 2 * self.n_arrays * self.array_rows * self.array_cols * self.clock_ghz

    def with_(self, **kw):
        return replace(self, **kw)


# Joint calibration (swati/calibrate.py fit_joint, results/calibration.txt):
# SiFAR's 8 published 8xH200 numbers (all at 8 KB) + 20 Zaratan H100
# measurements (one-shot/two-shot, TP=2/4, 8-128 KB) + the measured H100
# one-way flag latency; 29 targets, 19.5% RMS. Every scheme, Swati included,
# uses these numbers. A100 measurements are kept out of the fit (out-of-sample).
CALIBRATED = Platform(link_lat_ns=371.0, mem_lat_ns=307.0, link_gbps=105.8,
                      poll_ns=768.0, flag_ns_per_peer=10.0)

# Low-bandwidth stress case: the copy rate one thread block reaches on H100
# (20.1 GB/s, measured by zaratan/flag_pingpong.py size sweep). Used as the
# second platform in every experiment to show results when bandwidth is scarce.
LOW_BW_GBPS = 20.1
LOW_BW = CALIBRATED.with_(link_gbps=LOW_BW_GBPS)

# Earlier SiFAR-only fit, kept for reference. With all 8 targets at one payload
# size it could not separate latency from bandwidth; on H100 it mispredicted
# 32-128 KB All-Reduce by up to 347% (results/calibration.txt).
SIFAR_ONLY = Platform(link_lat_ns=201.0, mem_lat_ns=88.0, link_gbps=15.4,
                      poll_ns=781.0, flag_ns_per_peer=38.0)

MAIN_LABEL = f"calibrated ({CALIBRATED.link_gbps:.0f} GB/s)"
LOW_LABEL = f"low bandwidth ({LOW_BW_GBPS:.0f} GB/s)"
PLATFORMS = {MAIN_LABEL: CALIBRATED, LOW_LABEL: LOW_BW}
