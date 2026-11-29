"""When does each output tile of a decode GEMM become final on one chip?

Order comes from the systolic dataflow. For a weight-stationary R x C array
(TPU-style), SCALE-Sim shows that output columns are produced one C-wide tile at
a time; a tile is final after its last K-pass (F = ceil(K/R) passes), and its
final-write cycle is exactly

    ready(k) = (k + 1) * F * T_fold - 1,   T_fold = 2R + C + M - 2

(validated against SCALE-Sim traces in tools/validate_tiles.py). With A arrays,
tile k runs on array k mod A, so tiles finish in waves of A.

Timing modes
  "scalesim": use SCALE-Sim's cycle counts as-is. Its WS model re-loads weights
              every fold, so a decode GEMV on one array takes ~100x longer than
              on real hardware.
  "roofline": (default) keep SCALE-Sim's tile ORDER and wave structure, but
              scale the GEMM's duration to max(weight bytes / HBM BW,
              FLOPs / peak). Decode GEMMs are memory-bound on real chips.
"""
import math
from dataclasses import dataclass


@dataclass
class Tile:
    idx: int
    ready_ns: float   # time the tile is final on this chip, from GEMM start
    nbytes: int


def fold_cycles(R, C, M):
    return 2 * R + C + M - 2


def tile_schedule(g, chip, mode="roofline"):
    """Return the ordered list of output tiles of GEMM g on one chip."""
    R, C, A = chip.array_rows, chip.array_cols, chip.n_arrays
    T = math.ceil(g.N / C)
    F = math.ceil(g.K / R)
    waves = math.ceil(T / A)
    tile_bytes = g.M * C * 2
    if mode == "scalesim":
        wave_ns = F * fold_cycles(R, C, g.M) / chip.clock_ghz
    elif mode == "roofline":
        t_mem = g.weight_bytes / chip.hbm_gbps            # bytes / (GB/s) = ns
        t_cmp = 2 * g.M * g.N * g.K / chip.peak_gflops     # flops / (GFLOP/s) = ns
        wave_ns = max(t_mem, t_cmp) / waves
    else:
        raise ValueError(mode)
    return [Tile(k, (k // A + 1) * wave_ns, tile_bytes) for k in range(T)]


def gemm_time_ns(g, chip, mode="roofline"):
    return tile_schedule(g, chip, mode)[-1].ready_ns
