"""Decode-phase row-parallel GEMMs whose outputs need a tensor-parallel All-Reduce.

In Megatron-style TP, the attention output projection (o_proj) and the MLP
down projection (down_proj) are row-parallel: each chip holds K/TP rows of the
weight matrix and produces a *partial* [batch x hidden] output that must be
summed across chips.
"""
from dataclasses import dataclass

MODELS = {
    # name: (hidden, intermediate, n_layers)
    "llama-3.2-1b": (2048, 8192, 16),
    "llama-3.2-3b": (3072, 8192, 28),
    "llama-3.1-8b": (4096, 14336, 32),
    "llama-3.1-70b": (8192, 28672, 80),
    "llama-3.1-405b": (16384, 53248, 126),
}
DTYPE_BYTES = 2  # BF16


@dataclass(frozen=True)
class Gemm:
    model: str
    layer: str      # "o_proj" or "down_proj"
    tp: int
    batch: int
    M: int          # batch (rows of activations)
    N: int          # hidden (output columns)
    K: int          # per-chip reduction dimension

    @property
    def out_bytes(self):            # All-Reduce payload per chip
        return self.M * self.N * DTYPE_BYTES

    @property
    def weight_bytes(self):         # per-chip weights streamed from HBM
        return self.K * self.N * DTYPE_BYTES


def row_parallel_gemms(model, tp, batch):
    hidden, inter, _ = MODELS[model]
    return [
        Gemm(model, "o_proj", tp, batch, batch, hidden, hidden // tp),
        Gemm(model, "down_proj", tp, batch, batch, hidden, inter // tp),
    ]
