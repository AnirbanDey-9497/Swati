"""Functional check of Swati across many back-to-back All-Reduces with skew.

Each chip runs R rounds (one row-parallel GEMM + All-Reduce per round). Real
partial values are pushed tile by tile. Receivers infer (round, tile) purely
from each sender's arrival order, accumulate into bank = round % n_banks, and
emit a tile when all N contributions are in. Checks:
  * order inference is always right (compared with a debug header),
  * every reduced tile equals the exact sum of the partials,
  * a bank slot is never needed by a newer round while still busy (overflow).
A chip starts round r+1 only after its round-r result is complete (the next
layer consumes it), plus some jittered compute in between.
"""
import numpy as np

from .des import Sim, Net


def run(plat, n, T, rounds, gemm_ns, between_ns, jitter_ns, start_skew_ns,
        n_banks=2, elems=16, seed=0, tile_bytes=None, lat_jitter_ns=0.0):
    rng = np.random.default_rng(seed)
    sim = Sim(); net = Net(sim, n, plat, lat_jitter_ns=lat_jitter_ns, rng=rng)
    partial = rng.standard_normal((rounds, n, T, elems))
    expected = partial.sum(axis=1)                       # [round, tile, elems]
    acc = np.zeros((n, n_banks, T, elems))
    cnt = np.zeros((n, n_banks, T), dtype=int)
    owner = -np.ones((n, n_banks, T), dtype=int)         # round occupying the slot
    rx_seq = np.zeros((n, n), dtype=int)                 # [receiver, sender]
    tiles_done = np.zeros((n, rounds), dtype=int)
    stats = {"overflow": 0, "order_errors": 0, "wrong_sums": 0, "tiles_checked": 0,
             "max_rounds_in_flight": 0}
    in_flight = [set() for _ in range(n)]
    S = tile_bytes or elems * 2  # bytes per tile in the timing model

    def start_round(i, r):
        g = max(0.2 * gemm_ns, gemm_ns + rng.uniform(-jitter_ns, jitter_ns))  # never negative
        for k in range(T):
            sim.at(sim.now + g * (k + 1) / T, produce, i, r, k)

    def produce(i, r, k):
        add(i, r, k, partial[r, i, k])
        for d in range(n - 1):
            j = (i + 1 + (d + k) % (n - 1)) % n
            net.send(i, j, S, arrive, i, j, (r, k), partial[r, i, k].copy())  # payload travels

    def arrive(t, i, j, header, payload):
        m = rx_seq[j, i]; rx_seq[j, i] += 1
        r, k = divmod(m, T)                               # inferred from order only
        if (r, k) != header:
            stats["order_errors"] += 1
        add(j, r, k, payload)                             # add what actually arrived

    def add(j, r, k, v):
        b = r % n_banks
        if cnt[j, b, k] > 0 and owner[j, b, k] != r:
            stats["overflow"] += 1                        # slot still busy with an older round
            return
        owner[j, b, k] = r
        acc[j, b, k] += v
        cnt[j, b, k] += 1
        in_flight[j].add(r)
        stats["max_rounds_in_flight"] = max(stats["max_rounds_in_flight"], len(in_flight[j]))
        if cnt[j, b, k] == n:
            stats["tiles_checked"] += 1
            if not np.allclose(acc[j, b, k], expected[r, k]):
                stats["wrong_sums"] += 1
            acc[j, b, k] = 0; cnt[j, b, k] = 0; owner[j, b, k] = -1
            tiles_done[j, r] += 1
            if tiles_done[j, r] == T:
                in_flight[j].discard(r)
                if r + 1 < rounds:
                    gap = between_ns + rng.uniform(-jitter_ns, jitter_ns)
                    sim.at(sim.now + max(gap, 0.0), start_round, j, r + 1)

    for i in range(n):
        sim.at(rng.uniform(0, start_skew_ns), start_round, i, 0)
    sim.run()
    stats["all_rounds_completed"] = bool((tiles_done == T).all())
    return stats


def run_twohop(plat, n, T, rounds, gemm_ns, between_ns, jitter_ns, start_skew_ns,
               n_banks=2, elems=16, seed=0, tile_bytes=None, lat_jitter_ns=0.0):
    """Same check for two-hop Swati. Tile k is owned by chip k mod N. Owners
    accumulate (bank = round % n_banks) and forward finished tiles in
    (round, tile) order; every hop infers (round, tile) only from arrival order."""
    rng = np.random.default_rng(seed)
    sim = Sim(); net = Net(sim, n, plat, lat_jitter_ns=lat_jitter_ns, rng=rng)
    partial = rng.standard_normal((rounds, n, T, elems))
    expected = partial.sum(axis=1)
    owned = [[k for k in range(T) if k % n == o] for o in range(n)]
    acc = np.zeros((n, n_banks, T, elems))
    cnt = np.zeros((n, n_banks, T), dtype=int)
    slot_round = -np.ones((n, n_banks, T), dtype=int)
    seq_rs = np.zeros((n, n), dtype=int)       # [owner, sender]
    seq_ag = np.zeros((n, n), dtype=int)       # [receiver, owner]
    ready_fwd = [set() for _ in range(n)]
    fwd_ptr = [0] * n                          # index into the owner's (round, tile) sequence
    tiles_done = np.zeros((n, rounds), dtype=int)
    open_rounds = [set() for _ in range(n)]
    stats = {"overflow": 0, "order_errors": 0, "wrong_sums": 0, "tiles_checked": 0,
             "max_rounds_in_flight": 0}
    S = tile_bytes or elems * 2

    def infer(o, m):
        r, idx = divmod(m, len(owned[o]))
        return r, owned[o][idx]

    def touch(j, r):
        open_rounds[j].add(r)
        stats["max_rounds_in_flight"] = max(stats["max_rounds_in_flight"], len(open_rounds[j]))

    def start_round(i, r):
        g = max(0.2 * gemm_ns, gemm_ns + rng.uniform(-jitter_ns, jitter_ns))
        for k in range(T):
            sim.at(sim.now + g * (k + 1) / T, produce, i, r, k)

    def produce(i, r, k):
        o = k % n
        if o == i:
            owner_add(o, r, k, partial[r, i, k])
        else:
            net.send(i, o, S, rs_arrive, i, o, (r, k), partial[r, i, k].copy())

    def rs_arrive(t, i, o, header, payload):
        m = seq_rs[o, i]; seq_rs[o, i] += 1
        r, k = infer(o, m)
        if (r, k) != header:
            stats["order_errors"] += 1
        owner_add(o, r, k, payload)

    def owner_add(o, r, k, v):
        b = r % n_banks
        if cnt[o, b, k] > 0 and slot_round[o, b, k] != r:
            stats["overflow"] += 1
            return
        touch(o, r)
        slot_round[o, b, k] = r
        acc[o, b, k] += v
        cnt[o, b, k] += 1
        if cnt[o, b, k] == n:
            result = acc[o, b, k].copy()
            acc[o, b, k] = 0; cnt[o, b, k] = 0; slot_round[o, b, k] = -1
            deliver(o, r, k, result)            # owner keeps its own copy
            ready_fwd[o].add((r, k, result.tobytes()))
            forward(o)

    def forward(o):
        while True:
            m = fwd_ptr[o]
            r, k = infer(o, m)
            item = next((x for x in ready_fwd[o] if x[0] == r and x[1] == k), None)
            if item is None:
                return
            ready_fwd[o].discard(item)
            fwd_ptr[o] += 1
            val = np.frombuffer(item[2]).copy()
            for d in range(n - 1):
                j = (o + 1 + (d + k) % (n - 1)) % n
                net.send(o, j, S, ag_arrive, o, j, (r, k), val)

    def ag_arrive(t, o, j, header, val):
        m = seq_ag[j, o]; seq_ag[j, o] += 1
        r, k = infer(o, m)
        if (r, k) != header:
            stats["order_errors"] += 1
        deliver(j, r, k, val)

    def deliver(j, r, k, val):
        touch(j, r)
        stats["tiles_checked"] += 1
        if not np.allclose(val, expected[r, k]):
            stats["wrong_sums"] += 1
        tiles_done[j, r] += 1
        if tiles_done[j, r] == T:
            open_rounds[j].discard(r)
            if r + 1 < rounds:
                gap = between_ns + rng.uniform(-jitter_ns, jitter_ns)
                sim.at(sim.now + max(gap, 0.0), start_round, j, r + 1)

    for i in range(n):
        sim.at(rng.uniform(0, start_skew_ns), start_round, i, 0)
    sim.run()
    stats["all_rounds_completed"] = bool((tiles_done == T).all())
    return stats


def run_dim(plat, n, T, rounds, gemm_ns, between_ns, jitter_ns, start_skew_ns,
            n_banks=2, elems=16, seed=0, tile_bytes=None, lat_jitter_ns=0.0, topology="torus"):
    """Same check for dimension-wise Swati (per-tile recursive doubling over
    torus neighbours). A chip's running partial for (round, tile) lives in slot
    (round % n_banks, tile) from production until all log2(N) steps finish.
    Partner messages that arrive before the chip reaches that step wait in a
    receive buffer (peak occupancy reported). Every message's (round, tile) is
    inferred from the per-(partner, step) arrival order."""
    from .des import TorusNet, MeshNet
    rng = np.random.default_rng(seed)
    sim = Sim()
    pl = plat.with_(topology=topology)
    net = TorusNet(sim, n, pl) if topology == "torus" else MeshNet(sim, n, pl, lat_jitter_ns=lat_jitter_ns, rng=rng)
    if topology == "torus" and lat_jitter_ns:
        _orig = net._hop
        def _hop(node, path, nbytes, on_arrive, args, _o=_orig):
            # per-hop jitter, but keep each link FIFO (in-order delivery)
            if path:
                key = (node, path[0][0])
                net.link_free[key] = max(net.link_free.get(key, 0.0), sim.now) + rng.uniform(0, lat_jitter_ns) / max(1, len(path))
            _o(node, path, nbytes, on_arrive, args)
        net._hop = _hop
    steps = n.bit_length() - 1
    partial = rng.standard_normal((rounds, n, T, elems))
    expected = partial.sum(axis=1)
    slot_round = -np.ones((n, n_banks, T), dtype=int)
    val = np.zeros((n, n_banks, T, elems))
    step_at = np.zeros((n, n_banks, T), dtype=int)
    pending = [dict() for _ in range(n)]
    seq = np.zeros((n, steps), dtype=int)             # [receiver, step]
    out_ptr = np.zeros((n, steps), dtype=int)         # next sequence index to send at a step
    out_ready = [[dict() for _ in range(steps)] for _ in range(n)]
    tiles_done = np.zeros((n, rounds), dtype=int)
    stats = {"overflow": 0, "order_errors": 0, "wrong_sums": 0, "tiles_checked": 0,
             "peak_pending_msgs": 0, "max_rounds_in_flight": 0}
    open_rounds = [set() for _ in range(n)]
    S = tile_bytes or elems * 2

    def start_round(i, r):
        g = max(0.2 * gemm_ns, gemm_ns + rng.uniform(-jitter_ns, jitter_ns))
        for k in range(T):
            sim.at(sim.now + g * (k + 1) / T, produce, i, r, k)

    def produce(i, r, k):
        b = r % n_banks
        if slot_round[i, b, k] != -1:
            stats["overflow"] += 1
            return
        open_rounds[i].add(r)
        stats["max_rounds_in_flight"] = max(stats["max_rounds_in_flight"], len(open_rounds[i]))
        slot_round[i, b, k] = r; val[i, b, k] = partial[r, i, k]; step_at[i, b, k] = 0
        advance(i, r, k)

    def advance(i, r, k):
        b = r % n_banks
        st = step_at[i, b, k]
        if st == steps:
            stats["tiles_checked"] += 1
            if not np.allclose(val[i, b, k], expected[r, k]):
                stats["wrong_sums"] += 1
            slot_round[i, b, k] = -1
            tiles_done[i, r] += 1
            if tiles_done[i, r] == T:
                open_rounds[i].discard(r)
                if r + 1 < rounds:
                    gap = between_ns + rng.uniform(-jitter_ns, jitter_ns)
                    sim.at(sim.now + max(gap, 0.0), start_round, i, r + 1)
            return
        out_ready[i][st][r * T + k] = val[i, b, k].copy()
        flush(i, st)
        key = (r, k, st)
        if key in pending[i]:
            combine(i, r, k, pending[i].pop(key))

    def flush(i, st):
        while out_ptr[i, st] in out_ready[i][st]:
            m = out_ptr[i, st]; out_ptr[i, st] += 1
            v = out_ready[i][st].pop(m)
            net.send(i, i ^ (1 << st), S, arrive, i ^ (1 << st), st, divmod(m, T), v)

    def arrive(t, j, st, header, v):
        m = seq[j, st]; seq[j, st] += 1
        r, k = divmod(m, T)
        if (r, k) != tuple(header):
            stats["order_errors"] += 1
        b = r % n_banks
        if slot_round[j, b, k] == r and step_at[j, b, k] == st:
            combine(j, r, k, v)
        else:
            pending[j][(r, k, st)] = v
            stats["peak_pending_msgs"] = max(stats["peak_pending_msgs"], len(pending[j]))

    def combine(i, r, k, v):
        b = r % n_banks
        val[i, b, k] += v
        step_at[i, b, k] += 1
        advance(i, r, k)

    for i in range(n):
        sim.at(rng.uniform(0, start_skew_ns), start_round, i, 0)
    sim.run()
    stats["all_rounds_completed"] = bool((tiles_done == T).all())
    return stats
