"""All-Reduce schemes for the per-layer TP All-Reduce in LLM decode.

Every scheme gets the same inputs:
  plat   : Platform (link, memory, sync and ALU parameters)
  chips  : list (one per chip) of ordered output tiles, each with an absolute
           ready time (ns) and size (bytes). The GEMM ends on chip i when its
           last tile is ready.
and returns a Result. All schemes produce the same sum; they differ in how
data moves and how readiness is established.

Memory-based schemes (oneshot, twoshot, SiFAR-style) start after the GEMM
finishes on that chip (kernel boundary). Per-tile schemes (RoCC/T3-style ring,
Swati) start each tile as soon as it is final, overlapping with the GEMM.
"""
import math
from dataclasses import dataclass, field

from .des import Sim, Net, make_net

CATS = ("sync", "transfer", "memory", "reduction")


@dataclass
class Result:
    scheme: str
    n: int
    payload: int
    gemm_end: list
    done: list
    breakdown: dict                       # ns on the critical chip, by CATS
    bytes_sent: list
    extra: dict = field(default_factory=dict)

    @property
    def exposed_ns(self):
        """Time from the last chip finishing its GEMM to every chip having the result."""
        return max(self.done) - max(self.gemm_end)


def _gemm_end(chips):
    return [c[-1].ready_ns for c in chips]


def _payload(chips):
    return sum(t.nbytes for t in chips[0])


# --------------------------------------------------------------------------
# Building blocks for memory-based collectives
# --------------------------------------------------------------------------
class Barrier:
    """All-to-all flag barrier. A chip posts a flag to every peer on entry and
    leaves once all peers' flags have landed, plus polling and per-peer cost."""

    def __init__(self, sim, net, plat, n, on_exit):
        self.sim, self.net, self.p, self.n, self.on_exit = sim, net, plat, n, on_exit
        self.entered = [None] * n
        self.count = [0] * n
        self.last = [0.0] * n

    def enter(self, i):
        self.entered[i] = self.sim.now
        for d in range(1, self.n):
            self.net.send(i, (i + d) % self.n, self.p.ctrl_bytes, self._flag, i, (i + d) % self.n)
        self._check(i)

    def _flag(self, t, src, dst):
        self.count[dst] += 1
        self.last[dst] = max(self.last[dst], t)
        self._check(dst)

    def _check(self, i):
        if self.entered[i] is not None and self.count[i] == self.n - 1:
            t = max(self.last[i], self.entered[i] + (self.n - 1) * self.p.flag_ns_per_peer) + self.p.poll_ns
            self.count[i] = -1  # fire once
            self.sim.at(t, self.on_exit, i)


class Pull:
    """Chip i reads `nbytes` from each peer: request -> peer memory read -> data back.
    Calls on_done(i) when all N-1 responses have arrived."""

    def __init__(self, sim, net, plat, n, nbytes, on_done, ready_at=None):
        self.sim, self.net, self.p, self.n = sim, net, plat, n
        self.nbytes, self.on_done = nbytes, on_done
        self.ready_at = ready_at        # optional: time peer data becomes valid (for speculation)
        self.got = [0] * n
        self.stale = [False] * n

    def start(self, i):
        self.got[i] = 0
        self.stale[i] = False
        for d in range(1, self.n):
            j = (i + d) % self.n
            self.net.send(i, j, self.p.ctrl_bytes, self._req, i, j)

    def _req(self, t, i, j):
        if self.ready_at is not None and t < self.ready_at[j]:
            self.stale[i] = True        # read the peer's buffer before it was valid
        self.sim.at(t + self.p.mem_lat_ns, self._respond, i, j)

    def _respond(self, i, j):
        self.net.send(j, i, self.nbytes, self._data, i)

    def _data(self, t, i):
        self.got[i] += 1
        if self.got[i] == self.n - 1:
            self.on_done(i)


def _phases_to_breakdown(ph, plat):
    """ph: list of (category, start, end) for the critical chip."""
    b = dict.fromkeys(CATS, 0.0)
    for cat, s, e in ph:
        if cat == "pull":               # a pull = request + remote memory read + data transfer
            b["memory"] += plat.mem_lat_ns
            b["transfer"] += (e - s) - plat.mem_lat_ns
        else:
            b[cat] += e - s
    return b


# --------------------------------------------------------------------------
# Baseline 1: oneshot (stage, top barrier, pull everything, reduce, bottom barrier)
# --------------------------------------------------------------------------
def oneshot(plat, chips, top_barrier=True, bottom_barrier=True, name="oneshot"):
    n, K = len(chips), _payload(chips)
    sim = Sim(); net = make_net(sim, n, plat)
    ge = _gemm_end(chips)
    ph = [[] for _ in range(n)]
    done = [0.0] * n
    mark = {}

    def stage(i):
        mark[i] = sim.now
        sim.at(sim.now + plat.mem_lat_ns, staged, i)

    def staged(i):
        ph[i].append(("memory", mark[i], sim.now)); mark[i] = sim.now
        top.enter(i) if top_barrier else start_pull(i)

    def start_pull(i):
        if top_barrier:
            ph[i].append(("sync", mark[i], sim.now))
        mark[i] = sim.now
        pull.start(i)

    def pulled(i):
        ph[i].append(("pull", mark[i], sim.now)); mark[i] = sim.now
        sim.at(sim.now + (n - 1) * K / plat.alu_gbps, reduced, i)

    def reduced(i):
        ph[i].append(("reduction", mark[i], sim.now)); mark[i] = sim.now
        bot.enter(i) if bottom_barrier else finish(i)

    def finish(i):
        if bottom_barrier:
            ph[i].append(("sync", mark[i], sim.now))
        done[i] = sim.now

    top = Barrier(sim, net, plat, n, start_pull)
    bot = Barrier(sim, net, plat, n, finish)
    pull = Pull(sim, net, plat, n, K, pulled)
    for i in range(n):
        sim.at(ge[i], stage, i)
    sim.run()
    c = max(range(n), key=lambda i: done[i])
    return Result(name, n, K, ge, done, _phases_to_breakdown(ph[c], plat), net.bytes_sent,
                  {"phases": ph[c]})


# --------------------------------------------------------------------------
# Baseline 2: twoshot (reduce-scatter then all-gather, both through memory)
# --------------------------------------------------------------------------
def twoshot(plat, chips, mid_barrier=False, name="twoshot"):
    n, K = len(chips), _payload(chips)
    chunk = math.ceil(K / n)
    sim = Sim(); net = make_net(sim, n, plat)
    ge = _gemm_end(chips)
    ph = [[] for _ in range(n)]
    done = [0.0] * n
    mark = {}

    def stage(i):
        mark[i] = sim.now
        sim.at(sim.now + plat.mem_lat_ns, staged, i)

    def staged(i):
        ph[i].append(("memory", mark[i], sim.now)); mark[i] = sim.now
        top.enter(i)

    def rs(i):
        ph[i].append(("sync", mark[i], sim.now)); mark[i] = sim.now
        rs_pull.start(i)

    def rs_done(i):
        ph[i].append(("pull", mark[i], sim.now)); mark[i] = sim.now
        sim.at(sim.now + (n - 1) * chunk / plat.alu_gbps, rs_reduced, i)

    def rs_reduced(i):
        ph[i].append(("reduction", mark[i], sim.now)); mark[i] = sim.now
        sim.at(sim.now + plat.mem_lat_ns, chunk_written, i)

    def chunk_written(i):
        ph[i].append(("memory", mark[i], sim.now)); mark[i] = sim.now
        if mid_barrier:
            mid.enter(i)
        else:                            # peers learn readiness from a flag
            flags.enter(i)

    def ag(i):
        ph[i].append(("sync", mark[i], sim.now)); mark[i] = sim.now
        ag_pull.start(i)

    def ag_done(i):
        ph[i].append(("pull", mark[i], sim.now)); mark[i] = sim.now
        bot.enter(i)

    def finish(i):
        ph[i].append(("sync", mark[i], sim.now))
        done[i] = sim.now

    top = Barrier(sim, net, plat, n, rs)
    mid = Barrier(sim, net, plat, n, ag)
    flags = _FlagWait(sim, net, plat, n, ag)
    bot = Barrier(sim, net, plat, n, finish)
    rs_pull = Pull(sim, net, plat, n, chunk, rs_done)
    ag_pull = Pull(sim, net, plat, n, chunk, ag_done)
    for i in range(n):
        sim.at(ge[i], stage, i)
    sim.run()
    c = max(range(n), key=lambda i: done[i])
    return Result(name, n, K, ge, done, _phases_to_breakdown(ph[c], plat), net.bytes_sent,
                  {"phases": ph[c]})


class _FlagWait(Barrier):
    """Lighter than a barrier: wait for every peer's 'my chunk is ready' flag
    (no per-peer software cost), then poll once."""

    def _check(self, i):
        if self.entered[i] is not None and self.count[i] == self.n - 1:
            t = max(self.last[i], self.entered[i]) + self.p.poll_ns
            self.count[i] = -1
            self.sim.at(t, self.on_exit, i)


# --------------------------------------------------------------------------
# Baseline 3: SiFAR-style (dual buffering, speculative top barrier, no bottom)
# --------------------------------------------------------------------------
def sifar(plat, chips, name="sifar"):
    """Point-to-point version: each chip pulls every peer's partial speculatively
    as soon as its own partial is staged, with no barriers. A validation flag is
    reduced with the payload; if any peer's buffer was read before it was valid,
    the pull is retried once, after falling back to waiting for every peer's
    ready flag (no repeated blind retries, which would congest the links)."""
    n, K = len(chips), _payload(chips)
    sim = Sim(); net = make_net(sim, n, plat)
    ge = _gemm_end(chips)
    staged_t = [ge[i] + plat.mem_lat_ns for i in range(n)]
    ph = [[] for _ in range(n)]
    done = [0.0] * n
    mark, retries = {}, [0] * n

    def staged(i):
        ph[i].append(("memory", ge[i], sim.now)); mark[i] = sim.now
        pull.start(i)

    def pulled(i):
        ph[i].append(("pull", mark[i], sim.now)); mark[i] = sim.now
        sim.at(sim.now + plat.poll_ns, validated, i)   # check the reduced flag

    def validated(i):
        ph[i].append(("sync", mark[i], sim.now)); mark[i] = sim.now
        if pull.stale[i]:
            retries[i] += 1              # mis-speculation: wait for all flags, then rerun once
            t = max(sim.now, max(staged_t) + plat.link_lat_ns) + plat.poll_ns
            sim.at(t, pull.start, i)
        else:
            sim.at(sim.now + (n - 1) * K / plat.alu_gbps, finish, i)

    def finish(i):
        ph[i].append(("reduction", mark[i], sim.now))
        done[i] = sim.now

    pull = Pull(sim, net, plat, n, K + plat.ctrl_bytes, pulled, ready_at=staged_t)
    for i in range(n):
        sim.at(staged_t[i], staged, i)
    sim.run()
    c = max(range(n), key=lambda i: done[i])
    return Result(name, n, K, ge, done, _phases_to_breakdown(ph[c], plat), net.bytes_sent,
                  {"phases": ph[c], "retries": retries})


def sifar_switch(plat, chips, name="sifar+switch"):
    """SiFAR with in-switch reduction, modelled as a one-shot NVLS-style
    redundant pull: each chip asks the switch to reduce the FULL payload from
    all chips, so every chip sends N x K bytes in total. The switch compute is
    free, but the chip-switch ports run at the fixed switch_gbps on every
    platform. Used only as an 8 KB reference point (the out-of-sample check of
    the calibration against SiFAR's in-switch numbers); it is not a baseline in
    any speedup and is not meaningful at large payloads or on LOW_BW."""
    n, K = len(chips), _payload(chips)
    sim = Sim()
    S = n                                 # switch node index
    # chip->switch and switch->chip legs are each half of a chip-to-chip hop
    q = plat.with_(link_lat_ns=plat.link_lat_ns / 2, link_gbps=plat.switch_gbps)
    net = Net(sim, n + 1, q, bw=[q.link_gbps] * n + [q.link_gbps * n])
    ge = _gemm_end(chips)
    staged_t = [ge[i] + plat.mem_lat_ns for i in range(n)]
    ph = [[] for _ in range(n)]
    done = [0.0] * n
    mark, got, stale, retries = {}, [0] * n, [False] * n, [0] * n

    def staged(i):
        ph[i].append(("memory", ge[i], sim.now)); mark[i] = sim.now
        start(i)

    def start(i):
        got[i], stale[i] = 0, False
        net.send(i, S, plat.ctrl_bytes, at_switch, i)

    def at_switch(t, i):                 # switch issues reads to every chip
        for j in range(n):
            net.send(S, j, plat.ctrl_bytes, read_req, i, j)

    def read_req(t, i, j):
        if t < staged_t[j]:
            stale[i] = True
        sim.at(t + plat.mem_lat_ns, lambda: net.send(j, S, K + plat.ctrl_bytes, read_data, i))

    def read_data(t, i):
        got[i] += 1
        if got[i] == n:
            sim.at(t + plat.switch_lat_ns, lambda: net.send(S, i, K + plat.ctrl_bytes, back, i))

    def back(t, i):
        ph[i].append(("pull", mark[i], t)); mark[i] = t
        sim.at(t + plat.poll_ns, validated, i)

    def validated(i):
        ph[i].append(("sync", mark[i], sim.now)); mark[i] = sim.now
        if stale[i]:
            retries[i] += 1
            start(i)
        else:
            done[i] = sim.now

    for i in range(n):
        sim.at(staged_t[i], staged, i)
    sim.run()
    c = max(range(n), key=lambda i: done[i])
    bs = net.bytes_sent[:n]
    return Result(name, n, K, ge, done, _phases_to_breakdown(ph[c], plat), bs,
                  {"phases": ph[c], "retries": retries})


# --------------------------------------------------------------------------
# Baseline 4: RoCC/T3-style per-tile ring through memory
# --------------------------------------------------------------------------
def rocc_ring(plat, chips, name="rocc/t3-ring"):
    """Each finished tile is staged in memory, then a ring All-Reduce runs on it:
    2(N-1) dependent steps, each a doorbell+chunk to the next chip, a memory
    access at the receiver, and (in reduce-scatter) a wait for the local copy of
    the same tile (dependency barrier) and an add."""
    n, K = len(chips), _payload(chips)
    T = len(chips[0])
    sim = Sim(); net = make_net(sim, n, plat)
    ge = _gemm_end(chips)
    staged = [[c[k].ready_ns + plat.mem_lat_ns for k in range(T)] for c in chips]
    last_step = 2 * (n - 1) - 1
    done_tile = [[0.0] * T for _ in range(n)]
    # critical-path accounting carried with each message: (sync_wait, memory, reduction)
    acc_final = {}

    def send_step(i, k, s, acc):
        S = chips[i][k].nbytes
        chunk = math.ceil(S / n)
        net.send(i, net.ring_next(i), chunk + plat.ctrl_bytes, recv, i, k, s, acc)

    def recv(t, src, k, s, acc):
        j = net.ring_next(src)
        S = chips[j][k].nbytes
        chunk = math.ceil(S / n)
        sync_w, mem, red = acc
        if s <= n - 2:                   # reduce-scatter step: needs local copy (DepBarrier)
            start = max(t, staged[j][k])
            sync_w += start - t
            t2 = start + plat.mem_lat_ns + chunk / plat.alu_gbps
            mem += plat.mem_lat_ns; red += chunk / plat.alu_gbps
        else:                            # all-gather step: write the received chunk
            t2 = t + plat.mem_lat_ns
            mem += plat.mem_lat_ns
        if s < last_step:
            sim.at(t2, send_step, j, k, s + 1, (sync_w, mem, red))
        else:
            done_tile[j][k] = t2
            acc_final[(j, k)] = (sync_w, mem, red)

    for i in range(n):
        for k in range(T):
            sim.at(staged[i][k], send_step, i, k, 0, (0.0, plat.mem_lat_ns, 0.0))
    sim.run()
    # A chip has the full result once its last ring step of every tile is done.
    # Chips in the ring finish at slightly different times (last AG hop).
    done = [max(done_tile[i]) for i in range(n)]
    c = max(range(n), key=lambda i: done[i])
    k_last = max(range(T), key=lambda k: done_tile[c][k])
    sync_w, mem, red = acc_final[(c, k_last)]
    exposed = max(done) - max(ge)
    tile_chain = done_tile[c][k_last] - chips[c][k_last].ready_ns   # this tile's latency
    # Charge the exposed time to the last tile's critical path, proportionally clipped.
    b = {"sync": sync_w, "memory": mem, "reduction": red}
    b["transfer"] = max(0.0, tile_chain - sum(b.values()))
    if tile_chain > 0 and exposed < tile_chain:
        scale = exposed / tile_chain
        b = {k: v * scale for k, v in b.items()}
    return Result(name, n, K, ge, done, b, net.bytes_sent,
                  {"steps_per_tile": 2 * (n - 1), "tile_latency_ns": tile_chain})


# --------------------------------------------------------------------------
# Swati: push each tile from the array output to every peer; reduce on arrival
# --------------------------------------------------------------------------
def swati(plat, chips, name="swati", rx_ns=0.0, hdr=0):
    """Tile k leaves the array on chip i and is added locally into accumulator
    slot k, and pushed to all N-1 peers. A peer identifies the tile from the
    sender's fixed order, adds it into slot k on arrival, and the tile is final
    once all N contributions are in. No flags, barriers or memory round trip."""
    n, K = len(chips), _payload(chips)
    T = len(chips[0])
    sim = Sim(); net = make_net(sim, n, plat)
    ge = _gemm_end(chips)
    count = [[0] * T for _ in range(n)]
    tile_done = [[0.0] * T for _ in range(n)]
    seq_rx = [[0] * n for _ in range(n)]     # tiles received so far from each sender
    inflight = [0] * n                        # accumulator slots with 0 < count < N
    peak_inflight = [0] * n

    def produce(i, k):
        S = chips[i][k].nbytes
        add(i, k, sim.now + S / plat.alu_gbps, sim.now)
        for d in range(n - 1):              # rotate start peer per tile to spread load
            j = (i + 1 + (d + k) % (n - 1)) % n
            net.send(i, j, S + hdr, arrive, i, j, k, sim.now)

    def arrive(t, i, j, k_sent, t_sent):
        k = seq_rx[j][i] % T                  # tile id inferred from sender's order
        assert k == k_sent, "order inference failed"
        seq_rx[j][i] += 1
        S = chips[j][k].nbytes
        add(j, k, t + rx_ns + S / plat.alu_gbps, t_sent)

    def add(j, k, t_done, t_sent):
        if count[j][k] == 0:
            inflight[j] += 1
            peak_inflight[j] = max(peak_inflight[j], inflight[j])
        count[j][k] += 1
        if count[j][k] == n:
            inflight[j] -= 1
            tile_done[j][k] = t_done

    for i in range(n):
        for k in range(T):
            sim.at(chips[i][k].ready_ns, produce, i, k)
    sim.run()
    # Events run in time order, so the N-th add of a slot is its latest contribution.
    done = [max(tile_done[j]) for j in range(n)]
    c = max(range(n), key=lambda j: done[j])
    k_last = max(range(T), key=lambda k: tile_done[c][k])
    S = chips[c][k_last].nbytes
    exposed = max(done) - max(ge)
    red = S / plat.alu_gbps
    b = {"sync": 0.0, "memory": 0.0, "reduction": min(red, max(exposed, 0.0)),
         "transfer": max(0.0, exposed - red)}
    return Result(name, n, K, ge, done, b, net.bytes_sent,
                  {"peak_inflight_tiles": max(peak_inflight),
                   "peak_inflight_bytes": max(peak_inflight) * S})


# --------------------------------------------------------------------------
# Swati two-hop: per-tile reduce-scatter to an owner, then all-gather
# --------------------------------------------------------------------------
def _owned(n, T):
    return [[k for k in range(T) if k % n == o] for o in range(n)]


def swati_twohop(plat, chips, name="swati-2hop", rx_ns=0.0, hdr=0):
    """Tile k is owned by chip k mod N. Hop 1: each chip pushes tile k only to
    its owner, which adds contributions on arrival. Hop 2: once all N are in,
    the owner pushes the finished tile to every other chip. Owners forward their
    tiles in tile order, so receivers still infer the tile id from arrival
    order. Still no flags, barriers or memory round trip; traffic per chip is
    about 2(N-1)/N of the payload instead of (N-1)x."""
    n, K = len(chips), _payload(chips)
    T = len(chips[0])
    sim = Sim(); net = make_net(sim, n, plat)
    ge = _gemm_end(chips)
    owned = _owned(n, T)
    cnt = [0] * T                               # contributions at the owner
    complete = [None] * T                       # time tile is fully reduced at owner
    next_fwd = [0] * n                          # owner forwards owned tiles in order
    seq_rs = [[0] * n for _ in range(n)]        # [owner][sender]
    seq_ag = [[0] * n for _ in range(n)]        # [receiver][owner]
    tile_done = [[0.0] * T for _ in range(n)]

    def produce(i, k):
        o = k % n
        S = chips[i][k].nbytes
        if o == i:
            owner_add(o, k, sim.now + S / plat.alu_gbps)
        else:
            net.send(i, o, S + hdr, rs_arrive, i, o, k)

    def rs_arrive(t, i, o, k_sent):
        m = seq_rs[o][i]; seq_rs[o][i] += 1
        k = owned[o][m % len(owned[o])]
        assert k == k_sent, "order inference failed (hop 1)"
        owner_add(o, k, t + rx_ns + chips[o][k].nbytes / plat.alu_gbps)

    def owner_add(o, k, t_done):
        cnt[k] += 1
        if cnt[k] == n:
            sim.at(t_done, completed, o, k)

    def completed(o, k):
        complete[k] = sim.now
        tile_done[o][k] = sim.now
        while next_fwd[o] < len(owned[o]) and complete[owned[o][next_fwd[o]]] is not None:
            kk = owned[o][next_fwd[o]]; next_fwd[o] += 1
            S = chips[o][kk].nbytes
            for d in range(n - 1):
                j = (o + 1 + (d + kk) % (n - 1)) % n
                net.send(o, j, S + hdr, ag_arrive, o, j, kk)

    def ag_arrive(t, o, j, k_sent):
        m = seq_ag[j][o]; seq_ag[j][o] += 1
        k = owned[o][m % len(owned[o])]
        assert k == k_sent, "order inference failed (hop 2)"
        tile_done[j][k] = t + rx_ns

    for i in range(n):
        for k in range(T):
            sim.at(chips[i][k].ready_ns, produce, i, k)
    sim.run()
    done = [max(tile_done[j]) for j in range(n)]
    exposed = max(done) - max(ge)
    S = chips[0][-1].nbytes
    red = S / plat.alu_gbps
    b = {"sync": 0.0, "memory": 0.0, "reduction": min(red, max(exposed, 0.0)),
         "transfer": max(0.0, exposed - red)}
    return Result(name, n, K, ge, done, b, net.bytes_sent)


# --------------------------------------------------------------------------
# Swati dimension-wise: per-tile recursive doubling over torus neighbours
# --------------------------------------------------------------------------
def swati_dim(plat, chips, name="swati-dim", rx_ns=0.0, hdr=0):
    """Torus-native Swati. For each tile, chip i exchanges its running sum with
    a partner along one torus dimension at a time (partner i XOR 2^r, a direct
    neighbour on the 2x2x2 tori evaluated here; on larger tori such as 4x2x2
    it can be two hops away), adding on arrival. After log2(N) steps every
    chip holds the full sum. Sends at each step leave in tile order, so the
    receiver infers the tile from arrival order: still no flags, barriers or
    memory. Traffic per chip is log2(N) x payload."""
    n, K = len(chips), _payload(chips)
    assert n & (n - 1) == 0, "needs a power-of-two N"
    T = len(chips[0])
    steps = max(1, n.bit_length() - 1) if n > 1 else 0
    sim = Sim(); net = make_net(sim, n, plat)
    ge = _gemm_end(chips)
    have = {}                      # (i, k, r) -> time chip i holds the step-r partial
    got = {}                       # (i, k, r) -> time partner's step-r partial arrived
    ptr = [[0] * steps for _ in range(n)]
    ready = [[set() for _ in range(steps)] for _ in range(n)]
    seq = [[0] * steps for _ in range(n)]
    tile_done = [[0.0] * T for _ in range(n)]

    def produce(i, k):
        set_have(i, k, 0, sim.now)

    def set_have(i, k, r, t):
        if r == steps:
            tile_done[i][k] = t
            return
        have[(i, k, r)] = t
        ready[i][r].add(k)
        sim.at(t, flush, i, r)
        try_combine(i, k, r)

    def flush(i, r):                     # send step-r partials in tile order
        while ptr[i][r] < T and ptr[i][r] in ready[i][r] and have[(i, ptr[i][r], r)] <= sim.now:
            k = ptr[i][r]; ptr[i][r] += 1
            net.send(i, i ^ (1 << r), chips[i][k].nbytes + hdr, arrive, i ^ (1 << r), r, k)

    def arrive(t, j, r, k_sent):
        k = seq[j][r]; seq[j][r] += 1
        assert k == k_sent, "order inference failed"
        got[(j, k, r)] = t + rx_ns
        try_combine(j, k, r)

    def try_combine(i, k, r):
        if (i, k, r) in have and (i, k, r) in got and (i, k, r, "c") not in have:
            have[(i, k, r, "c")] = True
            t = max(have[(i, k, r)], got[(i, k, r)]) + chips[i][k].nbytes / plat.alu_gbps
            sim.at(t, set_have, i, k, r + 1, t)

    for i in range(n):
        for k in range(T):
            sim.at(chips[i][k].ready_ns, produce, i, k)
    sim.run()
    done = [max(tile_done[j]) for j in range(n)]
    exposed = max(done) - max(ge)
    red = steps * chips[0][-1].nbytes / plat.alu_gbps
    b = {"sync": 0.0, "memory": 0.0, "reduction": min(red, max(exposed, 0.0)),
         "transfer": max(0.0, exposed - red)}
    return Result(name, n, K, ge, done, b, net.bytes_sent)


def _gemm_duration(chip_tiles):
    rs = [t.ready_ns for t in chip_tiles]
    gaps = [b - a for a, b in zip(rs, rs[1:]) if b - a > 1e-9]
    wave = min(gaps) if gaps else rs[-1]
    return rs[-1] - rs[0] + wave


def swati_hybrid(plat, chips, name="swati-hybrid"):
    """Pick the mode before each All-Reduce from a closed-form estimate of each
    mode's exposed latency. Everything in it is known ahead of time (payload,
    N, link rate and latency, GEMM shape, arrays per chip):
      direct : backlog of (N-1)x traffic beyond the GEMM + 1 hop + a wave of
               A tiles sent to N-1 peers
      two-hop: backlog of 2(N-1)/N x traffic beyond the GEMM + 2 hops + a wave
               of A tiles to owners and N-1 copies of the last tile
    Over the 288 mesh configurations in tools/verify_all.py (6 link rates x
    2 models x 2 layers x TP 2/4/8 x batch 1/4/16/64) this picks the faster
    mode 263 times; when it misses, the cost is at most 5.9%."""
    n, K = len(chips), _payload(chips)
    if getattr(plat, "topology", "mesh") == "torus":
        # On a torus the hop structure makes a closed form messier; the mode is
        # taken from a table profiled offline per (layer shape, TP, link rate),
        # which a compiler can do before deployment.
        cands = {"direct": swati(plat, chips), "two-hop": swati_twohop(plat, chips)}
        if n & (n - 1) == 0 and n > 1:
            cands["dimension-wise"] = swati_dim(plat, chips)
        mode = min(cands, key=lambda m: cands[m].exposed_ns)
        r = cands[mode]
        r.scheme = name
        r.extra["mode"] = mode
        return r
    G = _gemm_duration(chips[0])
    s = chips[0][-1].nbytes
    A, L, B = plat.n_arrays, plat.link_lat_ns, plat.link_gbps
    t_direct = max(0.0, (n - 1) * K / B - G) + L + A * (n - 1) * s / B
    t_twohop = max(0.0, 2 * (n - 1) / n * K / B - G) + 2 * L + (A + n - 1) * s / B
    direct_ok = t_direct <= t_twohop
    r = swati(plat, chips) if direct_ok else swati_twohop(plat, chips)
    r.scheme = name
    r.extra["mode"] = "direct" if direct_ok else "two-hop"
    return r


# --------------------------------------------------------------------------
# Baseline 5: recursive doubling (MPI / NVRAR-style), dual-buffered
# --------------------------------------------------------------------------
def recursive_doubling(plat, chips, name="recursive-doubling"):
    """log2(N) rounds; in round r chip i exchanges its running sum with chip
    i XOR 2^r by writing into the partner's buffer with a flag. The partner
    polls the flag, reads the buffer and adds. Pairwise flags replace the global
    top barrier; dual buffering removes the bottom barrier (generous)."""
    n, K = len(chips), _payload(chips)
    assert n & (n - 1) == 0, "recursive doubling needs a power-of-two N"
    rounds = n.bit_length() - 1
    sim = Sim(); net = make_net(sim, n, plat)
    ge = _gemm_end(chips)
    arrived = {}
    started = {}
    done = [0.0] * n
    acc = [dict.fromkeys(CATS, 0.0) for _ in range(n)]

    def stage(i):
        acc[i]["memory"] += plat.mem_lat_ns
        sim.at(sim.now + plat.mem_lat_ns, start_round, i, 0)

    def start_round(i, r):
        if r == rounds:
            done[i] = sim.now
            return
        started[(i, r)] = sim.now
        net.send(i, i ^ (1 << r), K + plat.ctrl_bytes, recv, i ^ (1 << r), r)
        try_progress(i, r)

    def recv(t, j, r):
        arrived[(j, r)] = t
        try_progress(j, r)

    def try_progress(i, r):
        if (i, r) in started and (i, r) in arrived and (i, r, "go") not in started:
            started[(i, r, "go")] = True
            t0 = max(started[(i, r)], arrived[(i, r)])
            acc[i]["transfer"] += t0 - started[(i, r)]
            acc[i]["sync"] += plat.poll_ns
            acc[i]["memory"] += plat.mem_lat_ns
            acc[i]["reduction"] += K / plat.alu_gbps
            sim.at(t0 + plat.poll_ns + plat.mem_lat_ns + K / plat.alu_gbps, start_round, i, r + 1)

    for i in range(n):
        sim.at(ge[i], stage, i)
    sim.run()
    c = max(range(n), key=lambda i: done[i])
    return Result(name, n, K, ge, done, acc[c], net.bytes_sent)


# --------------------------------------------------------------------------
# Baseline 6: flag-in-data push oneshot (NCCL LL128 / Lamport style)
# --------------------------------------------------------------------------
def ll128_push(plat, chips, name="ll128-push"):
    """After the GEMM, each chip writes its whole partial straight into every
    peer's receive buffer. Every 128-byte line carries its own flag (120 B data
    + 8 B flag), so a receiver knows data is valid by polling the lines
    themselves: no separate barriers. Dual-buffered (Lamport-style clearing)."""
    n, K = len(chips), _payload(chips)
    wire = math.ceil(K / 120) * 128
    sim = Sim(); net = make_net(sim, n, plat)
    ge = _gemm_end(chips)
    got = [0] * n
    last = [0.0] * n
    done = [0.0] * n

    def push(i):
        for d in range(1, n):
            net.send(i, (i + d) % n, wire, recv, (i + d) % n)

    def recv(t, j):
        got[j] += 1
        last[j] = max(last[j], t)
        if got[j] == n - 1:
            t1 = max(last[j], ge[j]) + plat.poll_ns + plat.mem_lat_ns + (n - 1) * K / plat.alu_gbps
            done[j] = t1

    for i in range(n):
        sim.at(ge[i], push, i)
    sim.run()
    c = max(range(n), key=lambda i: done[i])
    xfer = max(last[c], ge[c]) - ge[c]
    b = {"sync": plat.poll_ns, "memory": plat.mem_lat_ns, "transfer": xfer,
         "reduction": (n - 1) * K / plat.alu_gbps}
    return Result(name, n, K, ge, done, b, net.bytes_sent)


# --------------------------------------------------------------------------
# Baseline 7: fused tile-level push with per-tile flags (FLUX / TileLink /
# T3-track-and-trigger / Wang et al. ASPLOS'23 style)
# --------------------------------------------------------------------------
def fused_flag(plat, chips, name="fused-tile-flag"):
    """The closest prior-work design: the GEMM epilogue pushes each finished
    tile straight into the peers' memory and sets a per-tile flag/signal; the
    consumer polls the flag, reads the tile from memory and adds. Same dataflow
    as Swati (direct push or reduce-scatter/all-gather per tile), same link
    model, overlapped with the GEMM. The ONLY difference from Swati is that
    readiness is established by a flag + memory round trip per tile instead of
    by arrival order. Generous: the faster of direct / two-hop is picked by an
    oracle, and the sender's flag-set cost is free."""
    rx = plat.poll_ns + plat.mem_lat_ns
    a = swati(plat, chips, name, rx_ns=rx, hdr=plat.ctrl_bytes)
    b = swati_twohop(plat, chips, name, rx_ns=rx, hdr=plat.ctrl_bytes)
    cands = {"direct": a, "two-hop": b}
    n = len(chips)
    if getattr(plat, "topology", "mesh") == "torus" and n > 1 and n & (n - 1) == 0:
        cands["dimension-wise"] = swati_dim(plat, chips, name, rx_ns=rx, hdr=plat.ctrl_bytes)
    mode = min(cands, key=lambda m: cands[m].exposed_ns)
    r = cands[mode]
    r.extra = {"mode": mode}
    r.breakdown = {"sync": min(plat.poll_ns, r.exposed_ns), "memory": min(plat.mem_lat_ns, max(0, r.exposed_ns - plat.poll_ns)),
                   "reduction": 0.0, "transfer": max(0.0, r.exposed_ns - rx)}
    return r


# --------------------------------------------------------------------------
# Ideal bound: zero synchronization and memory; only the last tile's one hop
# --------------------------------------------------------------------------
def ideal(plat, chips, name="ideal"):
    n, K = len(chips), _payload(chips)
    T = len(chips[0])
    ge = _gemm_end(chips)
    S = chips[0][-1].nbytes
    if getattr(plat, "topology", "mesh") == "torus":
        from .des import TorusNet
        tn = TorusNet(Sim(), n, plat)
        diam = max(tn.hops(0, j) for j in range(n))
        bw = min(tn._link_bw(d) for d in range(3) if tn.dims[d] > 1) if n > 1 else plat.link_gbps
        hop = diam * (plat.link_lat_ns + S / bw)     # farthest contribution must cross the diameter
    else:
        hop = plat.link_lat_ns + S / plat.link_gbps
    red = S / plat.alu_gbps
    t = max(max(chips[j][k].ready_ns for j in range(n)) + hop + red for k in range(T))
    # Bandwidth floor: any All-Reduce moves at least 2(N-1)/N of the payload
    # through each chip's port; the part that cannot overlap the GEMM is exposed.
    bw_chip = plat.link_gbps
    floor = max(0.0, 2 * (n - 1) / n * K / bw_chip - (max(ge) - min(c[0].ready_ns for c in chips))) if n > 1 else 0.0
    t = max(t, max(ge) + floor)
    done = [t] * n
    exposed = t - max(ge)
    b = {"sync": 0.0, "memory": 0.0, "transfer": max(0.0, exposed - red), "reduction": min(red, exposed)}
    return Result(name, n, K, ge, done, b, [0] * n)


SCHEMES = {
    "oneshot": oneshot,
    "twoshot": twoshot,
    "sifar": sifar,
    "sifar+switch": sifar_switch,
    "rocc/t3-ring": rocc_ring,
    "recursive-doubling": recursive_doubling,
    "ll128-push": ll128_push,
    "fused-tile-flag": fused_flag,
    "swati": swati,
    "swati-2hop": swati_twohop,
    "swati-dim": swati_dim,
    "swati-hybrid": swati_hybrid,
    "ideal": ideal,
}
