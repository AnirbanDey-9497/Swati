 """A small discrete-event core and a link model.

Every node has one egress port and one ingress port. A message:
  1. waits for the sender's egress port and takes bytes/BW_src to serialize,
  2. its first byte reaches the receiver link_lat (+ optional jitter) later,
  3. then it waits for the receiver's ingress port, in ARRIVAL order, and takes
     bytes/BW_dst to drain.
Each (src, dst) link delivers in order, as point-to-point links do. Because
events are processed in time order, both ports are FIFO in time.
"""
import heapq
import itertools


class Sim:
    def __init__(self):
        self._q = []
        self._seq = itertools.count()
        self.now = 0.0

    def at(self, t, fn, *args):
        heapq.heappush(self._q, (t, next(self._seq), fn, args))

    def run(self):
        while self._q:
            t, _, fn, args = heapq.heappop(self._q)
            self.now = t
            fn(*args)


class Net:
    def __init__(self, sim, n, plat, bw=None, lat_jitter_ns=0.0, rng=None):
        """bw: optional per-node port bandwidth list (default plat.link_gbps).
        lat_jitter_ns: extra uniform random latency per message (0..jitter)."""
        self.sim, self.n, self.p = sim, n, plat
        self.bw = bw or [plat.link_gbps] * n
        self.lat_jitter_ns, self.rng = lat_jitter_ns, rng
        self.egress_free = [0.0] * n
        self.ingress_free = [0.0] * n
        self.last_first = {}
        self.bytes_sent = [0] * n
        self.msgs_sent = [0] * n

    def send(self, src, dst, nbytes, on_arrive, *args):
        """Called at sim.now. Calls on_arrive(t_done, *args) when fully received."""
        t = self.sim.now
        ser_out = nbytes / self.bw[src]
        depart = max(t, self.egress_free[src])
        self.egress_free[src] = depart + ser_out
        jit = self.rng.uniform(0, self.lat_jitter_ns) if self.lat_jitter_ns else 0.0
        first = max(depart + self.p.link_lat_ns + jit, self.last_first.get((src, dst), 0.0))
        self.last_first[(src, dst)] = first                       # per-link order
        self.bytes_sent[src] += nbytes
        self.msgs_sent[src] += 1
        self.sim.at(first, self._ingress, dst, nbytes, ser_out, on_arrive, args)

    def _ingress(self, dst, nbytes, ser_out, on_arrive, args):
        ser_in = nbytes / self.bw[dst]
        # cut-through: can't finish before the sender finished serializing
        done = max(self.sim.now + max(ser_in, ser_out), self.ingress_free[dst] + ser_in)
        self.ingress_free[dst] = done
        self.sim.at(done, on_arrive, done, *args)


class MeshNet(Net):
    """Full mesh within the TP group: any peer is one hop away (the default)."""

    def ring_next(self, i):
        return (i + 1) % self.n


class TorusNet:
    """TPU-style torus. Chip ids map to coordinates x + dx*(y + dy*z).

    Each chip has `ports` ICI ports sharing its total bandwidth
    (port_bw = link_gbps / ports). In a dimension of size 2, the + and - ports
    both connect to the same neighbour, so that neighbour link gets 2 ports'
    bandwidth; a dimension of size 1 leaves its ports idle (as in a sub-rack
    TPU slice). Routing is dimension order (X, then Y, then Z), shortest
    direction, store-and-forward per hop, each hop costing link_lat_ns. Each
    directed link is a FIFO, and routes are deterministic, so every (src, dst)
    pair is delivered in order."""

    def __init__(self, sim, n, plat, dims=None, ports=6):
        self.sim, self.n, self.p = sim, n, plat
        self.dims = dims or torus_dims(n)
        assert self.dims[0] * self.dims[1] * self.dims[2] == n
        self.port_bw = plat.link_gbps / ports
        self.link_free = {}
        self.bytes_sent = [0] * n       # injected by each chip
        self.msgs_sent = [0] * n
        self.link_bytes = 0             # total bytes x hops on links

    def coord(self, i):
        dx, dy, _ = self.dims
        return (i % dx, (i // dx) % dy, i // (dx * dy))

    def cid(self, c):
        dx, dy, _ = self.dims
        return c[0] + dx * (c[1] + dy * c[2])

    def _link_bw(self, d):
        size = self.dims[d]
        return self.port_bw * (2 if size == 2 else 1)

    def route(self, src, dst):
        """List of (next_node, dim) hops in dimension order."""
        cur, hops = list(self.coord(src)), []
        tgt = self.coord(dst)
        for d in range(3):
            size = self.dims[d]
            while cur[d] != tgt[d]:
                fwd = (tgt[d] - cur[d]) % size
                step = 1 if fwd <= size - fwd else -1
                cur[d] = (cur[d] + step) % size
                hops.append((self.cid(cur), d))
        return hops

    def hops(self, src, dst):
        return len(self.route(src, dst))

    def ring_next(self, i):
        """Successor on a Hamiltonian cycle made of neighbour hops (reflected
        Gray code over the coordinates; exact for 2x2x2, 2x2x1, 2x1x1)."""
        order = self._ring_order()
        return order[(order.index(i) + 1) % self.n]

    def _ring_order(self):
        if not hasattr(self, "_ro"):
            bits = max(1, (self.n - 1).bit_length())
            if all(s in (1, 2) for s in self.dims):
                self._ro = [g ^ (g >> 1) for g in range(self.n)]   # Gray code: neighbours differ in 1 bit
            else:
                self._ro = list(range(self.n))
        return self._ro

    def send(self, src, dst, nbytes, on_arrive, *args):
        self.bytes_sent[src] += nbytes
        self.msgs_sent[src] += 1
        self._hop(src, self.route(src, dst), nbytes, on_arrive, args)

    def _hop(self, node, path, nbytes, on_arrive, args):
        if not path:
            on_arrive(self.sim.now, *args)
            return
        nxt, d = path[0]
        ser = nbytes / self._link_bw(d)
        key = (node, nxt)
        depart = max(self.sim.now, self.link_free.get(key, 0.0))
        self.link_free[key] = depart + ser
        self.link_bytes += nbytes
        self.sim.at(depart + ser + self.p.link_lat_ns, self._hop, nxt, path[1:], nbytes, on_arrive, args)


def torus_dims(n):
    return {1: (1, 1, 1), 2: (2, 1, 1), 4: (2, 2, 1), 8: (2, 2, 2), 16: (4, 2, 2)}[n]


def make_net(sim, n, plat):
    if getattr(plat, "topology", "mesh") == "torus":
        return TorusNet(sim, n, plat)
    return MeshNet(sim, n, plat)
