"""Cycle-by-cycle test of swati_ctrl (direct mode) against a Python reference.

Random traffic for R rounds of T tiles, N chips: every peer sends its tiles in
order; the local array emits its tiles in order; arrivals and local tiles are
interleaved at random (including the same cycle and the same slot), with
skew limited so at most 2 rounds are open (the 2-bank condition). The test
checks, every cycle: inferred tile/bank of the arrival, local tile/bank, and
that each (round, tile) completes exactly once, only after all N
contributions (N-1 peers + local) are in.
"""
import os, random, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))


def gen(N, T, R, seed):
    rng = random.Random(seed)
    nxt_peer = {s: 0 for s in range(1, N)}       # next global tile index per peer (r*T+k)
    nxt_loc = 0
    done_round = -1                              # all rounds <= done_round complete
    cnt = {}
    cycles = []
    total = R * T
    while nxt_loc < total or any(v < total for v in nxt_peer.values()):
        lim = (done_round + 2) * T               # nobody may start round done_round+2
        rx = None
        cands = [s for s in nxt_peer if nxt_peer[s] < min(total, lim)]
        if cands and rng.random() < 0.75:
            rx = rng.choice(cands)
        loc = nxt_loc < min(total, lim) and rng.random() < 0.3
        if rx is None and not loc:
            cycles.append((0, 0, 0)); continue
        ev = []
        if rx is not None:
            g = nxt_peer[rx]; nxt_peer[rx] += 1; ev.append(g)
        if loc:
            ev.append(nxt_loc); nxt_loc += 1
        for g in ev:
            cnt[g] = cnt.get(g, 0) + 1
        while all(cnt.get((done_round + 1) * T + k, 0) == N for k in range(T)) and done_round + 1 < R:
            done_round += 1
        cycles.append((1 if rx is not None else 0, rx or 0, 1 if loc else 0))
    return cycles


def reference(N, T, cycles):
    rxc = {}; seq = 0; cnt = {}; out = []
    for v, src, loc in cycles:
        exp = {}
        if v:
            g = rxc.get(src, 0); rxc[src] = g + 1
            exp["rx"] = (g % T, (g // T) % 2)
        if loc:
            exp["seq"] = (seq % T, (seq // T) % 2)
        done = []
        for g in ([rxc[src] - 1] if v else []) + ([seq] if loc else []):
            cnt[g] = cnt.get(g, 0) + 1
            if cnt[g] == N:
                done.append(((g // T) % 2) * T + g % T)
        if loc:
            seq += 1
        out.append((exp, sorted(done)))
    return out


def run(N, T, LOGT, LOGN, R, seed, vsrc=None):
    cyc = gen(N, T, R, seed)
    d = tempfile.mkdtemp()
    with open(f"{d}/v.hex", "w") as f:
        for v, src, loc in cyc:
            f.write(f"{v:x} {src:x} {loc:x}\n")
    n = len(cyc)
    tb = f"""
module tb; reg clk=0, rst=1, rv=0, lv=0; reg [{LOGN-1}:0] src=0; reg [31:0] mem[0:{3*n-1}]; integer i;
wire [{LOGT-1}:0] rt, st, fp; wire rb, sb, rd, ld; wire [{LOGT}:0] rds, lds;
swati_ctrl #(.N({N}),.T({T}),.LOGT({LOGT}),.LOGN({LOGN})) dut(.clk(clk),.rst(rst),.rx_valid(rv),.rx_src(src),
 .rx_step(2'd0),.tile_out_valid(lv),.mode_in(2'd0),.mode_we(1'b0),.rx_tile(rt),.rx_bank(rb),.seq_tile(st),
 .seq_bank(sb),.rdone(rd),.rdone_slot(rds),.ldone(ld),.ldone_slot(lds),.fwd_ptr_out(fp));
always #5 clk=~clk;
initial begin $readmemh("{d}/v.hex", mem); @(negedge clk); @(negedge clk); rst=0;
 for (i=0;i<{n};i=i+1) begin rv=mem[3*i]; src=mem[3*i+1]; lv=mem[3*i+2]; #1;
   $display("C %0d %0d %0d %0d", rt, rb, st, sb); @(posedge clk); #1;
   $display("D %0d %0d %0d %0d", rd, rds, ld, lds); @(negedge clk); end
 $display("F %0d", fp); $finish; end endmodule"""
    open(f"{d}/tb.v", "w").write(tb)
    subprocess.run(["iverilog", "-g2005", "-o", f"{d}/a", vsrc or f"{HERE}/ctrl.v", f"{d}/tb.v"], check=True)
    lines = subprocess.run(["vvp", f"{d}/a"], capture_output=True, text=True, check=True).stdout.split("\n")
    C = [list(map(int, l.split()[1:])) for l in lines if l.startswith("C ")]
    D = [[int(x) if x.isdigit() else -1 for x in l.split()[1:]] for l in lines if l.startswith("D ")]
    F = [int(l.split()[1]) for l in lines if l.startswith("F ")][0]
    ref = reference(N, T, cyc)
    errs = 0; completions = 0
    for (v, s_, loc), (exp, done), c, dd in zip(cyc, ref, C, D):
        if "rx" in exp and (c[0], c[1]) != exp["rx"]: errs += 1
        if "seq" in exp and (c[2], c[3]) != exp["seq"]: errs += 1
        got = sorted(([dd[1]] if dd[0] else []) + ([dd[3]] if dd[2] else []))
        if got != done: errs += 1
        completions += len(got)
    if completions != R * T: errs += 1
    if F != (R * T) % T: errs += 1          # forward pointer wraps every T completions
    return errs, n, completions


def mutant_path():
    """The original bug, re-injected: a slot completes one contribution early
    (N-1 instead of N), as when the local tile was not counted."""
    src = open(f"{HERE}/ctrl.v").read()
    mut = src.replace("== N)", "== N-1)")
    assert mut != src
    d = tempfile.mkdtemp()
    open(f"{d}/ctrl_mutant.v", "w").write(mut)
    return f"{d}/ctrl_mutant.v"


if __name__ == "__main__" and "--mutant" in sys.argv:
    mp = mutant_path(); bad = 0
    for N, LOGN in ((2, 1), (4, 2), (8, 3)):
        for seed in range(5):
            bad += run(N, 64, 6, LOGN, 6, seed, vsrc=mp)[0]
    print("mutant mismatches:", bad)
    sys.exit(0 if bad else 1)          # the test must catch the injected bug

if __name__ == "__main__":
    bad = 0
    for N, LOGN in ((2, 1), (4, 2), (8, 3)):
        for seed in range(5):
            e, n, c = run(N, 64, 6, LOGN, 6, seed)
            bad += e
            print(f"N={N} seed={seed}: {n} cycles, {c} tiles completed, {e} mismatches")
    print("controller mismatches:", bad)
    sys.exit(1 if bad else 0)
