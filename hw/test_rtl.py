"""Verify the RTL against a numerical reference with iverilog.

fp32_add: 2,000 random normal-range operand pairs; RTL result must be within
          1 ulp of the IEEE float32 sum (the RTL truncates instead of rounding).
bf16_mul: 2,000 random BF16 pairs; the product of two 8-bit significands fits
          in FP32's 24, so the RTL result must equal the exact product.
"""
import os, subprocess, struct, tempfile, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(1)
NV = 2000


def f2u(x): return struct.unpack("<I", struct.pack("<f", float(np.float32(x))))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]


def rand_f32(n):
    # normal numbers, exponents kept well inside range, both signs
    m = rng.uniform(1, 2, n) * rng.choice([-1, 1], n)
    e = rng.integers(-20, 20, n)
    return (m * 2.0 ** e).astype(np.float32)


def rand_bf16(n):
    x = rand_f32(n)
    return np.array([f2u(v) >> 16 for v in x], dtype=np.uint32)


def sim(top, ports, vecs):
    d = tempfile.mkdtemp()
    with open(os.path.join(d, "v.hex"), "w") as f:
        for row in vecs:
            f.write(" ".join(f"{v:08x}" for v in row) + "\n")
    wa, wb, wy = ports
    tb = f"""
module tb; reg [{wa-1}:0] a; reg [{wb-1}:0] b; wire [{wy-1}:0] y; integer i;
reg [31:0] mem [0:{2*NV-1}];
{top} dut(.a(a), .b(b), .y(y));
initial begin $readmemh("{d}/v.hex", mem);
for (i = 0; i < {NV}; i = i + 1) begin a = mem[2*i]; b = mem[2*i+1]; #1; $display("%08x", y); end
$finish; end endmodule"""
    open(os.path.join(d, "tb.v"), "w").write(tb)
    subprocess.run(["iverilog", "-o", f"{d}/a.out", f"{HERE}/fp.v", f"{d}/tb.v"], check=True)
    out = subprocess.run(["vvp", f"{d}/a.out"], capture_output=True, text=True, check=True).stdout.split()
    return [int(x, 16) for x in out if len(x) == 8]


def main():
    fails = 0
    a, b = rand_f32(NV), rand_f32(NV)
    vec = [[f2u(x)] for x in a]
    flat = []
    for x, y in zip(a, b):
        flat += [[f2u(x)], [f2u(y)]]
    y = sim("fp32_add", (32, 32, 32), flat)
    worst = 0
    for x1, x2, got in zip(a, b, y):
        ref = np.float32(x1) + np.float32(x2)
        ulp = abs(np.spacing(np.float32(ref)))
        err = abs(np.float64(u2f(got)) - np.float64(ref)) / ulp if ref != 0 else abs(u2f(got))
        worst = max(worst, err)
        if err > 1.0 + 1e-9:
            fails += 1
    print(f"fp32_add: {NV} vectors, worst error {worst:.3f} ulp, {fails} beyond 1 ulp")
    f1 = fails
    ha, hb = rand_bf16(NV), rand_bf16(NV)
    flat = []
    for x, y_ in zip(ha, hb):
        flat += [[int(x)], [int(y_)]]
    y = sim("bf16_mul", (16, 16, 32), flat)
    bad = 0
    for x, y_, got in zip(ha, hb, y):
        ref = np.float32(u2f(int(x) << 16)) * np.float32(u2f(int(y_) << 16))
        if f2u(ref) != got:
            bad += 1
    print(f"bf16_mul: {NV} vectors, {bad} not exact")
    return f1 + bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
