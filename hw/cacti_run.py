"""Size Swati's SRAM buffers with CACTI 7 at 45 nm (scratchpad RAM, 1 read +
1 write port for read-modify-write accumulation, 256 B per access = 64 FP32
lanes). Prints area (mm^2), access time and leakage."""
import os, re, subprocess, sys
CACTI = os.environ.get("CACTI_DIR", "/home/claude/ext/cacti")
BASE = open(os.path.join(CACTI, "cache.cfg")).read()

def run(name, size_bytes, block=256, bus=2048):
    cfg = BASE
    sub = {r"-size \(bytes\) \d+": f"-size (bytes) {size_bytes}",
           r"-block size \(bytes\) \d+": f"-block size (bytes) {block}",
           r"-associativity \d+": "-associativity 1",
           r"-read-write port \d+": "-read-write port 0",
           r"-exclusive read port \d+": "-exclusive read port 1",
           r"-exclusive write port \d+": "-exclusive write port 1",
           r"-technology \(u\) [0-9.]+": "-technology (u) 0.045",
           r"-output/input bus width \d+": f"-output/input bus width {bus}",
           r'-cache type "[a-z ]+"': '-cache type "ram"',
           # optimise for area, allowing access time to stay within a few cycles
           r"-design objective \(weight delay, dynamic power, leakage power, cycle time, area\) [0-9:]+":
               "-design objective (weight delay, dynamic power, leakage power, cycle time, area) 0:0:0:20:80",
           r"-deviate \(delay, dynamic power, leakage power, cycle time, area\) [0-9:]+":
               "-deviate (delay, dynamic power, leakage power, cycle time, area) 100000:100000:100000:100000:20"}
    for k, v in sub.items():
        cfg, nsub = re.subn(r"(?m)^" + k, v, cfg)
        assert nsub >= 1, k
    path = f"/tmp/cacti_{name}.cfg"
    open(path, "w").write(cfg)
    out = subprocess.run(["./cacti", "-infile", path], cwd=CACTI, capture_output=True, text=True).stdout
    area = re.search(r"Cache height x width \(mm\): ([0-9.]+) x ([0-9.]+)", out)
    acc = re.search(r"Access time \(ns\): ([0-9.]+)", out)
    leak = re.search(r"Total leakage power of a bank.*?: ([0-9.]+)", out)
    if not area:
        print(out[-1500:]); sys.exit(1)
    a = float(area.group(1)) * float(area.group(2))
    return a, float(acc.group(1)), float(leak.group(1)) if leak else float("nan")

def energy(name, size_bytes, block=64, bus=512):
    """Dynamic (read, write) energy per access in pJ, same configuration as run()."""
    run(name, size_bytes, block, bus)
    out = subprocess.run(["./cacti", "-infile", f"/tmp/cacti_{name}.cfg"], cwd=CACTI,
                         capture_output=True, text=True).stdout
    rd = float(re.search(r"Total dynamic read energy per access \(nJ\): ([0-9.]+)", out).group(1))
    wr = float(re.search(r"Total dynamic write energy per access \(nJ\): ([0-9.]+)", out).group(1))
    return rd * 1e3, wr * 1e3


if __name__ == "__main__":
    rows = []
    for name, size in [("acc_64KB", 64 * 1024), ("acc_8KB", 8 * 1024), ("rxbuf_16KB", 16 * 1024),
                       ("acc_32KB", 32 * 1024)]:
        a, t, l = run(name, size)
        rows.append((name, size, a, t, l))
        print(f"{name:12s} {size//1024:4d} KB  area {a:.4f} mm^2  access {t:.3f} ns  leakage {l:.2f} mW")
