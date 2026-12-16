"""Measure GPU-to-GPU flag latency (the cost Swati removes), with CuPy.

Two GPUs ping-pong a counter: GPU A writes the flag into GPU B's memory over
NVLink (peer-to-peer) and spins on its own flag; GPU B spins until it sees the
value, then writes back. One thread per GPU, so this is pure flag latency:
  one-way = (time for N round trips) / (2N)
           = link latency + time to observe a flag written by a peer
The simulator's calibrated value of this is link_lat + poll = 201 + 782 = 983 ns.
Also measured: a 256 B "tile" written before the flag (data + flag); the
same loop with both flags on ONE GPU (local spin cost, no link); and the
GPU0<->GPU1 flag while both GPUs run a large matrix multiply on another
stream ("under load", as when a fused kernel polls flags during its GEMM).
Each case: 5 runs, CSV reports the median and the min/max.
Last, a size sweep (GPU0 <-> GPU1, 256 threads copying 0 B to 64 KB before the
flag): fitting one-way time = latency + size / bandwidth checks the model's two
link constants (latency incl. flag observe: 983 ns; effective copy rate: 15.4 GB/s).
Usage:  python flag_pingpong.py --out results/flag_latency.csv
"""
import argparse, csv, os, time
import cupy as cp

SRC = r'''
extern "C" __global__
void pingpong(volatile int* my_flag, unsigned long long peer_flag_addr,
              unsigned long long peer_data_addr, const int* tile, int words,
              int iters, int role) {
    volatile int* peer_flag = (volatile int*)peer_flag_addr;
    int* peer_data = (int*)peer_data_addr;
    if (threadIdx.x != 0) return;
    for (int i = 1; i <= iters; i++) {
        if (role == 1) { while (*my_flag < i) {} }
        for (int w = 0; w < words; w++) peer_data[w] = tile[w] + i;   // optional payload
        __threadfence_system();                                        // data before flag
        *peer_flag = i;
        __threadfence_system();
        if (role == 0) { while (*my_flag < i) {} }
    }
}
'''

BULK = r'''
extern "C" __global__
void pp_bulk(volatile int* my_flag, unsigned long long peer_flag_addr,
             unsigned long long peer_data_addr, const int4* src, int n16,
             int iters, int role) {
    volatile int* peer_flag = (volatile int*)peer_flag_addr;
    int4* dst = (int4*)peer_data_addr;
    for (int i = 1; i <= iters; i++) {
        if (role == 1) { if (threadIdx.x == 0) { while (*my_flag < i) {} } __syncthreads(); }
        for (int w = threadIdx.x; w < n16; w += blockDim.x) dst[w] = src[w];   // all threads copy
        __threadfence_system();                                                // each thread's data visible...
        __syncthreads();
        if (threadIdx.x == 0) { *peer_flag = i; __threadfence_system(); }      // ...before the flag
        if (role == 0) { if (threadIdx.x == 0) { while (*my_flag < i) {} } __syncthreads(); }
    }
}
'''


def busy(devs, n_mm=60, dim=8192):
    """Queue large FP16 matrix multiplies on a low-priority stream of each GPU."""
    work = []
    for d in devs:
        with cp.cuda.Device(d):
            st = cp.cuda.Stream(non_blocking=True)
            x = cp.random.random((dim, dim), dtype=cp.float32).astype(cp.float16)
            with st:
                for _ in range(n_mm):
                    x = x @ x * cp.float16(1e-4)
            work.append(st)
    return work


def _hi_prio_stream():
    """Non-blocking stream at the GPU's highest priority. CUDA clamps an out-of-range
    priority to the nearest valid one, so asking for -100 always gives the highest
    available, without needing deviceGetStreamPriorityRange (absent in CuPy 14)."""
    try:
        return cp.cuda.Stream(non_blocking=True, priority=-100)
    except Exception:
        return cp.cuda.Stream(non_blocking=True)


def _priority(st):
    try:
        return cp.cuda.runtime.streamGetPriority(st.ptr)
    except Exception:
        return "unknown"


def run_pair(a, b, iters, words):
    """Responder (role 1) on GPU b, initiator (role 0) on GPU a. Buffers are per
    ROLE, so the same-GPU case (a == b) still has two distinct flags, and each
    kernel gets its own non-blocking stream so both run concurrently."""
    roles = {0: a, 1: b}
    buf, kern, strm = {}, {}, {}
    for role, d in roles.items():
        with cp.cuda.Device(d):
            kern[role] = cp.RawKernel(SRC, "pingpong")
            strm[role] = _hi_prio_stream()
            buf[role] = dict(flag=cp.zeros(1, dtype=cp.int32), data=cp.zeros(max(words, 1), dtype=cp.int32),
                             tile=cp.arange(max(words, 1), dtype=cp.int32))
            cp.cuda.Stream.null.synchronize()   # only this setup work, NOT the GEMMs on other streams
    if a != b:
        for x, y in ((a, b), (b, a)):
            with cp.cuda.Device(x):
                if not cp.cuda.runtime.deviceCanAccessPeer(x, y):
                    raise RuntimeError(f"GPU{x} cannot access GPU{y} peer-to-peer")
                try:
                    cp.cuda.runtime.deviceEnablePeerAccess(y)
                except cp.cuda.runtime.CUDARuntimeError:
                    pass                                    # already enabled
    t0 = time.perf_counter()
    for role in (1, 0):                                     # start the responder first
        d, peer = roles[role], 1 - role
        with cp.cuda.Device(d):
            kern[role]((1,), (32,), (buf[role]["flag"], cp.uint64(buf[peer]["flag"].data.ptr),
                                      cp.uint64(buf[peer]["data"].data.ptr), buf[role]["tile"],
                                      cp.int32(words), cp.int32(iters), cp.int32(role)), stream=strm[role])
    for role in (0, 1):
        strm[role].synchronize()
    return (time.perf_counter() - t0) / (2 * iters) * 1e9    # ns, one way


def save(path, rows):
    """Rewrite the CSV after every case, so a crash later keeps what was measured."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["pair", "what", "one_way_ns", "min_ns", "max_ns"]); w.writerows(rows)


def compile_only():
    """Login-node check (no GPU, no driver needed): compile the kernel for H100
    (compute_90) with NVRTC. A syntax or type error in the kernel fails here."""
    from cupy.cuda import nvrtc
    prog = nvrtc.createProgram(SRC, "pingpong.cu", [], [])
    try:
        nvrtc.compileProgram(prog, ["-arch=compute_90"])
    except Exception as ex:
        print(f"kernel compile FAILED: {type(ex).__name__}\n{nvrtc.getProgramLog(prog)}")
        return 1
    prog2 = nvrtc.createProgram(BULK, "bulk.cu", [], [])
    try:
        nvrtc.compileProgram(prog2, ["-arch=compute_90"])
    except Exception as ex:
        print(f"bulk kernel compile FAILED: {type(ex).__name__}\n{nvrtc.getProgramLog(prog2)}")
        return 1
    print(f"kernels compile for H100 (compute_90): OK, {len(nvrtc.getPTX(prog))} + {len(nvrtc.getPTX(prog2))} bytes of PTX")
    return 0


def run_bulk(a, b, iters, nbytes):
    """One-way time (ns) to copy nbytes with 256 threads and then set a flag, GPU a <-> GPU b."""
    n16 = nbytes // 16
    roles = {0: a, 1: b}
    buf, kern, strm = {}, {}, {}
    for role, d in roles.items():
        with cp.cuda.Device(d):
            kern[role] = cp.RawKernel(BULK, "pp_bulk")
            strm[role] = _hi_prio_stream()
            buf[role] = dict(flag=cp.zeros(1, dtype=cp.int32), data=cp.zeros(max(n16, 1) * 4, dtype=cp.int32),
                             src=cp.arange(max(n16, 1) * 4, dtype=cp.int32))
            cp.cuda.Stream.null.synchronize()
    t0 = time.perf_counter()
    for role in (1, 0):
        d, peer = roles[role], 1 - role
        with cp.cuda.Device(d):
            kern[role]((1,), (256,), (buf[role]["flag"], cp.uint64(buf[peer]["flag"].data.ptr),
                                       cp.uint64(buf[peer]["data"].data.ptr), buf[role]["src"],
                                       cp.int32(n16), cp.int32(iters), cp.int32(role)), stream=strm[role])
    for role in (0, 1):
        strm[role].synchronize()
    return (time.perf_counter() - t0) / (2 * iters) * 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="GPU node: compile + run one tiny kernel")
    a = ap.parse_args()
    if a.compile_only:
        raise SystemExit(compile_only())
    if a.smoke:
        k = cp.RawKernel(r'extern "C" __global__ void inc(int* x) { x[threadIdx.x] += threadIdx.x; }', "inc")
        x = cp.zeros(32, dtype=cp.int32); k((1,), (32,), (x,)); cp.cuda.Device(0).synchronize()
        ok = bool((x == cp.arange(32, dtype=cp.int32)).all())
        print("GPU kernel smoke test:", "OK" if ok else "WRONG RESULT")
        raise SystemExit(0 if ok else 1)
    n = cp.cuda.runtime.getDeviceCount()
    rows = []
    run_pair(0, 1 if n > 1 else 0, 1000, 0)                  # warm-up / compile
    cases = [("local (same GPU, no link)", 0, 0)] + [(f"GPU0 <-> GPU{j}", 0, j) for j in range(1, n)]
    for label, x, y in cases:
        for words, what in ((0, "flag only"), (64, "256 B tile + flag")):
            if x == y and words:
                continue
            v = sorted(run_pair(x, y, a.iters, words) for _ in range(5))
            rows.append([label, what, round(v[2], 1), round(v[0], 1), round(v[-1], 1)])
            print(f"{label:28s} {what:18s} one-way {v[2]:8.1f} ns  (range {v[0]:.1f}-{v[-1]:.1f})", flush=True)
            save(a.out, rows)
    if n > 1:                                                # flag latency while both GPUs compute
        with cp.cuda.Device(0):
            print(f"flag streams run at priority {_priority(_hi_prio_stream())} "
                  f"(GEMM load at default priority {_priority(cp.cuda.Stream(non_blocking=True))}; lower = higher)", flush=True)
        v = []
        for _ in range(5):
            work = busy((0, 1))
            v.append(run_pair(0, 1, a.iters // 4, 0))
            for st in work:
                st.synchronize()
        v.sort()
        rows.append(["GPU0 <-> GPU1 under GEMM load", "flag only", round(v[2], 1), round(v[0], 1), round(v[-1], 1)])
        print(f"{'GPU0 <-> GPU1 under GEMM load':28s} {'flag only':18s} one-way {v[2]:8.1f} ns  (range {v[0]:.1f}-{v[-1]:.1f})", flush=True)
    save(a.out, rows)
    if n > 1:                                                # size sweep: latency + size / bandwidth
        for nbytes in (0, 256, 1024, 4096, 16384, 65536):
            it = max(200, a.iters // (1 + nbytes // 1024))
            v = sorted(run_bulk(0, 1, it, nbytes) for _ in range(5))
            rows.append(["GPU0 <-> GPU1 size sweep", f"{nbytes} B + flag", round(v[2], 1), round(v[0], 1), round(v[-1], 1)])
            print(f"{'GPU0 <-> GPU1 size sweep':28s} {str(nbytes) + ' B + flag':18s} one-way {v[2]:8.1f} ns  "
                  f"(range {v[0]:.1f}-{v[-1]:.1f})", flush=True)
            save(a.out, rows)


if __name__ == "__main__":
    main()
