"""Small All-Reduce latency on one node, launched with torchrun.

Measures, for BF16 payloads of 8-128 KB:
  nccl       : torch.distributed.all_reduce (NCCL picks the algorithm/protocol)
  oneshot    : PyTorch symmetric-memory one-shot all-reduce (barriers + pull,
               the same family as vLLM's custom all-reduce), if available
  twoshot    : PyTorch symmetric-memory two-shot all-reduce, if available
Each measurement is repeated --repeats times (default 3); the CSV reports the
median and the min/max across repeats. Each is timed two ways:
  eager      : back-to-back calls, CUDA events (includes CPU launch overhead)
  graph      : 200 calls captured in one CUDA graph (no launch overhead;
               this is the number compared with the simulator)

  torchrun --standalone --nproc_per_node=4 torch_allreduce_bench.py --out results/torch_tp4.csv
  torchrun --standalone --nproc_per_node=2 torch_allreduce_bench.py --out /tmp/x.csv --dry-run   # CPU, login node
"""
import argparse, csv, os, time
import torch
import torch.distributed as dist

SIZES = [8 * 1024, 16 * 1024, 32 * 1024, 64 * 1024, 128 * 1024]


def timed(fn, iters, gpu, warm=50):
    for _ in range(warm):
        fn()
    if gpu:
        torch.cuda.synchronize()
    dist.barrier()
    if not gpu:
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        return (time.perf_counter() - t0) * 1e6 / iters
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) * 1e3 / iters          # microseconds per call


def graphed(fn, iters):
    try:
        for _ in range(10):
            fn()
        torch.cuda.synchronize(); dist.barrier()
        g = torch.cuda.CUDAGraph()
        st = torch.cuda.Stream()
        with torch.cuda.stream(st):
            with torch.cuda.graph(g):
                for _ in range(iters):
                    fn()
        torch.cuda.synchronize(); dist.barrier()
        return timed(lambda: g.replay(), 20, True, warm=3) / iters
    except Exception as ex:                          # graph capture not supported for this op
        if dist.get_rank() == 0:
            print(f"   (graph capture failed: {type(ex).__name__}: {str(ex)[:120]})", flush=True)
        return float("nan")


def symm_mem_ops(numel, group):
    """Return (oneshot_fn, twoshot_fn, status); None where this PyTorch lacks them."""
    try:
        import torch.distributed._symmetric_memory as symm_mem
    except Exception:
        return None, None, "torch.distributed._symmetric_memory not available"
    name = group.group_name
    try:
        if hasattr(symm_mem, "enable_symm_mem_for_group"):
            symm_mem.enable_symm_mem_for_group(name)
        t = symm_mem.empty(numel, dtype=torch.bfloat16, device=torch.cuda.current_device())
        try:
            symm_mem.rendezvous(t, group=name)
        except TypeError:
            symm_mem.rendezvous(t, name)
        t.normal_()
        ops = torch.ops.symm_mem
        one = (lambda: ops.one_shot_all_reduce(t, "sum", name)) if hasattr(ops, "one_shot_all_reduce") else None
        two = (lambda: ops.two_shot_all_reduce_(t, "sum", name)) if hasattr(ops, "two_shot_all_reduce_") else None
        return one, two, "ok"
    except Exception as ex:
        return None, None, f"{type(ex).__name__}: {str(ex)[:160]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true", help="CPU + gloo, tiny run, to test the script without a GPU")
    a = ap.parse_args()
    gpu = not a.dry_run
    if gpu:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))   # pick the GPU before NCCL starts
    dist.init_process_group("nccl" if gpu else "gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    group = dist.group.WORLD
    iters = a.iters if gpu else 20
    rows = []
    header = ["tp", "impl", "size_bytes", "eager_us", "graph_us", "graph_min_us", "graph_max_us"]

    def save():                                   # rewrite after every size: a crash keeps what was measured
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", newline="") as f:
            w = csv.writer(f); w.writerow(header); w.writerows(rows)

    if rank == 0:
        info = f"GPU {torch.cuda.get_device_name()}, NCCL {torch.cuda.nccl.version()}" if gpu else "CPU dry run (gloo)"
        print(f"torch {torch.__version__}, world {world}, {info}", flush=True)
    for size in SIZES:
        numel = size // 2
        x = torch.randn(numel, dtype=torch.bfloat16 if gpu else torch.float32, device="cuda" if gpu else "cpu")
        allreduce = lambda: dist.all_reduce(x)
        fns = {"nccl" if gpu else "gloo": allreduce}
        status = "skipped in dry run"
        if gpu:
            one, two, status = symm_mem_ops(numel, group)
            if one:
                fns["oneshot"] = one
            if two:
                fns["twoshot"] = two
        res = {k: ([], []) for k in fns}
        for _ in range(a.repeats):
            for impl, fn in fns.items():
                res[impl][0].append(timed(fn, iters, gpu))
                res[impl][1].append(graphed(fn, 200) if gpu else float("nan"))
        if rank == 0:
            if status != "ok" and size == SIZES[0]:
                print(f"   symmetric memory: {status}", flush=True)
            for impl, (ea, gr) in res.items():
                med = lambda v: sorted(v)[len(v) // 2]
                g = [v for v in gr if v == v] or [float("nan")]
                rows.append([world, impl, size, round(med(ea), 3), round(med(g), 3), round(min(g), 3), round(max(g), 3)])
                print(f"TP={world} {impl:8s} {size // 1024:4d} KB  eager {med(ea):8.2f} us   graph {med(g):8.2f} us "
                      f"(range {min(g):.2f}-{max(g):.2f}, {a.repeats} repeats)", flush=True)
            save()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
