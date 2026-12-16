import sys; import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from swati.platform import Platform
from swati.workloads import row_parallel_gemms
from swati.tiles import tile_schedule
from swati import schemes
p=Platform()
for tp in (2,4,8):
    g=row_parallel_gemms('llama-3.1-8b',tp,1)[1]
    t=tile_schedule(g,p)
    chips=[t for _ in range(tp)]
    print(f"TP={tp} {g.layer} payload={g.out_bytes} tiles={len(t)} gemm={t[-1].ready_ns:.0f}ns")
    for nm,f in schemes.SCHEMES.items():
        r=f(p,chips)
        b=' '.join(f"{k}={v:.0f}" for k,v in r.breakdown.items())
        print(f"  {nm:14s} exposed={r.exposed_ns:8.1f}  [{b}]  sent/chip={r.bytes_sent[0]}")
