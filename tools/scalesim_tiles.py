"""Run SCALE-Sim on one GEMM and extract per-output-tile 'final write' cycles.

A tile is a block of output columns of width = array columns (WS dataflow), all
M rows. An output element is final at its LAST write in OFMAP_SRAM_TRACE
(earlier writes are partial sums from earlier K-passes)."""
import os, sys, collections, json
from scalesim.scale_sim import scalesim

CFG = """[general]
run_name = {name}

[architecture_presets]
ArrayHeight:    {R}
ArrayWidth:     {C}
IfmapSramSzkB:   4096
FilterSramSzkB:  16384
OfmapSramSzkB:   2048
IfmapOffset:    0
FilterOffset:   100000000
OfmapOffset:    200000000
Bandwidth : 4096
Dataflow : {df}
MemoryBanks:   1
ReadRequestBuffer: 32
WriteRequestBuffer: 32

[layout]
IfmapCustomLayout: False
IfmapSRAMBankBandwidth: 10
IfmapSRAMBankNum: 10
IfmapSRAMBankPort: 2
FilterCustomLayout: False
FilterSRAMBankBandwidth: 10
FilterSRAMBankNum: 10
FilterSRAMBankPort: 2

[sparsity]
SparsitySupport : false
SparseRep : ellpack_block
OptimizedMapping : false
BlockSize : 8
RandomNumberGeneratorSeed : 40

[run_presets]
InterfaceBandwidth: USER
UseRamulatorTrace: False
SRAM_row_size: 2
SRAM_bank_size: 5
DRAM_row_size: 2
DRAM_bank_size: 5
"""
OFS = 200000000
LAYOUT = os.environ.get('SCALESIM_LAYOUT', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gemm_layout.csv'))

def run(M, N, K, R=128, C=128, df='ws', workdir='/tmp/ss'):
    name = f'g_{M}_{N}_{K}_{R}x{C}_{df}'
    d = os.path.join(workdir, name); os.makedirs(d, exist_ok=True)
    open(os.path.join(d, 'cfg.cfg'), 'w').write(CFG.format(name=name, R=R, C=C, df=df))
    open(os.path.join(d, 'topo.csv'), 'w').write(f'Layer,M,N,K,\nl,{M},{N},{K},\n')
    s = scalesim(save_disk_space=False, verbose=False, config=os.path.join(d, 'cfg.cfg'),
                 topology=os.path.join(d, 'topo.csv'), layout=LAYOUT, input_type_gemm=True)
    s.run_scale(top_path=os.path.join(d, 'out'))
    tr = os.path.join(d, 'out', name, 'layer0', 'OFMAP_SRAM_TRACE.csv')
    last = {}
    for line in open(tr):
        v = line.strip().strip(',').split(',')
        c = int(float(v[0]))
        for x in v[1:]:
            x = x.strip()
            if not x: continue
            a = int(float(x))
            if a >= 0: last[a - OFS] = c
    # output element index a = m*N + n (row-major); tile = n // C
    tiles = collections.defaultdict(list)
    for a, c in last.items():
        tiles[(a % N) // C].append(c)
    res = [{'tile': t, 'first_final': min(v), 'ready': max(v), 'elems': len(v)} for t, v in sorted(tiles.items())]
    rep = open(os.path.join(d, 'out', name, 'COMPUTE_REPORT.csv')).read().splitlines()[1].split(',')
    total = int(rep[2])
    import shutil; shutil.rmtree(os.path.join(d, 'out', name, 'layer0'))  # traces are large
    return {'M': M, 'N': N, 'K': K, 'R': R, 'C': C, 'df': df, 'total_cycles': total, 'tiles': res}

if __name__ == '__main__':
    M, N, K = map(int, sys.argv[1:4])
    print(json.dumps(run(M, N, K)))
