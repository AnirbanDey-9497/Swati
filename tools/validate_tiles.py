"""Check the closed-form tile schedule against SCALE-Sim traces on a few shapes."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scalesim_tiles as ss

def fold(R, C, M): return 2 * R + C + M - 2

if __name__ == "__main__":
    shapes = [(1, 512, 256), (16, 512, 256), (4, 512, 384), (2, 4096, 512)]
    out = []
    for M, N, K in shapes:
        r = ss.run(M, N, K)
        F = -(-K // 128)
        ok = all(t["ready"] == (t["tile"] + 1) * F * fold(128, 128, M) - 1 for t in r["tiles"])
        out.append({"M": M, "N": N, "K": K, "tiles": len(r["tiles"]), "scalesim_cycles": r["total_cycles"],
                    "formula_cycles": len(r["tiles"]) * F * fold(128, 128, M) - 1, "every_tile_matches": ok})
        print(out[-1])
    json.dump(out, open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "tile_validation.json"), "w"), indent=1)
