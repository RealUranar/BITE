"""Random-geometry stress scan of int3c1e_cart vs the exact reference (ref.py).
usage: py -3.11 scan.py gen ; driver.exe scan_cases.txt out_scan 0 ; py -3.11 scan.py compare
Shell parameters like gtoint's tests: exponents log-uniform [0.08,60], centres uniform in [-2,2]^3
(doubles are converted exactly to Fractions, so the reference is exact for the actual inputs)."""
import sys, os, random, math, array
from fractions import Fraction as F
import ref
CLASSES = eval(os.environ.get("SCAN_CLASSES", "[(1,1,5),(2,2,4),(3,3,2),(4,4,0),(4,4,4),(6,1,7),(5,5,5),(6,6,2),(7,7,0),(0,0,12),(6,6,6)]"))
N = int(os.environ.get("SCAN_N", "25"))
def make(seed=int(os.environ.get("SCAN_SEED", "7"))):
    rng = random.Random(seed); out = []
    for ls in CLASSES:
        for _ in range(N):
            es = [math.exp(rng.uniform(math.log(0.08), math.log(60))) for _ in range(3)]
            cs = [[rng.uniform(-2, 2) for _ in range(3)] for _ in range(3)]
            out.append((ls, es, cs))
    return out
if sys.argv[1] == "gen":
    with open(os.environ.get("SCAN_CASES", "scan_cases.txt"), "w") as f:
        for ls, es, cs in make():
            f.write(" ".join(["ovlp3", "3"] + [str(l) for l in ls] + [repr(e) for e in es] + [repr(c) for cc in cs for c in cc]) + "\n")
else:
    import json
    cases = make(); res = {}
    for idx, (ls, es, cs) in enumerate(cases):
        fn = os.path.join(os.environ.get("SCAN_DIR", "out_scan"), "res_0_%d.bin" % idx)
        if not os.path.exists(fn): continue
        r = ref.ref3c(ls, [F(e) for e in es], [[F(c) for c in cc] for cc in cs])
        a = array.array("d"); a.frombytes(open(os.path.join(os.environ.get("SCAN_DIR", "out_scan"), "res_0_%d.bin" % idx), "rb").read())
        mx = max(abs(x) for x in r)
        d = max(abs(a[i] - r[i]) for i in range(len(r)))
        res.setdefault(ls, []).append((d / mx if mx else 0.0, d, mx))
        print(idx, ls, d / mx if mx else 0.0, d, mx, flush=True)
    json.dump({str(k): v for k, v in res.items()}, open(os.environ.get("SCAN_JSON", "scan_summary.json"), "w"))
