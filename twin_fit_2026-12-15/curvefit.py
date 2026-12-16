"""curvefit.py -- grid-fit ONE tip-sample force law to all downloaded twin force curves (3.1, 2026-12-15).

    TWIN_CURVES=/tmp/twin_meas:/tmp/twin_refs python curvefit.py grid grid.json out.json
    TWIN_CURVES=... python curvefit.py one '{"H":6.4e-18,"a0":1.65e-9,"gamma_nc":1e-6,"lam_nc":3e-9,"eta":0}'

Loss per curve point: |phase error|/10 deg + 0.5 |mean-force error|/max(0.3 nN, |twin force|).
"""
import sys, os, json, time, itertools, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare as Cm
import numpy as np
from concurrent.futures import ProcessPoolExecutor
FOLDERS = [f for f in os.environ.get("TWIN_CURVES", "/tmp/twin_meas:/tmp/twin_refs").split(":") if os.path.isdir(f)]
def cases():
    out = []
    for fo in FOLDERS:
        for n in sorted(os.listdir(fo)):
            d = os.path.join(fo, n)
            if os.path.exists(os.path.join(d, "curve.csv")):
                sj = json.load(open(os.path.join(d, "settings.json")))
                A0, tw = Cm.curve_targets(d)
                out.append((n, sj, A0, tw))
    return out
CASES = cases()
def run(force, which=None):
    res = []
    for n, sj, A0, tw in CASES:
        if which and sj["params"]["probe"] not in which: continue
        cfg, s = Cm.build("v5", sj["params"], sj["scan"], sj["tune"], A0, force)
        sm = Cm.sim_approach(cfg, s)
        res.append((n, sj["params"]["probe"], tw, sm))
    return res
def loss(res):
    L = []; per = {}
    for n, p, tw, sm in res:
        e = []
        for (tp, tf), (sp, sf, fx) in zip(tw, sm):
            if not np.isfinite(tp): continue
            if not np.isfinite(sp): e.append(6.0); continue
            e.append(abs(tp - sp) / 10 + abs(tf - sf) / max(0.3, abs(tf)) * 0.5)
        if not e: continue
        v = float(np.mean(e)); L.append(v); per[n] = round(v, 2)
    return float(np.mean(L)), per
def ev(force):
    try:
        return force, loss(run(force))
    except Exception as ex:
        return force, (99.0, str(ex))
if __name__ == "__main__":
    if sys.argv[1] == "one":
        f = json.loads(sys.argv[2]); t = time.time(); print(ev(f), time.time() - t)
    else:
        G = json.loads(open(sys.argv[2]).read())
        keys = list(G); combos = [dict(zip(keys, v)) for v in itertools.product(*G.values())]
        with ProcessPoolExecutor(4) as ex:
            out = list(ex.map(ev, combos))
        out.sort(key=lambda r: r[1][0])
        json.dump(out, open(sys.argv[3], "w"))
        for f, (l, per) in out[:8]: print(round(l, 3), f)
        print("best per-case", out[0][1][1])
