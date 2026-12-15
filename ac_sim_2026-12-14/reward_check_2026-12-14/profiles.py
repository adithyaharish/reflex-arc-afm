"""Reward as shares: r = -sum(share_k * term_k / ref_k) - 5*crash (reflex term 0 here: no reflexes in sim yet)."""
import json
avg = json.load(open("profile_grid_terms.json"))
REF = dict(over=0.01, img=0.5, flips=50.0, time=1.0, force=10.0, wrong=0.05)
def terms(a, flim, want_rep):
    return dict(over=a[f"over{flim}"], img=a["img"], flips=a["flips"], time=a["time"], force=a["fmed"],
                wrong=(1 - a["rep"]) if want_rep else a["rep"])
def score(a, shares, flim=20, want_rep=True):
    t = terms(a, flim, want_rep)
    return -sum(s * t[k] / REF[k] for k, s in shares.items()) - 5 * a["crash"]
P = {
 "current weights (as shares)": (dict(over=.45, img=.23, flips=.23, time=.09), True),
 "Sub-task 1: best image under max force": (dict(over=.40, img=.40, flips=.10, time=.10), True),
 "Sub-task 2: stable repulsive, lowest force": (dict(force=.40, wrong=.30, flips=.10, img=.15, time=.05), True),
 "Sub-task 3: fastest attractive scan": (dict(time=.40, wrong=.30, img=.20, flips=.10), False),
}
for name, (sh, want_rep) in P.items():
    print("==", name, sh)
    for flim in ((10, 20, 40) if "over" in sh else (20,)):
        b = max(avg, key=lambda a: score(a, sh, flim, want_rep))
        print(f"  limit {flim:2d} nN: rate {b['rate']:.2f}/s Ki {b['Ki']:6.0f} sp {b['sp']:.2f} A0 {b['A0']:2.0f} nm | img {b['img']:.3f} nm, time {b['time']:.2f} s, "
              f"flips {b['flips']:5.1f}, repulsive {b['rep']*100:3.0f} %, median F {b['fmed']:5.1f} nN, max F {b['fmax']:6.1f} nN, over{flim} {b[f'over{flim}']:.3f}")
