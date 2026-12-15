"""Reward = safety block (same for every sub-task) + goal block (shares per sub-task).
safety = 0.45*Over/1% + 5*Crash (+ 0.05*Reflex/10%, zero here: no reflexes in sim yet)
goal   = sum(share_k * term_k / ref_k), shares sum to 1."""
import json
avg = json.load(open("profile_grid_terms.json"))
REF = dict(img=0.5, flips=50.0, time=1.0, force=10.0, wrong=0.05)
def score(a, sh, flim, want_rep):
    t = dict(img=a["img"], flips=a["flips"], time=a["time"], force=a["fmed"], wrong=(1 - a["rep"]) if want_rep else a["rep"])
    safety = 0.45 * a[f"over{flim}"] / 0.01 + 5 * a["crash"]
    return -safety - sum(s * t[k] / REF[k] for k, s in sh.items())
P = [("Sub-task 1: best image under max force", dict(img=.55, flips=.25, time=.20), True, (10, 20, 40)),
     ("Sub-task 2: stable repulsive, lowest force", dict(force=.45, wrong=.30, img=.15, flips=.05, time=.05), True, (40,)),
     ("Sub-task 3: fastest attractive scan", dict(time=.45, wrong=.30, img=.20, flips=.05), False, (40,))]
for name, sh, want_rep, lims in P:
    print("==", name, sh)
    for fl in lims:
        b = max(avg, key=lambda a: score(a, sh, fl, want_rep))
        print(f"  limit {fl:2d} nN: rate {b['rate']:.2f}/s Ki {b['Ki']:6.0f} sp {b['sp']:.2f} A0 {b['A0']:2.0f} nm | img {b['img']:.3f} nm, time {b['time']:.2f} s, "
              f"flips {b['flips']:5.1f}, repulsive {b['rep']*100:3.0f} %, median F {b['fmed']:5.1f} nN, max F {b['fmax']:6.1f} nN, over {b[f'over{fl}']:.3f}")
# how much attractive-mode imaging wins sub-task 1: best repulsive-only option at 20 nN
sh = dict(img=.55, flips=.25, time=.20)
b = max([a for a in avg if a["rep"] > 0.9], key=lambda a: score(a, sh, 20, True))
print(f"  (best REPULSIVE option for sub-task 1 at 20 nN: rate {b['rate']}/s Ki {b['Ki']:.0f} sp {b['sp']} A0 {b['A0']:.0f} | img {b['img']:.3f}, median F {b['fmed']:.1f}, max F {b['fmax']:.1f}, score {score(b, sh, 20, True):.2f};"
      f" attractive best score {max(score(a, sh, 20, True) for a in avg):.2f})")
