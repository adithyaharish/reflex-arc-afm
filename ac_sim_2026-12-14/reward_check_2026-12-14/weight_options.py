import json
avg = json.load(open("grid_terms.json"))
def R(a, wF, wT, wP): return -wF * a["over"] - 1.0 * a["img"] - wT * a["time"] - 5.0 * a["crash"] - wP * a["flips"]
for wF, wP in ((20, 0), (100, 0), (100, 0.01), (100, 0.02)):
    print(f"== force weight {wF}, time weight 0.2, flip weight {wP}")
    for fl in (10.0, 20.0, 40.0):
        b = max([a for a in avg if a["flim"] == fl], key=lambda a: R(a, wF, 0.2, wP))
        print(f"  limit {fl:4.0f}: rate {b['rate']:.2f}/s Ki {b['Ki']:6.0f} sp {b['sp']:.1f} A0 {b['A0']:.0f} | over {b['over']:.3f} img {b['img']:.3f} nm time {b['time']:.2f} s flips/line {b['flips']:.0f}")
print("== no force term, time 0.2")
b = max([a for a in avg if a["flim"] == 20.0], key=lambda a: R(a, 0, 0.2, 0))
print(f"  rate {b['rate']:.2f}/s Ki {b['Ki']:.0f} sp {b['sp']:.1f} A0 {b['A0']:.0f} | over(20 nN) {b['over']:.3f} img {b['img']:.3f} flips {b['flips']:.0f}")
