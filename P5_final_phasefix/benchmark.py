"""Reproducible, key-free trials. No labels or metadata are passed to the estimator."""
import csv
from pathlib import Path
import sys
from checks_data import grating, fresh, development, stress, grains
from synthetic import example
from p5_solver import from_height, combine, solve, calibrate


def cases():
    for label, plan in (("development", development()), ("varied", fresh())):
        for kw in plan:
            yield label, kw["radius"], kw.get("punch", False), grating(**kw), kw
    for radius, punch, data, kw in stress():
        yield "stress",radius,punch,data,kw
    for shape in [False,True]:
        for radius in [7.,15.,25.,40.]:
            yield "peaks", radius, shape, grains(radius,shape), {}
    for kind in ["sine","saw"]:
        yield kind,25.,False,grating(kind=kind),{}


def assess(path):
    counts = {}
    def row(group, r, punch, result, kw):
        shape = "punch" if punch else "sphere"
        verdict = "withheld"
        value = result["radius_nm"]
        err = None
        if value is not None:
            err = 100*abs(value/r-1)
            verdict = "pass" if err <= 15 and result["shape"] == shape else "miss"
        summary = counts.setdefault((group,shape), dict(passed=0,missed=0,withheld=0))
        summary[{"pass":"passed","miss":"missed","withheld":"withheld"}[verdict]] += 1
        writer.writerow([group, shape, r, kw.get("width"), kw.get("angle"), result["shape"],
                         value, err, verdict, result["decision"], result["reason"]])
    with Path(path).open("x",encoding="utf8",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["set","actual_shape","actual_nm","width_nm","angle_deg",
                         "predicted_shape","predicted_nm","abs_error_pct","outcome","route","reason"])
        ref = calibrate(*example(),25)
        for group, r, punch, (a,b,dx,dy), kw in cases():
            image = from_height(a*1e-9, dx*1e-9, dy*1e-9, b*1e-9)
            row(group, r, punch, combine(image), kw)
            if group == "stress":
                # Reuse the same 24 images for three what-if comparisons. Only an
                # unresolved image receives a separate idealized matching curve.
                for label, scale in (("paired_same_H",1.),("paired_H_plus_40pct",1.4),
                                     ("paired_H_bounded",1.4)):
                    curve = None
                    if image["status"] != "estimated":
                        data,lever = example("punch" if punch else "sphere", r,
                                             H=.064*scale, delta=.015)
                        reference = dict(ref, H_relative_bound_pct=40.) if label=="paired_H_bounded" else ref
                        curve = solve(data, lever, reference)
                    row(label, r, punch, combine(image, curve), kw)
            f.flush()
        # These are independent ideal curve fixtures, not paired physical twin measurements.
        for probe in ("AC240","AC160","AC55"):
            for punch in (False,True):
                for radius in (7,25,50):
                    data, lever = example("punch" if punch else "sphere", radius, probe, delta=.015)
                    row("curve_"+probe, radius, punch, combine(None, solve(data,lever,ref)),{})
    for key, stat in counts.items():
        print(*key,stat)


if __name__ == "__main__":
    assess(sys.argv[1] if len(sys.argv)>1 else "offline_results.csv")
