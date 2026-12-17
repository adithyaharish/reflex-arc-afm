"""Reproduce the archived P5 diagnostics offline from a p5 checkout."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from p5_signal import (
    analyze,
    approach_signature,
    flank,
    image_file,
    predict,
    require,
    response,
    signature,
)


def dump_csv(dest, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with dest.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def learn(rows):
    # Each geometry has one vote even if measured at more than one orientation.
    model = {}
    for shape in ("sphere", "punch"):
        rr = sorted({r["actual_nm"] for r in rows if r["actual_shape"] == shape})
        require(len(rr) >= 2, "need two training radii for each shape")
        v = [
            np.mean(
                [r["response"] for r in rows if r["actual_nm"] == R and r["actual_shape"] == shape]
            )
            for R in rr
        ]
        require(np.all(np.diff(v) < 0), "nonmonotone calibration")
        slope, intercept = np.polyfit(v, np.log(rr), 1)
        model[shape] = {
            "slope": float(slope),
            "intercept": float(intercept),
            "lo": float(min(v)),
            "hi": float(max(v)),
        }
    require(model["sphere"]["hi"] < model["punch"]["lo"], "overlapping shape ranges")
    model["split"] = (model["sphere"]["hi"] + model["punch"]["lo"]) / 2
    return model


def score(rows, model="image"):
    out = []
    for v in rows:
        # Remove ALL examples at this radius, including other shapes and slants.
        train = [w for w in rows if w["actual_nm"] != v["actual_nm"]]
        cal = learn(train)
        guess = predict(v["response"], cal)
        err = 100 * abs(guess["radius_nm"] / v["actual_nm"] - 1)
        out.append(
            dict(
                **v,
                **guess,
                split=cal["split"],
                err_pct=err,
                shape_ok=guess["shape"] == v["actual_shape"],
            )
        )
    e = np.array([r["err_pct"] for r in out])
    print(
        model,
        "shape",
        sum(r["shape_ok"] for r in out),
        "/",
        len(out),
        "median / mean / worst absolute %",
        np.round([np.median(e), np.mean(e), e.max()], 3),
        "diagnostic within 15%",
        sum(e <= 15),
    )
    return out


def diagnostics(folder):
    """Diagnose the rejected window using the exact production feature extraction."""
    from p5_solver import compare, measure_branch, solve

    lv = json.loads((folder / "lever.json").read_text())
    with np.load(folder / "raw.npz", allow_pickle=False) as raw:
        z, a, c, stats = measure_branch(raw, lv)
        reason = solve(raw, lv)["reason"]
        phase = raw["Phase"][raw["Segment"] == 0].astype(float)
        baseline = float(np.median(phase[: max(8, len(phase) // 20)]))
    # Diagnostic only. This fit deliberately bypasses the quadrature gate.
    winner, best, _, margin = compare(z, a, c)
    return {
        "run": folder.parent.name + "/" + folder.name,
        "start": stats["start"],
        "points": stats["npts"],
        "free_nm": stats["free_amplitude_nm"],
        "phase0_deg": baseline,
        "threshold_nN": stats["force_threshold_nN"],
        "c_min_nN": stats["c_min_nN"],
        "c_max_nN": stats["c_max_nN"],
        "ratio90": stats["quadrature_ratio_p90"],
        "actual_reason": reason,
        "ungated_best": winner,
        "ungated_log_rms": best["rms"],
        "ungated_gap_bound": best["on_bound"],
        "ungated_margin": margin,
    }


def approach(folder):
    with np.load(folder / "raw.npz", allow_pickle=False) as raw:
        return approach_signature(raw)


def correction(h, b, a, ar, dx, dy):
    from p5_solver import from_height

    def loss(k, rows):
        d = ((h - b) - k * (a - ar))[rows]
        return np.percentile(abs(d - np.median(d)), 95)

    n = len(h) // 2
    k = min(np.linspace(0, 4, 81), key=lambda k: loss(k, slice(None, n)))
    check = slice(n, None)
    ht = h - k * (a - 12)
    hr = b - k * (ar - 12)
    res = from_height(ht[check] * 1e-9, dx * 1e-9, dy * 1e-9, hr[check] * 1e-9)
    return {
        "scale": k,
        "raw_p95_nm": loss(0, check),
        "adjusted_p95_nm": loss(k, check),
        "corrected_status": res["status"],
        "corrected_candidate": res["radius_nm"],
        "corrected_reason": res["reason"],
    }


def earlier(path, out):
    rr = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    rows = []
    for i in range(0, len(rr), 8):
        r = rr[i]
        lines = rr[i + 1 : i + 8]
        assert [v["line"] for v in lines] == list(range(1, 8)) and all(
            v["run_id"] == r["run_id"] for v in lines
        )
        if r["probe"] != "AC240":
            continue
        h, b, a, c, p, q = [
            np.array([x[k][1:] for x in lines])
            for k in (
                "height_tr_nm",
                "height_rt_nm",
                "amp_tr_nm",
                "amp_rt_nm",
                "phase_tr_deg",
                "phase_rt_deg",
            )
        ]
        sp = r["sp"]
        A = r["A0_nm"]
        g = (
            (abs(h - b - np.median(h - b)) < 0.2)
            & (abs(a - A * sp) < 0.25)
            & (abs(c - A * sp) < 0.25)
        )
        row = {
            "profile": r["profile"],
            "free_nm": A,
            "sp": sp,
            "stable_pixels": g.sum(),
            "total_pixels": g.size,
            "radius_label_nm": r["params"]["tip_radius"] * 1e9,
            "shape_label": r["params"]["tip_shape"],
            "phase_deg": np.median((p[g] + q[g]) / 2) if g.any() else None,
        }
        rows.append(row)
    dump_csv(out / "prior_control.csv", rows)


def run(out, previous=None):
    repo = Path(__file__).resolve().parents[1]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    home = repo / "P5_final_phasefix"
    sys.path.insert(1, str(repo / "p5_fold_test"))
    from p5_fold_test import draw_cases

    import checks_data as sim
    from p5_solver import from_height

    bal = home / "balanced_live_patched"
    plan = json.loads((bal / "plan.json").read_text())
    images, curves, controls, tests = [], [], [], []
    dirs = [
        repo / "P5_final" / name / "trial_00"
        for name in ("full_images_live", "full_images_live_detuned")
    ]
    dirs += sorted(bal.glob("trial_*"))
    diag = [diagnostics(f) for f in dirs if (f / "raw.npz").exists()]
    dump_csv(out / "force_audit.csv", diag)
    for f in sorted(bal.glob("trial_*")):
        n = int(f.name.split("_")[-1])
        if n == 0 or not (f / "raw.npz").exists():
            continue
        path = f / "image" / "height.npz"
        lab = {
            "trial": n,
            "actual_shape": plan[n]["shape"],
            "actual_nm": plan[n]["radius_nm"],
            "slant_deg": plan[n]["orientation"],
        }
        info = approach(f)
        curves.append(dict(**lab, **info))
        if not path.exists():
            continue
        h, b, dx, dy, a, ar, p, q = image_file(path)
        sig = signature(h, b, a, ar, p, q)
        wall = flank(h, b, dx, dy)
        orig = from_height(h * 1e-9, dx * 1e-9, dy * 1e-9, b * 1e-9)
        d = h - b
        images.append(
            dict(
                **lab,
                **sig,
                **wall,
                old_status=orig["status"],
                old_reason=orig["reason"],
                trace_fft_bin=1
                + int(np.argmax(np.mean(abs(np.fft.rfft(h, axis=1))[:, 1:], axis=0))),
                max_trace_row=int(np.argmax(a) // a.shape[1]),
                max_trace_col=int(np.argmax(a) % a.shape[1]),
                trace_above_18nm=int(np.sum(a > 18)),
                retrace_above_18nm=int(np.sum(ar > 18)),
                p95_nm=np.percentile(abs(d - np.median(d)), 95),
                cutoff_nm=max(0.8, 0.13 * np.ptp(np.percentile(h, [2, 98]))),
            )
        )
        controls.append(dict(**lab, **correction(h, b, a, ar, dx, dy)))
    ims = score(images)
    curve_scores = score(curves, "curve")
    cal = {"image": learn(images), "curve": learn(curves)}
    cal["image"]["pitch_nm"] = float(np.median([row["pitch_nm"] for row in images]))
    transfer = []
    held = learn([v for v in curves if v["actual_nm"] != 25])
    for folder in dirs[:3]:
        try:
            sig = approach(folder)
            transfer.append(
                dict(
                    run=folder.parent.name,
                    actual_shape="sphere",
                    actual_nm=25,
                    **sig,
                    **predict(sig["response"], held),
                )
            )
        except ValueError as e:
            transfer.append(
                {
                    "run": folder.parent.name,
                    "actual_shape": "sphere",
                    "actual_nm": 25,
                    "reason": str(e),
                }
            )
    dump_csv(out / "flat_transfer.csv", transfer)
    for item in ims:
        train = [v for v in images if v["actual_nm"] != item["actual_nm"]]
        item["cv_in_support"] = not item["beyond_training"]
        # Simple phase-only reparameterization for comparison, same class split.
        same = [v for v in train if v["actual_shape"] == item["shape"]]
        levels = sorted({v["actual_nm"] for v in same})
        means = [np.mean([v["phase_deg"] for v in same if v["actual_nm"] == r]) for r in levels]
        pred = float(np.exp(np.polyval(np.polyfit(means, np.log(levels), 1), item["phase_deg"])))
        item["linear_phase_err_pct"] = abs(pred / item["actual_nm"] - 1) * 100
        check = analyze(
            bal / f"trial_{item['trial']:02d}" / "image" / "height.npz",
            cal["image"],
            probe="AC240",
            free_nm=15.0,
            sp=0.8,
            free_phase_deg=90.0,
            phase_offset_deg=0.0,
        )
        item["full_fit_guard"] = check["status"]
        item["guard_flags"] = " | ".join(check["warnings"])
        # These are sensitivity tests of a frozen map, not additional CV cases.
        for offset in (-0.5, 0.5):
            c, s = response(item["phase_deg"] + offset, 0.8)
            new = predict(s / c, cal["image"])
            old = predict(item["response"], cal["image"])
            item[f"shift_{offset:+.1f}_pct"] = 100 * (new["radius_nm"] / old["radius_nm"] - 1)
    print(
        "Image candidates within fold calibration range:",
        sum(r["cv_in_support"] for r in ims),
        "/",
        len(ims),
    )
    print(
        "Full-data calibration, training images passing guards:",
        sum(r["full_fit_guard"] == "experimental" for r in ims),
        "/",
        len(ims),
    )
    (out / "calibration.json").write_text(json.dumps(cal, indent=2, allow_nan=False) + "\n")
    dump_csv(out / "image_radius_holdout.csv", ims)
    dump_csv(out / "curve_radius_holdout.csv", curve_scores)
    dump_csv(out / "feedback_control.csv", controls)
    for i, case in enumerate(draw_cases(3, 7)):
        path = repo / "p5_fold_test" / "p5_fold_results" / f"case{i:02d}.npz"
        with np.load(path, allow_pickle=False) as data:
            ang = flank(data["Htr"], data["Hrt"], np.diff(data["x"])[0], np.diff(data["y"])[0])
        tests.append(dict(group="fold", case=i, angle_label=case["half_angle"], **ang))
    for group, seq in (
        ("varied", ((sim.grating(**kw), kw) for kw in sim.fresh())),
        ("stress", ((d, kw) for _, _, d, kw in sim.stress())),
    ):
        for i, (frame, kw) in enumerate(seq):
            tests.append(dict(group=group, case=i, angle_label=kw["theta"], **flank(*frame)))
    dump_csv(out / "flank_checks.csv", tests)
    if previous:
        earlier(previous, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--previous", type=Path, help="optional prior twin_force_topup.jsonl")
    args = parser.parse_args()
    try:
        run(args.out, args.previous)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
