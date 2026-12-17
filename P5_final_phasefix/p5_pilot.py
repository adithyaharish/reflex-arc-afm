"""Optional dedicated-account experiment only. Replaces tip and sample during validation.
No interaction occurs without all opt-in flags. This is NOT the contest entry.
"""

import argparse
import json
from pathlib import Path

from p5_experiment import Case, Guard, connect, measured_image, prepare, same
from p5_io import write_json
from p5_signal import analyze

# Predeclare test tips. The first and last frames are drift controls.
PANEL = [
    ("sphere", 25, 20),
    ("punch", 32, 14),
    ("sphere", 14, 27),
    ("punch", 40, 27),
    ("sphere", 32, 36),
    ("punch", 14, 36),
    ("sphere", 40, 14),
    ("sphere", 25, 20),
]


def predict_frame(path, cal):
    # Nominal free amplitude / phase based on the tuned protocol, not a direct free measurement.
    return analyze(
        path, cal, probe="AC240", free_nm=15.0, sp=0.8, free_phase_deg=90.0, phase_offset_deg=0.0
    )


def pilot(twin, args):
    if not (args.live and args.dedicated_account and args.change_tip_and_sample):
        raise ValueError("explicit authorization flags required")
    cal = json.loads(Path(__file__).with_name("calibration.json").read_text())["image"]
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=False)
    g = Guard(twin)
    g.idle()
    original = g.snapshot()
    g.expected = original
    write_json(root / "before.json", original)
    records = []
    try:
        for i, (shape, r, angle) in enumerate(PANEL):
            folder = root / f"trial_{i:02d}"
            folder.mkdir()
            trial = Case(
                "AC240",
                shape,
                r,
                rough_nm=0.3,
                profile="lamellar",
                width_nm=1000,
                orientation=0.0,
                half_angle=angle,
            )
            lv = prepare(g, trial, folder)
            write_json(folder / "lever.json", lv)
            p = g.expected["params"]
            if any(
                not same(p.get(k), v)
                for k, v in {
                    "half_angle": angle,
                    "orientation": 0.0,
                    "pitch": 183.5e-9,
                    "depth": 40e-9,
                    "duty": 0.43,
                    "sidewall": 85.0,
                    "roughness_rms": 0.3e-9,
                }.items()
            ):
                raise RuntimeError("setup drift after tune")
            phase = json.loads((folder / "phase_direction.json").read_text())
            if phase.get("phase_sign") != 1 or abs(lv["fd"] - lv["f0"]) > 1:
                raise RuntimeError("tune outside pilot conditions")
            original_fit = measured_image(g, folder, 0.275, 15.0, 1000)
            write_json(folder / "baseline.json", original_fit)
            try:
                res = predict_frame(folder / "image" / "height.npz", cal)
            except (ValueError, KeyError) as e:
                res = {"status": "withhold", "warnings": [str(e)], "radius_nm": None, "shape": None}
            write_json(folder / "prediction.json", res)
            # Labels enter only after prediction has been written.
            record = {
                "i": i,
                "control": i in (0, len(PANEL) - 1),
                "actual_shape": shape,
                "actual_nm": r,
                "actual_deg": angle,
                "status": res["status"],
                "predicted_shape": res["shape"],
                "predicted_nm": res["radius_nm"],
                "apparent_deg": res.get("flank", {}).get("candidate_deg"),
                "phase_deg": res.get("signature", {}).get("phase_deg"),
            }
            if res["radius_nm"] is not None:
                record.update(
                    error_pct=100 * abs(res["radius_nm"] / r - 1), shape_ok=shape == res["shape"]
                )
            records.append(record)
            write_json(root / "scores.json", records)
            print(i, res["status"], flush=True)
    finally:
        try:
            state = g.restore(original)
        except BaseException:
            write_json(root / "restoration.json", {"state": "unverified", "check": "before.json"})
            raise
        write_json(root / "restoration.json", {"state": state})
    phases = [records[i]["phase_deg"] for i in [0, -1]]
    drift = abs(phases[1] - phases[0]) if None not in phases else None
    controls_ok = all(r.get("shape_ok") and r["error_pct"] <= 15 for r in records if r["control"])
    test = [r for r in records if not r["control"]]
    errors = [r["error_pct"] for r in test if r.get("shape_ok")]
    result = {
        "phase_drift_deg": drift,
        "controls_consistent": controls_ok and drift is not None and drift <= 0.1,
        "test_count": len(test),
        "emitted": sum(r["predicted_nm"] is not None for r in test),
        "shape_correct": len(errors),
        "within_15pct_and_correct": sum(x <= 15 for x in errors),
        "worst_pct_correct_shape": max(errors, default=None),
    }
    write_json(root / "summary.json", result)
    print(json.dumps(result))
    return 0 if result["controls_consistent"] and result["within_15pct_and_correct"] == 6 else 2


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("live", "dedicated-account", "change-tip-and-sample"):
        ap.add_argument("--" + arg, action="store_true", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    args.key_file = None
    raise SystemExit(pilot(connect(args), args))
