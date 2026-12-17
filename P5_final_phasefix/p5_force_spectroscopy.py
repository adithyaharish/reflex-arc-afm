#!/usr/bin/env python3
"""Blind P5 solver. All acquisition requires an explicit --live command."""
import argparse
import json
from pathlib import Path
import sys
from p5_io import load_curve, load_height, read_json, write_json
from p5_solver import solve, calibrate, combine, image_result, from_height, Reject, empty


def image_input(args):
    try:
        if args.image_result:
            return image_result(read_json(args.image_result))
        if args.height:
            return from_height(*load_height(args.height))
    except (KeyError, ValueError, OSError) as exc:
        return empty(f"image input failed: {exc}")
    return None


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    commands.add_parser("test", help="only offline tests, no key")
    demo = commands.add_parser("demo", help="offline image and optional curve fallback examples")
    demo.add_argument("--out", default="p5_demo", help="new output directory")
    ref = commands.add_parser("calibrate", help="fit a known sphere offline")
    ref.add_argument("--curve", required=True)
    ref.add_argument("--lever")
    ref.add_argument("--radius-nm", type=float, required=True)
    ref.add_argument("--h-tolerance-pct", type=float, help="independent bound on effective H variation in percent")
    ref.add_argument("--out", default="reference.json")
    estimate = commands.add_parser("estimate", help="blind estimate on saved measurements")
    estimate.add_argument("--curve")
    obs = commands.add_parser("observe", help="opt in to one curve with the current settings")
    experiment = commands.add_parser("validate", help="changes known tips and sample on a dedicated twin")
    scan = commands.add_parser("scan", help="one current-settings image, optional single fallback curve")
    scan.add_argument("--save-ac", action="store_true", help="also save measured phase and amplitude, both directions")
    scan.add_argument("--allow-curve", action="store_true", help="permit one extra curve only when unresolved")
    scan.add_argument("--lever", help="lever calibration, required for fallback")
    scan.add_argument("--calibration", help="independent reference, required for fallback")
    check = commands.add_parser("phase-check", help="one tune sweep, no drive change: read the phase direction")
    for cmd in [obs, experiment, scan, check]:
        cmd.add_argument("--live", action="store_true", required=True,
                         help="explicitly allow new SmartAFM runs")
        cmd.add_argument("--key-file")
        cmd.add_argument("--max-wait-min", type=float, default=0.,
                         help="initial idle wait only, fail closed once started")
        cmd.add_argument("--out", required=True, help="new output directory")
    for cmd in [estimate, obs]:
        cmd.add_argument("--lever", required=cmd is obs, help="JSON with k, Q, f0, fd and optional phase_sign")
        cmd.add_argument("--calibration", help="frozen reference.json")
        images = cmd.add_mutually_exclusive_group()
        images.add_argument("--image-result", help="team v6/v6.1 p5_result.json for this same tip")
        images.add_argument("--height", help="measured heights or teammate's caseNN.npz")
    estimate.add_argument("--out", default="p5_result.json")
    experiment.add_argument("--plan", choices=["quick", "full", "transfer", "balanced"], default="quick")
    experiment.add_argument("--continue-images", action="store_true",
                            help="with --images, preserve failed reference and score images alone")
    experiment.add_argument("--images", action="store_true", help="also collect measured height and amplitude frames")
    experiment.add_argument("--dedicated-account", action="store_true", required=True,
                            help="confirm exclusive access and allow known tip and sample changes")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "test":
        import unittest
        tests = unittest.defaultTestLoader.discover(str(Path(__file__).parent), pattern="test_p5*.py")
        return 0 if tests.countTestCases() and unittest.TextTestRunner(verbosity=2).run(tests).wasSuccessful() else 1
    try:
        if args.command == "demo":
            from checks_data import save_example, grating
            from synthetic import demo
            import numpy as np
            folder=Path(args.out)
            demo(folder)
            save_example(folder/"sharp.npz")
            a,b,x,y=grating(punch=True,radius=30.)
            np.savez_compressed(folder/"flat_end.npz",height_m=a*1e-9,retrace_m=b*1e-9,
                                dx_m=x*1e-9,dy_m=y*1e-9)
            ref=calibrate(*load_curve(folder/"reference.npz"),25.)
            write_json(folder/"synthetic_reference.json",ref)
            for name in ("sharp","flat_end"):
                im=from_height(*load_height(folder/(name+".npz")))
                cv=None
                if im["status"] != "estimated" and name=="flat_end":
                    cv=solve(*load_curve(folder/"unknown.npz"),ref)
                answer=combine(im,cv)
                write_json(folder/(name+".json"),answer)
                print(name,answer["decision"],answer["shape"],answer["radius_nm"],"nm")
            print("Synthetic examples only. Do not use this reference with instrument data.")
            return 0
        if args.command == "validate":
            if args.continue_images and not args.images:
                raise Reject("--continue-images requires --images")
            from p5_experiment import run_validation, connect
            return run_validation(connect(args), args)
        if args.command == "phase-check":
            from p5_experiment import phase_check, connect
            sign = phase_check(connect(args), args)
            where = Path(args.out)/"phase_direction.json"
            if sign is None:
                print(f"Phase direction unclear, see {where}. Leave phase_sign out of lever.json.")
                return 2
            print(f"phase_sign = {sign}. Add \"phase_sign\": {sign} to lever.json. Details in {where}")
            return 0
        out = Path(args.out)
        if out.exists():
            raise Reject("choose a fresh --out path to preserve previous results")
        if args.command == "calibrate":
            raw, lever = load_curve(args.curve, args.lever)
            ref = calibrate(raw, lever, args.radius_nm, args.h_tolerance_pct)
            write_json(out, ref)
            print(f"Calibration saved to {out}, H = {ref['H_J']:.6g} J")
            return 0
        if args.command == "estimate" and not (args.curve or args.image_result or args.height):
            raise Reject("supply --curve, --image-result or --height")
        image = None if args.command == "scan" else image_input(args)
        if args.calibration and args.command == "estimate" and not args.curve:
            raise Reject("--calibration requires a force curve")
        calibration = read_json(args.calibration) if args.calibration else None
        if calibration is not None:
            if calibration.get("model") != "p5-sphere-reference-v1":
                raise Reject("expected a frozen reference.json from calibrate")
            from p5_solver import numeric
            numeric(calibration.get("H_J"), "reference H_J")
        curve = None
        if args.command == "scan":
            from p5_experiment import scan_assigned, connect
            if args.allow_curve and not (args.lever and calibration):
                raise Reject("--allow-curve requires --lever and --calibration")
            if not args.allow_curve and (args.lever or calibration):
                raise Reject("enable --allow-curve to use spectroscopy inputs")
            image, curve = scan_assigned(connect(args), args, calibration)
            out = out / "p5_result.json"
        elif args.command == "observe":
            from p5_experiment import observe, connect
            raw, lever = observe(connect(args), args)
            curve = solve(raw, lever, calibration)
            out = out / "p5_result.json"
        elif args.curve:
            try:
                raw, lever = load_curve(args.curve, args.lever)
                curve = solve(raw, lever, calibration)
            except (OSError, ValueError, KeyError) as exc:
                curve = empty(f"curve input failed: {exc}")
        result = combine(image, curve)
        write_json(out, result)
        print(json.dumps({k: result[k] for k in ("status", "decision", "shape", "radius_nm", "confidence", "reason")}))
        print(f"Saved {out}")
        return 0 if result["status"] == "estimated" else 2
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"P5 stopped: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
