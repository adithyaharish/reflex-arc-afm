"""Opt-in SmartAFM acquisition. All labelled trials live here, outside the solver."""
import csv
from dataclasses import dataclass, asdict
import math
import os
from pathlib import Path
import time

import numpy as np
from p5_io import write_json, read_json, lever_only, channels, save_curve
from p5_solver import Reject, empty, calibrate, solve, from_height, combine, tune_phase_sign

SUCCESS = {"done", "finished", "complete", "completed", "success", "succeeded"}
TERMINAL = SUCCESS | {"failed", "error", "cancelled", "canceled", "stopped", "aborted"}
BUSY = {"running", "queued", "pending", "paused", "held", "stopping"}
GROUPS = ("params", "force", "tune", "scan")


def connect(args):
    if not args.live:
        raise Reject("explicit --live required")
    from afm_client import Twin
    key = (Path(args.key_file).expanduser().read_text().strip() if args.key_file
           else os.environ.get("AFM_TWIN_KEY", "").strip())
    if not key:
        raise Reject("supply AFM_TWIN_KEY or --key-file")
    return Twin("https://smartafm.com", key=key)


def same(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (float, int)) and isinstance(b, (float, int)):
        return math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-20)
    return a == b


class Guard:
    """Fail closed. A status check is not an atomic lock, so use exclusive access."""
    def __init__(self, twin):
        self.twin = twin
        self.blocked = False
        self.expected = None
        self.changed = False

    def block(self, message):
        self.blocked = True
        raise RuntimeError(message)

    def idle(self, minutes=0.):
        if self.blocked:
            raise RuntimeError("session blocked, no further writes")
        if not math.isfinite(minutes) or minutes < 0:
            self.block("invalid idle wait")
        end = time.monotonic()+minutes*60
        while True:
            try:
                runs = self.twin.runs()
                if not isinstance(runs, list):
                    raise ValueError
                statuses = [str(r["status"]).lower() for r in runs]
            except Exception:
                self.block("cannot verify run status")
            if any(s not in TERMINAL | BUSY for s in statuses):
                self.block("unknown run status")
            if not any(s in BUSY for s in statuses):
                return
            if time.monotonic() >= end:
                self.block("account is busy")
            time.sleep(min(3., max(0., end-time.monotonic())))

    def snapshot(self):
        try:
            settings = self.twin.settings()
            if not all(isinstance(settings[g], dict) and settings[g] for g in GROUPS):
                raise ValueError
            if not settings["params"].get("probe"):
                raise ValueError
            return {g: dict(settings[g]) for g in GROUPS}
        except Exception:
            self.block("cannot verify settings")

    def before(self):
        self.idle()
        if self.expected is not None and not same(self.expected, self.snapshot()):
            self.block("unexpected settings change, review before restoring")

    def change(self, method, **kwargs):
        self.before()
        self.changed = True
        try:
            value = method(**kwargs)
        except BaseException:
            self.blocked = True  # a timed-out write might already have taken effect
            raise
        self.idle()
        self.expected = self.snapshot()
        if method == self.twin.set:
            for group, patch in kwargs.items():
                if any(not same(self.expected[group].get(k), v) for k, v in patch.items()):
                    raise RuntimeError(f"{group} setting readback mismatch")
        return value

    def acquire(self, method, folder, **kwargs):
        self.before()
        try:
            run = method(**kwargs)
            write_json(folder/"run.json", {"id": run.id})
            end = time.monotonic()+3900
            while True:
                status = str(run.state()["status"]).lower()
                if status in TERMINAL:
                    break
                if status not in BUSY or time.monotonic() >= end:
                    self.block("run terminal status not confirmed")
                time.sleep(2.)
        except BaseException:
            self.blocked = True
            raise
        if self.expected is not None:
            self.idle()
            after = self.snapshot()
            # Only explicitly requested acquisition fields may change. Never
            # overwrite an unrelated change on a later restore.
            allowed_group = "scan" if method == self.twin.image else "force"
            expected = {g: dict(values) for g, values in self.expected.items()}
            for key, value in kwargs.items():
                if key in expected[allowed_group] and same(after[allowed_group].get(key), value):
                    expected[allowed_group][key] = value
            if not same(after, expected):
                self.block("unexpected settings change during acquisition")
            self.expected = after
        if status not in SUCCESS:
            raise RuntimeError("acquisition ended with status " + status)
        return run

    def restore(self, original):
        if not self.changed:
            return "unchanged"
        self.before()
        probe = original["params"]["probe"]
        if self.expected["params"]["probe"] != probe:
            self.change(self.twin.set, params={"probe": probe})
        for group in GROUPS:
            patch = {k: v for k, v in original[group].items()
                     if not same(self.expected[group].get(k), v)}
            if patch:
                self.change(self.twin.set, **{group: patch})
        self.before()
        if not same(self.snapshot(), original):
            self.block("restoration verification failed")
        return "verified"


def collect(guard, folder, lever, **settings):
    folder.mkdir(exist_ok=True)
    write_json(folder/"lever.json", lever)
    run = guard.acquire(guard.twin.force_curve, folder, **settings)
    data = run.force_curve()
    # Keep the full downloaded numerical record before checking branch eligibility.
    # Only the whitelisted channels and lever scalars enter curve.npz or the solver.
    np.savez_compressed(folder/"raw.npz", **data)
    raw = channels(data)
    save_curve(folder/"curve.npz", raw, lever)
    return raw


def observe(twin, args):
    """One new curve on the current setup. No settings lookup, writes, tune or cleanup."""
    lever = lever_only(read_json(args.lever))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    g = Guard(twin)
    g.idle(args.max_wait_min)
    return collect(g, out, lever), lever


def scan_assigned(twin, args, calibration=None):
    """Read current scan geometry, acquire once, optionally resolve one uncertainty.

    No tuning, parameter edits, method-driven changes to frame size, or retries.
    Only the scan subgroup is retained. No tip or sample label goes to the model.
    """
    if not args.live:
        raise Reject("explicit --live required")
    lever = None
    if args.allow_curve:
        if not args.lever or not calibration:
            raise Reject("a frozen reference and lever are required before acquisition")
        lever = lever_only(read_json(args.lever))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    guard = Guard(twin)
    guard.idle(args.max_wait_min)
    def settings():
        scan = twin.settings()["scan"]
        if scan.get("mode") != "AC Mode":
            raise Reject("current scan must be AC Mode")
        return dict(scan)
    before = settings()
    points, lines = int(before["points"]), int(before["lines"])
    w = float(before["scan_size"])
    left, right = map(float, str(before["aspect"]).split(":"))
    if (not np.isfinite([left, right, w]).all() or min(left, right, w) <= 0 or
            not 16 <= points <= 1024 or not 16 <= lines <= 512):
        raise Reject("unsupported frame or missing scan geometry")
    dx, dy = w/points, w*right/left/lines
    folder = out/"image"
    folder.mkdir()
    write_json(folder/"scan.json", before)
    run = guard.acquire(twin.image, folder, hold=False)
    ht, hr = (np.asarray(run.image("Height", direction), float)
              for direction in ("Trace", "Retrace"))
    np.savez_compressed(folder/"height.npz", height_m=ht, retrace_m=hr, dx_m=dx, dy_m=dy)
    if any(a.shape != (lines, points) or not np.isfinite(a).all() for a in (ht, hr)):
        return empty("incomplete frame, no additional acquisition"), None
    if not same(before, settings()):
        return empty("scan settings changed during imaging"), None
    image = from_height(ht, dx, dy, hr)
    write_json(folder/"estimate.json", image)
    if image["status"] == "estimated" or lever is None:
        return image, None
    if not same(before, settings()):
        return empty("scan settings changed before fallback"), None
    raw = collect(guard, out/"curve", lever)
    if not same(before, settings()):
        return empty("scan settings changed during fallback"), None
    return image, solve(raw, lever, calibration)


@dataclass(frozen=True)
class Case:
    probe: str
    shape: str
    radius_nm: int
    target_v: float = .275
    rough_nm: float = 0.
    profile: str = "flat"
    width_nm: int = 0
    orientation: float = 0.


REF = Case("AC240", "sphere", 25)
FULL = ([REF] + [Case("AC240", "sphere", r) for r in (5, 10, 50, 90)] +
        [Case("AC240", "punch", r) for r in (8, 30)] +
        [Case("AC240", "sphere", r, target_v=.500) for r in (10, 50)] +
        [Case("AC240", "sphere", r, rough_nm=1.) for r in (10, 50)] +
        [Case("AC160", "sphere", r) for r in (6, 25, 100)] +
        [Case("AC160", "punch", 20), Case("AC55", "sphere", 7),
         Case("AC55", "sphere", 25), Case("AC55", "punch", 20)])
PLANS = {"quick": [FULL[i] for i in (0, 2, 3, 6, 12)], "full": FULL,
         "transfer": [REF]+[Case("AC240", s, 30, profile=p)
                            for s in ("sphere", "punch")
                            for p in ("flat", "lamellar", "stiff/soft")]}
PLANS["balanced"] = [REF]+[Case("AC240", shape, radius, rough_nm=.3, profile="lamellar",
                              width_nm=w, orientation=angle)
                           for w in (1000, 2000) for angle in (0., 4.)
                           for radius in (10, 25, 45) for shape in ("sphere", "punch")]


def save_tune(folder, tune):
    """Keep the tune sweep and the phase direction read from it."""
    sign, info = tune_phase_sign(tune.get("frequency"), tune.get("phase"), tune.get("f0"), tune.get("q"))
    arrays = {k: np.asarray(tune[k], float) for k in ("frequency", "amplitude", "phase")
              if tune.get(k) is not None}
    np.savez_compressed(folder/"tune.npz", **arrays, f0=float(tune["f0"]), q=float(tune["q"]),
                        drive_frequency=float(tune["drive_frequency"]))
    write_json(folder/"phase_direction.json",
               dict(info, phase_sign=sign, applied=sign if sign else 1,
                    note=None if sign else "direction unknown, default +1 kept"))
    return sign


def phase_check(twin, args):
    """One single tune sweep (auto=False sets no drive) to read the phase direction."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    guard = Guard(twin)
    guard.idle(args.max_wait_min)
    before = guard.snapshot()
    write_json(out/"settings_before.json", before)
    try:
        tune = twin.tune(auto=False)
    except BaseException:
        guard.blocked = True
        raise
    guard.idle()
    if not same(before, guard.snapshot()):
        raise RuntimeError("settings changed during the tune sweep, review settings_before.json")
    return save_tune(out, tune)


def prepare(guard, case, folder=None):
    twin = guard.twin
    guard.change(twin.set, params={"probe": case.probe})
    geometry = (dict(orientation=case.orientation, pitch=183.5e-9, depth=40e-9,
                     duty=.43, sidewall=85.) if case.width_nm else {})
    guard.change(twin.set, params={**geometry, "profile": case.profile, "half_angle": 20.,
                 "roughness_rms": case.rough_nm*1e-9,
                 "tip_shape": case.shape, "tip_radius": case.radius_nm*1e-9},
                 tune={"t_target": case.target_v, "t_percent": 0.})
    t = guard.change(twin.tune, auto=True)
    current = guard.expected["params"]
    for key, val in (("probe", case.probe), ("profile", case.profile),
                     ("tip_shape", case.shape), ("tip_radius", case.radius_nm*1e-9)):
        if not same(current.get(key), val):
            raise RuntimeError("unexpected post-tune " + key)
    sign = save_tune(folder, t) if folder is not None else None
    return lever_only(dict(k=current["k"], Q=t["q"], f0=t["f0"], fd=t["drive_frequency"],
                           phase_sign=sign))


def measured_image(guard, folder, target_v, a0_nm, width_nm=0):
    """Optional uninterrupted frame. Measure amplitude in both directions."""
    dest = folder/"image"
    dest.mkdir()
    n, lines, width, aspect = (256, 32, width_nm*1e-9, 4) if width_nm else (96, 96, 400e-9, 1)
    dx, dy = width/n, width/(lines*aspect)
    run = guard.acquire(guard.twin.image, dest, hold=False, mode="AC Mode", points=n, lines=lines,
                        aspect=f"{aspect}:1", scan_size=width, scan_angle=0., scan_rate=1. if width_nm else 2., gain=10.,
                        setpoint_ac=.80*target_v, phase_offset=0.)
    arrays = {}
    for channel, key in (("Height", "height_m"), ("Amplitude", "amplitude_m"), ("Phase", "phase_deg")):
        for direction in ("Trace", "Retrace"):
            name = key if direction == "Trace" else ("retrace_m" if key == "height_m" else "retrace_"+key)
            arrays[name] = np.asarray(run.image(channel, direction), float)
    np.savez_compressed(dest/"height.npz", **arrays, dx_m=dx, dy_m=dy)
    if any(x.shape != (lines, n) or not np.isfinite(x).all() for x in arrays.values()):
        return empty("incomplete measured image")
    if not a0_nm or not math.isfinite(a0_nm) or a0_nm <= 0:
        return empty("missing measured free amplitude for tracking check")
    ratios = np.stack([arrays["amplitude_m"], arrays["retrace_amplitude_m"]])*1e9/a0_nm
    tracking = float(np.percentile(abs(ratios-.8), 90))
    if tracking > .15:
        return empty("poor measured amplitude tracking", tracking_p90=tracking)
    answer = from_height(arrays["height_m"], dx, dy, arrays["retrace_m"])
    answer["tracking_p90"] = tracking
    return answer


def score(row, result):
    row["status"] = result["status"]
    row["reason"] = result["reason"]
    row["prediction"] = result["shape"]
    row["estimated_nm"] = result["radius_nm"]
    if result["status"] == "estimated":
        row["correct"] = result["shape"] == row["shape"]
        row["abs_error_pct"] = 100*abs(result["radius_nm"]/row["radius_nm"]-1)


def summarize(rows):
    blind = [r for r in rows if r["role"] == "blind"]
    usable = [r for r in blind if r["status"] == "estimated"]
    err = [r["abs_error_pct"] for r in usable]
    correct = sum(r["correct"] for r in usable)
    return dict(planned=len(blind), estimated=len(usable), correct_shape=correct,
                unavailable=len(blind)-len(usable),
                median_abs_error_pct=float(np.median(err)) if err else None,
                worst_abs_error_pct=max(err, default=None))


def report(out, rows, state, error):
    stats = summarize(rows)
    extra = {"status": state, "error": error, **stats}
    write_json(out/"summary.json", extra)
    with (out/"fits.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    message = (f"Blind predictions {stats['estimated']}/{stats['planned']}, "
               f"correct shapes {stats['correct_shape']}/{stats['planned']}. "
               f"Settings {state}. {error or ''}")
    (out/"summary.txt").write_text(message+"\n", encoding="utf8")
    print(message, flush=True)


def run_validation(twin, args):
    if not args.live or not args.dedicated_account:
        raise Reject("validation needs explicit dedicated account access")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    plan = PLANS[args.plan]
    rows = [dict(trial=i, role="blind" if i else "calibration", **asdict(c),
                 status="not_attempted", reason="", prediction=None, estimated_nm=None,
                 correct=None, abs_error_pct=None, phase_sign=None) for i, c in enumerate(plan)]
    guard = Guard(twin)
    error, original, state, ref = "", None, "unchanged", None
    write_json(out/"plan.json", rows)
    active = None
    try:
        guard.idle(args.max_wait_min)
        original = guard.snapshot()
        guard.expected = original
        write_json(out/"settings_before.json", original)
        for i, (row, case) in enumerate(zip(rows, plan)):
            active = row
            dest = out/f"trial_{i:02d}"
            dest.mkdir()
            lever = prepare(guard, case, dest)
            row["phase_sign"] = lever.get("phase_sign")
            raw = collect(guard, dest, lever, force_dist=30e-9, velocity=2e-7, trig_ratio=.3,
                          sample_rate=2000, lpf=1000, dwell=0.)
            if i == 0:
                try:
                    ref = calibrate(raw, lever, REF.radius_nm)
                except Reject as exc:
                    write_json(dest/"reference_failure.json",
                               dict(reason=str(exc), diagnostics=exc.diag))
                    raise
                write_json(out/"reference.json", ref)
                row["status"] = "calibrated"
            else:
                curve = solve(raw, lever, ref)
                image = None
                if args.images or case.width_nm:
                    free = curve["diagnostics"].get("free_amplitude_nm")
                    if not free:
                        baseline = raw["Amplitude"][raw["Segment"] == 0]
                        if len(baseline) >= 8:
                            free = float(np.median(baseline[:8]))*1e9
                    image = measured_image(guard, dest, case.target_v, free, case.width_nm)
                result = combine(image, curve)
                write_json(dest/"result.json", result)
                score(row, result)
            print(f"Trial {i+1}/{len(plan)} {row['status']} {row['reason']}", flush=True)
            write_json(out/"progress.json", rows)
            active = None
    except (Exception, KeyboardInterrupt) as exc:
        error = f"{type(exc).__name__}: {exc}"
        if active is not None:
            active.update(status="failed", reason=error)
    finally:
        if guard.changed:
            try:
                state = guard.restore(original)
            except (Exception, KeyboardInterrupt) as exc:
                state = "unverified"
                error += f" Restoration deferred or incomplete ({exc}). Review settings_before.json when idle."
        report(out, rows, state, error)
    if error:
        return 1
    return 2 if summarize(rows)["unavailable"] else 0
