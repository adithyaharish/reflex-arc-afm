#!/usr/bin/env python3
"""
p5_force_spectroscopy.py -- Problem 5 test: tip radius and shape from the van der Waals force law.

Idea
  A blunter tip feels a stronger van der Waals pull. One phase reading cannot tell a big tip far
  from the surface from a small tip close to it, so we measure the pull at many known heights:
    * route "curve": an AC force curve (amplitude and phase against the z sensor), and
    * route "image": one image whose setpoint is stepped every few lines (Height gives the shift).
  Harmonic balance turns each (amplitude, phase) into the in-phase tip force C, which depends only on
  the conservative force law, not on damping:
      C = k (1 - u^2) A - F0 cos(phi),   u = f_drive / f0,   F0 = k A0 sqrt((1 - u^2)^2 + (u/Q)^2)
  and we fit  C(d0, A) = (1/pi) Int F(d0 + A (1 + cos t)) cos t dt  with
      sphere:  F = -H R / (6 d^2)          (exponent 2)
      punch:   F = -H R^2 / (6 d^3)        (flat end of radius R; exponent 3)
  Unknowns per tip: the prefactor and where the surface is. The exponent gives the shape, the prefactor
  gives R once the twin's Hamaker constant H is known. H is calibrated ONCE, on one tip (AC240 sphere
  25 nm, curve route); every other tip, probe, amplitude and roughness is a blind prediction.

Safety on a shared account (one twin per key: settings are shared by everyone using it)
  * Before every change and every run, waits until no run that this script did not start is queued
    or running (gives up after --max-wait-min and restores).
  * Saves all settings at the start and puts them back at the end, also after an error or Ctrl+C.
  * Deletes its own runs from the server after reading them.
  * Never sets or reads anything in the judged path: this is a calibration/validation experiment that
    sets tips on purpose. Do not import it into a judged script.

Run (see README.md; afm_client.py sits next to this file):
  export AFM_TWIN_KEY=afm_...        # your key; never printed or written to a file
  python p5_force_spectroscopy.py --quick        # 5 tips, force curves only, a few minutes
  python p5_force_spectroscopy.py                # all 15 tips, force curves only
  add --images to also try the in-image route (experimental: ill-conditioned in our simulator,
  because lowering the setpoint barely changes the closest approach; about 1 min per tip)
Outputs (in --out, default ./p5_force_results): fits.csv, blocks.csv, curves.npz, summary.txt
Only the short summary is printed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback

import numpy as np

URL = "https://smartafm.com"
A_MIN_NM = 0.2           # contact distance floor in the force law (nm)
THETA = np.linspace(0.0, 2.0 * np.pi, 4001)[:-1]
COS = np.cos(THETA)

# ----------------------------------------------------------------------------------------------------
# Experiment design (true tips are set on purpose: this is calibration/validation, never a judged run)
# ----------------------------------------------------------------------------------------------------
FULL = [
    # group key, probe, free amplitude target (V), roughness (nm), shape, R (nm)
    ("AC240_A15", "AC240", 0.275, 0.0, "sphere", 25),   # calibration tip (curve route) and image route
    ("AC240_A15", "AC240", 0.275, 0.0, "sphere", 5),
    ("AC240_A15", "AC240", 0.275, 0.0, "sphere", 10),
    ("AC240_A15", "AC240", 0.275, 0.0, "sphere", 50),
    ("AC240_A15", "AC240", 0.275, 0.0, "sphere", 90),
    ("AC240_A15", "AC240", 0.275, 0.0, "punch", 8),
    ("AC240_A15", "AC240", 0.275, 0.0, "punch", 30),
    ("AC240_A27", "AC240", 0.500, 0.0, "sphere", 10),   # another free amplitude
    ("AC240_A27", "AC240", 0.500, 0.0, "sphere", 50),
    ("AC240_rough", "AC240", 0.275, 1.0, "sphere", 10),  # rough surface
    ("AC240_rough", "AC240", 0.275, 1.0, "sphere", 50),
    ("AC160_A11", "AC160", 0.275, 0.0, "sphere", 6),    # another probe, no recalibration
    ("AC160_A11", "AC160", 0.275, 0.0, "sphere", 25),
    ("AC160_A11", "AC160", 0.275, 0.0, "sphere", 100),
    ("AC160_A11", "AC160", 0.275, 0.0, "punch", 20),
]
QUICK = [FULL[0], FULL[2], FULL[3], FULL[6], FULL[12]]
CAL = ("AC240_A15", "sphere", 25)

# image route: setpoint ratio per block. Dense near 1, where the closest approach still changes:
# deeper down the feedback mostly shrinks the oscillation and the distance barely moves.
BLOCK_RATIOS = [0.98, 0.96, 0.94, 0.92, 0.90, 0.85, 0.80, 0.70]
LINES_PER_BLOCK = 6
SKIP_LINES = 2                                        # settling lines after each setpoint step


# ----------------------------------------------------------------------------------------------------
# Physics
# ----------------------------------------------------------------------------------------------------
def harmonic_balance(A_nm, phi_deg, A0_nm, k, Q, f0, fd):
    """In-phase (conservative) and quadrature (dissipative) tip force, nN. Free lever -> 0, 0."""
    u = fd / f0
    F0 = k * A0_nm * math.hypot(1 - u * u, u / Q)
    ph = np.radians(phi_deg)
    C = k * (1 - u * u) * A_nm - F0 * np.cos(ph)
    S = F0 * np.sin(ph) - k * u / Q * A_nm
    return C, S


def free_phase_deg(Q, f0, fd):
    u = fd / f0
    return math.degrees(math.atan2(u / Q, 1 - u * u))


def C_model(d0_nm, A_nm, K, n):
    """(1/pi) Int F(d0 + A(1+cos t)) cos t dt for F = -K / d^n (nN, nm)."""
    d = np.maximum(np.asarray(d0_nm)[:, None] + np.asarray(A_nm)[:, None] * (1.0 + COS[None, :]), A_MIN_NM)
    F = -K / d ** n
    return 2.0 * np.mean(F * COS[None, :], axis=1)


def fit_law(z_nm, A_nm, C_nN, n_fixed=None):
    """Fit C = C_model(z - A + c, A; K, n). z: lever position (larger = farther). Returns dict."""
    from scipy.optimize import least_squares
    z, A, C = map(np.asarray, (z_nm, A_nm, C_nN))
    ok = C > 0.003
    z, A, C = z[ok], A[ok], C[ok]
    if len(C) < 3:
        return None
    # start: deepest point 0.6 nm from the surface, K scaled to the data
    c0 = 0.6 - float(np.min(z - A))
    best = None
    for n0 in ([n_fixed] if n_fixed else [2.0, 3.0]):
        base = C_model(z - A + c0, A, 1.0, n0)
        K0 = float(np.median(C / np.maximum(base, 1e-12)))
        p0 = [math.log(max(K0, 1e-6)), c0] + ([] if n_fixed else [n0])

        def res(p):
            n = n_fixed if n_fixed else p[2]
            m = C_model(z - A + p[1], A, math.exp(p[0]), n)
            return np.log(np.maximum(m, 1e-9)) - np.log(C)
        lo = [-30, c0 - 30] + ([] if n_fixed else [1.2])
        hi = [30, c0 + 30] + ([] if n_fixed else [5.0])
        try:
            r = least_squares(res, p0, bounds=(lo, hi), x_scale="jac", max_nfev=4000)
        except Exception:  # noqa: BLE001
            continue
        rms = float(np.sqrt(np.mean(r.fun ** 2)))
        if best is None or rms < best["rms"]:
            best = dict(K=math.exp(r.x[0]), c=float(r.x[1]), n=float(n_fixed or r.x[2]), rms=rms, npts=int(len(C)))
    return best


def radius_from(K, shape, H):
    return 6.0 * K / H if shape == "sphere" else math.sqrt(max(6.0 * K / H, 0.0))


# ----------------------------------------------------------------------------------------------------
# Twin helpers (shared-account safe)
# ----------------------------------------------------------------------------------------------------
class Guard:
    def __init__(self, twin, max_wait_min):
        self.twin, self.ours, self.max_wait = twin, set(), max_wait_min * 60.0

    def foreign_active(self):
        try:
            runs = self.twin.runs()
        except Exception:  # noqa: BLE001
            return []
        return [r for r in runs if r.get("status") in ("queued", "running") and r.get("id") not in self.ours]

    def wait_idle(self, what=""):
        t0 = time.time()
        warned = False
        while True:
            act = self.foreign_active()
            if not act:
                return
            if not warned:
                print(f"  waiting: another run is active on this account ({act[0].get('id')}); not touching settings {what}")
                warned = True
            if time.time() - t0 > self.max_wait:
                raise RuntimeError("another run stayed active too long; stopping without changing anything more")
            time.sleep(15)


def snapshot(twin):
    return json.loads(json.dumps(twin.settings()))


def restore(twin, snap):
    """Put every group back. Probe first (it loads lever and tip values), then the rest."""
    p = dict(snap.get("params", {}))
    probe = p.pop("probe", None)
    try:
        if probe:
            twin.set(params={"probe": probe})
    except Exception as e:  # noqa: BLE001
        print("  restore probe failed:", e)
    for grp in ("params", "force", "tune", "scan"):
        vals = p if grp == "params" else dict(snap.get(grp, {}))
        try:
            twin.set(**{grp: vals})
        except Exception:  # noqa: BLE001
            for kk, vv in vals.items():          # one by one, skipping keys the server will not take
                try:
                    twin.set(**{grp: {kk: vv}})
                except Exception:  # noqa: BLE001
                    pass


def col(d, *names):
    for n in names:
        for k in d:
            if k.lower().startswith(n.lower()):
                return np.asarray(d[k], float)
    raise KeyError(f"none of {names} in {list(d)}")


# ----------------------------------------------------------------------------------------------------
# Measurements
# ----------------------------------------------------------------------------------------------------
def set_group(twin, guard, probe, t_target):
    guard.wait_idle("(probe/tune)")
    twin.set(params={"probe": probe})
    twin.set(params={"profile": "flat", "half_angle": 20.0}, tune={"t_target": float(t_target)})
    t = twin.tune(auto=True)
    st = twin.settings()
    k = float(st["params"]["k"])
    return dict(k=k, Q=float(t["q"]), f0=float(t["f0"]), fd=float(t["drive_frequency"]), t_target=float(t_target))


def measure_curve(twin, guard, lever):
    guard.wait_idle("(force curve)")
    run = twin.force_curve(force_dist=30e-9, velocity=2e-7, trig_ratio=0.3, sample_rate=2000, lpf=1000, dwell=0.0)
    guard.ours.add(run.id)
    run.wait()
    c = run.force_curve()
    try:
        run.delete()
    except Exception:  # noqa: BLE001
        pass
    z = col(c, "ZSensor") * 1e9
    A = col(c, "Amplitude") * 1e9
    ph = col(c, "Phase")
    defl = col(c, "Deflection") * 1e9 if any(k.lower().startswith("deflection") for k in c) else np.zeros_like(z)
    seg = col(c, "Segment") if any(k.lower().startswith("segment") for k in c) else np.zeros_like(z)
    app = seg == seg[0]
    z, A, ph, defl = z[app], A[app], ph[app], defl[app]
    nfree = max(5, len(A) // 20)
    A0 = float(np.median(A[:nfree]))
    ph_free_meas = float(np.median(ph[:nfree]))
    ph_off = ph_free_meas - free_phase_deg(lever["Q"], lever["f0"], lever["fd"])
    # lever position: the z sensor moves toward the sample during approach; orient it so that larger = farther
    zpos = z if z[-1] > z[0] else -z
    zpos = zpos - zpos[0]
    zpos = -zpos if zpos[-1] > 0 else zpos       # approach: farther -> nearer, so position decreases
    pos = zpos + defl
    C, S = harmonic_balance(A, ph - ph_off, A0, lever["k"], lever["Q"], lever["f0"], lever["fd"])
    # use the attractive branch: from first interaction until C first turns non-positive
    inter = np.where(A < 0.98 * A0)[0]
    if len(inter) == 0:
        return None
    i0 = inter[0]
    neg = np.where(C[i0:] <= 0)[0]
    i1 = i0 + (neg[0] if len(neg) else len(C) - i0)
    sel = slice(i0, i1)
    return dict(pos=pos[sel], A=A[sel], C=C[sel], S=S[sel], A0_nm=A0, phase_offset=ph_off,
                raw=dict(z=z, A=A, ph=ph, defl=defl))


def measure_image(twin, guard, lever, A0_nm):
    """Setpoint stepped every LINES_PER_BLOCK lines in one 200 nm image; Height and Phase per block."""
    guard.wait_idle("(stepped image)")
    sp_V = [r * lever["t_target"] for r in BLOCK_RATIOS]
    n_lines = LINES_PER_BLOCK * len(BLOCK_RATIOS)
    run = twin.image(hold=True, mode="AC Mode", points=64, lines=n_lines, scan_size=200e-9, scan_rate=2.0,
                     gain=10.0, setpoint_ac=sp_V[0], phase_offset=0.0)
    guard.ours.add(run.id)
    rows = []
    for line in run.lines(channels=["Height", "Phase"]):
        i = line.number
        b = min(i // LINES_PER_BLOCK, len(sp_V) - 1)
        if i % LINES_PER_BLOCK >= SKIP_LINES:
            h = np.nanmedian(np.r_[line.data["Height"]["Trace"], line.data["Height"]["Retrace"]]) * 1e9
            p = np.nanmedian(np.r_[line.data["Phase"]["Trace"], line.data["Phase"]["Retrace"]])
            rows.append((b, h, p))
        if i + 1 >= n_lines:
            break
        nb = min((i + 1) // LINES_PER_BLOCK, len(sp_V) - 1)
        run.next(scan={"setpoint_ac": sp_V[nb]})
    try:
        run.wait()
        run.delete()
    except Exception:  # noqa: BLE001
        pass
    rows = np.array(rows)
    out = []
    for b in range(len(sp_V)):
        r = rows[rows[:, 0] == b]
        if len(r):
            out.append(dict(block=b, ratio=BLOCK_RATIOS[b], A_nm=BLOCK_RATIOS[b] * A0_nm,
                            height_nm=float(np.median(r[:, 1])), phase_deg=float(np.median(r[:, 2]))))
    return out


# ----------------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--client-dir", default=os.path.dirname(os.path.abspath(__file__)),
                    help="folder that holds afm_client.py (default: this script's folder)")
    ap.add_argument("--key-file", default="", help="read the API key from this file instead of AFM_TWIN_KEY")
    ap.add_argument("--out", default="p5_force_results")
    ap.add_argument("--quick", action="store_true", help="5 tips instead of 15")
    ap.add_argument("--images", action="store_true", help="also try the in-image route (experimental; ~1 min per tip)")
    ap.add_argument("--max-wait-min", type=float, default=30.0)
    a = ap.parse_args(argv)

    key = os.environ.get("AFM_TWIN_KEY", "")
    if a.key_file:
        with open(os.path.expanduser(a.key_file)) as f:
            key = f.read().strip()
    if not key:
        sys.exit("No API key: export AFM_TWIN_KEY=afm_...  or pass --key-file FILE (the key is never printed or saved).")
    sys.path.insert(0, os.path.abspath(a.client_dir))
    from afm_client import Twin  # noqa: E402

    os.makedirs(a.out, exist_ok=True)
    twin = Twin(URL, key=key)
    guard = Guard(twin, a.max_wait_min)
    guard.wait_idle("(start)")
    snap = snapshot(twin)
    with open(os.path.join(a.out, "settings_before.json"), "w") as f:
        json.dump(snap, f, indent=1)

    plan = QUICK if a.quick else FULL
    curves, blocks, meas, skipped = {}, [], [], []
    t_start = time.time()
    try:
        lever, cur_group = None, None
        for group, probe, tt, rough, shape, R in plan:
            if group != cur_group:
                lever = set_group(twin, guard, probe, tt)
                cur_group = group
                print(f"[{group}] {probe}: k={lever['k']:.3g} N/m, Q={lever['Q']:.0f}, f0={lever['f0']:.0f} Hz, drive={lever['fd']:.0f} Hz")
            guard.wait_idle("(tip)")
            tag = f"{group}|{shape}|{R}"
            try:
                twin.set(params={"tip_shape": shape, "tip_radius": float(f"{R}e-9"), "roughness_rms": float(f"{rough}e-9")})
                cv = measure_curve(twin, guard, lever)
            except RuntimeError:
                raise                       # the guard gave up waiting: stop and restore
            except Exception as e:  # noqa: BLE001
                print(f"  {tag}: failed ({type(e).__name__}: {e}); next tip")
                skipped.append(tag)
                continue
            if cv is None or len(cv["C"]) < 3:
                print(f"  {tag}: no attractive branch in the force curve (repulsive at once?)")
                skipped.append(tag)
                if cv is None:
                    continue
            curves[tag] = cv["raw"]
            m = dict(group=group, probe=probe, A0_nm=cv["A0_nm"], roughness_nm=rough, true_shape=shape, true_R_nm=R,
                     curve=dict(pos=cv["pos"], A=cv["A"], C=cv["C"]))
            if a.images:
                bl = measure_image(twin, guard, lever, cv["A0_nm"])
                for r in bl:
                    r.update(tag=tag)
                    r["C_nN"] = float(harmonic_balance(r["A_nm"], r["phase_deg"] - cv["phase_offset"], cv["A0_nm"],
                                                       lever["k"], lever["Q"], lever["f0"], lever["fd"])[0])
                blocks.extend(bl)
                m["image"] = bl
            meas.append(m)
            print(f"  {tag}: measured ({time.time() - t_start:.0f} s)")
    except KeyboardInterrupt:
        print("interrupted: restoring settings")
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print("error: restoring settings")
    finally:
        try:
            guard.wait_idle("(restore)")
        except Exception:  # noqa: BLE001
            pass
        restore(twin, snap)
        print("settings restored")

    np.savez_compressed(os.path.join(a.out, "curves.npz"), **{k.replace("|", "__"): np.vstack([v["z"], v["A"], v["ph"], v["defl"]])
                                                              for k, v in curves.items()})
    # ---- fits ----
    rows = []
    for m in meas:
        for route in ("curve", "image"):
            if route == "curve":
                d = m["curve"]
                z, A, C = d["pos"], d["A"], d["C"]
            else:
                if "image" not in m or len(m["image"]) < 3:
                    continue
                z = np.array([b["height_nm"] for b in m["image"]])
                A = np.array([b["A_nm"] for b in m["image"]])
                C = np.array([b["C_nN"] for b in m["image"]])
            # image route: the sign of Height against lever position is tried both ways, the better fit kept
            signs = [1.0] if route == "curve" else [1.0, -1.0]
            best = None
            for s in signs:
                f2 = fit_law(s * z, A, C, n_fixed=2.0)
                f3 = fit_law(s * z, A, C, n_fixed=3.0)
                ff = fit_law(s * z, A, C)
                if f2 is None or f3 is None:
                    continue
                score = min(f2["rms"], f3["rms"])
                if best is None or score < best[0]:
                    best = (score, s, f2, f3, ff)
            if best is None:
                continue
            _, s, f2, f3, ff = best
            rows.append(dict(route=route, group=m["group"], probe=m["probe"], A0_nm=round(m["A0_nm"], 2),
                             roughness_nm=m["roughness_nm"], true_shape=m["true_shape"], true_R_nm=m["true_R_nm"],
                             npts=f2["npts"], n_free=ff["n"] if ff else float("nan"), rms_n2=f2["rms"], rms_n3=f3["rms"],
                             K_n2=f2["K"], K_n3=f3["K"], height_sign=s))
    # calibrate H once per route, on the calibration tip, then predict everything else blind
    out_rows = []
    for route in ("curve", "image"):
        rr = [r for r in rows if r["route"] == route]
        cal = [r for r in rr if (r["group"], r["true_shape"], r["true_R_nm"]) == CAL]
        if not cal:
            continue
        H = 6.0 * cal[0]["K_n2"] / CAL[2]          # nN nm (1 nN nm = 1e-18 J)
        for r in rr:
            est_shape = "sphere" if r["rms_n2"] <= r["rms_n3"] else "punch"
            K = r["K_n2"] if est_shape == "sphere" else r["K_n3"]
            R_est = radius_from(K, est_shape, H)
            r.update(H_J=H * 1e-18, est_shape=est_shape, est_R_nm=R_est,
                     err_pct=100.0 * (R_est / r["true_R_nm"] - 1.0),
                     used_for_calibration=(r["group"], r["true_shape"], r["true_R_nm"]) == CAL)
            out_rows.append(r)
    import csv
    if out_rows:
        with open(os.path.join(a.out, "fits.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
            w.writeheader()
            w.writerows(out_rows)
    if blocks:
        with open(os.path.join(a.out, "blocks.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(blocks[0].keys()))
            w.writeheader()
            w.writerows(blocks)

    # ---- short summary (the only thing worth pasting back) ----
    lines = ["route  group        true          est            err%   n_free  pts  note"]
    for r in out_rows:
        note = "CALIBRATION" if r["used_for_calibration"] else ""
        lines.append(f"{r['route']:<6} {r['group']:<12} {r['true_shape'][:5]:<5} {r['true_R_nm']:>4}  "
                     f"{r['est_shape'][:5]:<5} {r['est_R_nm']:>7.1f}  {r['err_pct']:>7.1f}  {r['n_free']:>5.2f}  {r['npts']:>4}  {note}")
    for route in ("curve", "image"):
        blind = [r for r in out_rows if r["route"] == route and not r["used_for_calibration"]]
        if blind:
            e = np.abs([r["err_pct"] for r in blind])
            shp = np.mean([r["est_shape"] == r["true_shape"] for r in blind])
            Hj = blind[0]["H_J"]
            lines.append(f"{route}: blind tips {len(blind)}, radius median |err| {np.median(e):.1f}%, worst {np.max(e):.1f}%, "
                         f"shape right {100 * shp:.0f}%, H = {Hj:.3g} J")
    for t in skipped:
        lines.append(f"no attractive branch (no fit): {t}")
    lines.append(f"total time {time.time() - t_start:.0f} s; files in {os.path.abspath(a.out)}")
    txt = "\n".join(lines)
    with open(os.path.join(a.out, "summary.txt"), "w") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
