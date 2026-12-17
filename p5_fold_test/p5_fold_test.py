#!/usr/bin/env python3
"""
p5_fold_test.py -- Problem 5 on the REAL twin (smartafm.com): tip radius, half-angle and shape from a
lamellar grating image, with sub-pixel sampling by folding every pixel onto one grating period.

Method ("fold and fit")
  1. Period and slant of the grating from the image itself (harmonic power per line, phase of the
     fundamental line by line).
  2. Every pixel is placed at its own position along the grating normal (period folding, as in the
     ISO 12233 slanted-edge method and astronomical period folding): coarse pixels from many periods
     and lines interleave into a much finer profile.
  3. The twin's own tip family (sphere- or punch-capped cone: R, half-angle, shape) and a trapezoid
     grating are fitted to ALL pixels at once with an exact, closed-form dilation model, after a
     global search over period and phase.
  What a lamellar grating can show: sphere radius (corner rounding), half-angle (only where the wall is
  steeper than the tip flank), shape. A punch's radius cannot be seen on lamellar (its flat end shifts
  every wall, exactly like a different duty cycle), so it is not scored here.

This script is a PRACTICE / VALIDATION run: it sets tips on purpose and reads Truth to score.
Three estimates per image, all scored against the tip that was set:
  baseline     average the lines, fit at the native pixels
  fold         the method above (blind: Height only)
  semi-oracle  grating geometry from Truth, only the tip fitted to Height (shows whether the twin
               images exactly like tip dilation, or adds an offset to correct)
Shared-account safe: waits while any run it did not start is active, restores every setting, deletes
its own runs. Run:  bash run.sh quick   (see README.md)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
import traceback

import numpy as np
from scipy.optimize import least_squares

URL = "https://smartafm.com"


# ====================================================================================================
# Model and estimators (exact dilation of a trapezoid grating by a sphere- or punch-capped cone)
# ====================================================================================================
def tip_T(u, R, th, shape):
    t = math.radians(th); au = np.abs(u)
    if shape == 0:
        rt, zt = R * math.cos(t), R * (1 - math.sin(t))
        return np.where(au <= rt, R - np.sqrt(np.maximum(R * R - au * au, 0.0)), zt + (au - rt) / math.tan(t))
    return np.where(au <= R, 0.0, (au - R) / math.tan(t))


def wall_contact(m, R, th, shape):
    cot = 1.0 / math.tan(math.radians(th))
    if not np.isfinite(m) or abs(m) > cot or m == 0:
        return None
    if shape == 0:
        us = R * m / math.sqrt(1 + m * m)
        return us, R - math.sqrt(max(R * R - us * us, 0.0))
    return R * math.copysign(1.0, m), 0.0


def lam_image(u, P, phi, duty, D, beta, h0, R, th, shape):
    u = np.asarray(u, float)
    s = math.tan(math.radians(min(beta, 89.999))); wd = D / s
    wtop = max(duty * P - wd, 0.2); top = h0 + D
    reach = R + D * math.tan(math.radians(th)) + wd + 5
    kmin = int(math.floor((u.min() - reach - phi) / P)) - 1
    kmax = int(math.ceil((u.max() + reach - phi) / P)) + 1
    I = np.full(u.shape, h0)
    cr = wall_contact(-s, R, th, shape); cl = wall_contact(+s, R, th, shape)
    for k in range(kmin, kmax + 1):
        xL = phi + k * P; xR = xL + wtop
        I = np.maximum(I, np.where((u >= xL) & (u <= xR), top, h0))
        I = np.maximum(I, top - tip_T(u - xL, R, th, shape))
        I = np.maximum(I, top - tip_T(u - xR, R, th, shape))
        if cr is not None:
            us, Tu = cr; p = u + us
            I = np.maximum(I, np.where((p >= xR) & (p <= xR + wd), top - s * (p - xR) - Tu, h0))
        if cl is not None:
            us, Tu = cl; p = u + us
            I = np.maximum(I, np.where((p >= xL - wd) & (p <= xL), h0 + s * (p - (xL - wd)) - Tu, h0))
    return I


def slant(x, yl, H, P):
    """grating slant from the phase of the fundamental on each line (unwrapped, linear in y)."""
    z = H - H.mean(axis=1, keepdims=True)
    c = np.exp(-2j * np.pi * x / P) @ z.T
    ph = np.unwrap(np.angle(c))
    slope = np.polyfit(yl, ph, 1)[0]           # rad per nm of y  = -2 pi sin(a)/P
    return math.degrees(math.asin(np.clip(slope * P / (2 * np.pi), -0.5, 0.5)))


def harm_period(x, prof, Pmin, Pmax):
    """period maximising the power of the first three harmonics of the line-averaged profile."""
    z = prof - prof.mean(); Ps = np.exp(np.linspace(math.log(Pmin), math.log(Pmax), 6000))
    pw = sum(np.abs(np.exp(-2j * np.pi * h * np.outer(1 / Ps, x)) @ z) ** 2 / h for h in (1, 2, 3))
    return float(Ps[np.argmax(pw)])


def geom_search(u, z, P0, nP=31, nphi=60):
    """global grid over period and phase with a small nominal tip; duty, depth, base from percentiles."""
    lo, hi = np.percentile(z, 3), np.percentile(z, 97)
    duty = float(np.clip(np.mean(z > 0.5 * (lo + hi)), 0.12, 0.88)); D = float(hi - lo)
    best = (np.inf, P0, 0.0)
    for P in P0 * np.linspace(0.985, 1.015, nP):
        for phi in np.linspace(0, P, nphi, endpoint=False):
            r = lam_image(u, P, phi, duty, D, 85.0, lo, 5.0, 20.0, 0) - z
            c = float(np.sum(np.minimum(r * r, 25.0)))
            if c < best[0]:
                best = (c, float(P), float(phi))
    return dict(P=best[1], phi=best[2], duty=duty, D=D, h0=float(lo))


def fit2(u, z, starts, g, alpha_xy=None, alpha0=None):
    """local fits from the global geometry; alpha_xy=(X,Y) also fits the slant."""
    fa = alpha_xy is not None
    out = []
    for shape in (0, 1):
        for (R0, th0) in starts:
            p0 = [math.log(R0), th0, g["P"], g["phi"], g["duty"], g["D"], 85.0, g["h0"]] + ([alpha0] if fa else [])
            lo = [math.log(1.5), 4.0, 0.995 * g["P"], g["phi"] - 0.1 * g["P"], 0.06, 0.7 * g["D"], 30.0, g["h0"] - 3] + ([alpha0 - 0.6] if fa else [])
            hi = [math.log(150), 46.0, 1.005 * g["P"], g["phi"] + 0.1 * g["P"], 0.94, 1.3 * g["D"] + 1, 89.9, g["h0"] + 3] + ([alpha0 + 0.6] if fa else [])
            p0 = np.clip(p0, np.array(lo) + 1e-6, np.array(hi) - 1e-6)
            def res(p):
                uu = u if not fa else alpha_xy[0] * math.cos(math.radians(p[8])) + alpha_xy[1] * math.sin(math.radians(p[8]))
                return lam_image(uu, p[2], p[3], p[4], p[5], p[6], p[7], math.exp(p[0]), p[1], shape) - z
            try:
                r = least_squares(res, p0, bounds=(lo, hi), loss="soft_l1", f_scale=0.5, max_nfev=300, x_scale="jac")
            except Exception:
                continue
            out.append((float(r.cost), shape, r.x))
    out.sort(key=lambda t: t[0])
    c, shape, x = out[0]
    return dict(R=math.exp(x[0]), th=float(x[1]), shape=shape, beta=float(x[6]), cost=c, P=float(x[2]))


# ====================================================================================================
# Real-twin experiment
# ====================================================================================================
STARTS = [(4, 15), (4, 35), (15, 15), (15, 35), (50, 15), (50, 35)]


def remove_plane(H):
    """Remove the scanner tilt: plane through the floor pixels (lowest 30 % after a first full-image plane)."""
    ny, nx = H.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    A = np.c_[np.ones(H.size), xx.ravel(), yy.ravel()]
    c, *_ = np.linalg.lstsq(A, H.ravel(), rcond=None)
    r = H.ravel() - A @ c
    sel = r < np.percentile(r, 30)
    c2, *_ = np.linalg.lstsq(A[sel], H.ravel()[sel], rcond=None)
    return (H.ravel() - A @ c2).reshape(H.shape)


def blind_estimates(x, yl, H, fx):
    """Baseline (average the lines, fit at native pixels) and fold (every pixel at its place along the grating)."""
    dx = x[1] - x[0]
    prof = H.mean(axis=0)
    P0 = harm_period(x, prof, max(40.0, 4 * dx), min(0.9 * fx, 2100.0))
    g = geom_search(x, prof, P0)
    f1 = fit2(x, prof, STARTS, g)
    al = slant(x, yl, H, f1["P"])
    X = np.repeat(x[None, :], len(yl), 0).ravel()
    Y = np.repeat(yl[:, None], len(x), 1).ravel()
    ca, sa = math.cos(math.radians(al)), math.sin(math.radians(al))
    g2 = geom_search(X * ca + Y * sa, H.ravel(), f1["P"], nP=11, nphi=60)
    st = [(f1["R"], f1["th"]), (4, 20), (15, 25), (50, 30)]
    f2 = fit2(None, H.ravel(), st, g2, alpha_xy=(X, Y), alpha0=al)
    f2["alpha"] = al
    return f1, f2


def semi_oracle(x, yl, H, T, P_hint, alpha_hint):
    """Grating geometry from the Truth channel (practice only), then only the tip fitted to Height.
    Separates 'does the twin image exactly like tip dilation?' from 'can the blind fit find the grating?'"""
    X = np.repeat(x[None, :], len(yl), 0).ravel()
    Y = np.repeat(yl[:, None], len(x), 1).ravel()
    t = T.ravel()
    ca, sa = math.cos(math.radians(alpha_hint)), math.sin(math.radians(alpha_hint))
    g = geom_search(X * ca + Y * sa, t, P_hint, nP=11, nphi=60)
    p0 = [g["P"], g["phi"], g["duty"], g["D"], 85.0, g["h0"], alpha_hint]
    lo = [0.99 * g["P"], g["phi"] - 0.1 * g["P"], 0.05, 0.7 * g["D"], 30.0, g["h0"] - 3, alpha_hint - 0.6]
    hi = [1.01 * g["P"], g["phi"] + 0.1 * g["P"], 0.95, 1.3 * g["D"] + 1, 89.9, g["h0"] + 3, alpha_hint + 0.6]
    p0 = np.clip(p0, np.array(lo) + 1e-6, np.array(hi) - 1e-6)

    def rs(p):
        uu = X * math.cos(math.radians(p[6])) + Y * math.sin(math.radians(p[6]))
        return lam_image(uu, p[0], p[1], p[2], p[3], p[4], p[5], 0.3, 0.6, 0) - t
    r = least_squares(rs, p0, bounds=(lo, hi), loss="soft_l1", f_scale=0.5, max_nfev=300, x_scale="jac")
    Pg, phig, dutyg, Dg, betag, h0g, alg = r.x
    uu = X * math.cos(math.radians(alg)) + Y * math.sin(math.radians(alg))
    z = H.ravel()
    best = []
    for shape in (0, 1):
        for R0 in (3, 10, 30, 80):
            for th0 in (15, 35):
                q0 = [math.log(R0), th0, float(np.median(z) - np.median(t)), 0.0]
                qlo = [math.log(1.5), 4.0, q0[2] - 20, -0.05 * Pg]
                qhi = [math.log(150), 46.0, q0[2] + 20, 0.05 * Pg]
                q0 = np.clip(q0, np.array(qlo) + 1e-6, np.array(qhi) - 1e-6)

                def rq(q):
                    return lam_image(uu, Pg, phig + q[3], dutyg, Dg, betag, h0g + q[2], math.exp(q[0]), q[1], shape) - z
                try:
                    rr = least_squares(rq, q0, bounds=(qlo, qhi), loss="soft_l1", f_scale=0.5, max_nfev=200, x_scale="jac")
                except Exception:  # noqa: BLE001
                    continue
                best.append((float(rr.cost), shape, rr.x))
    best.sort(key=lambda b: b[0])
    c, shape, q = best[0]
    return dict(R=math.exp(q[0]), th=float(q[1]), shape=shape, truth_beta=float(betag), truth_P=float(Pg))


class Guard:
    def __init__(self, twin, max_wait_min):
        self.twin, self.ours, self.max_wait = twin, set(), max_wait_min * 60.0

    def wait_idle(self, what=""):
        t0, warned = time.time(), False
        while True:
            try:
                act = [r for r in self.twin.runs() if r.get("status") in ("queued", "running") and r.get("id") not in self.ours]
            except Exception:  # noqa: BLE001
                act = []
            if not act:
                return
            if not warned:
                print(f"  waiting: another run is active on this account; not touching settings {what}")
                warned = True
            if time.time() - t0 > self.max_wait:
                raise RuntimeError("another run stayed active too long; stopping")
            time.sleep(15)


def restore(twin, snap):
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
            for kk, vv in vals.items():
                try:
                    twin.set(**{grp: {kk: vv}})
                except Exception:  # noqa: BLE001
                    pass


def draw_cases(n, seed):
    rng = np.random.default_rng(seed)
    sizes = [500.0, 1000.0, 2000.0]
    cases = []
    for i in range(n):
        size = sizes[i % 3]
        Pmax = min(800.0, size / 2.5)
        Pmin = max(100.0, size / 20.0)
        shape = "punch" if i % 3 == 2 else "sphere"           # punch radius is not observable on lamellar; kept to test shape
        cases.append(dict(
            case=i, scan_size_nm=size, pitch_nm=float(np.exp(rng.uniform(math.log(Pmin), math.log(Pmax)))),
            depth_nm=float(rng.uniform(15, 80)), duty=float(rng.uniform(0.35, 0.65)), sidewall=float(rng.uniform(70, 90)),
            orientation=0.0 if i % 2 == 0 else float(rng.choice([-1, 1]) * rng.uniform(1, 6)),
            R_nm=float(np.exp(rng.uniform(math.log(3), math.log(80)))), half_angle=float(rng.uniform(8, 40)), shape=shape))
    return cases


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--client-dir", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--key-file", default="")
    ap.add_argument("--out", default="p5_fold_results")
    ap.add_argument("--n", type=int, default=12, help="number of test images (each about 1-2 minutes)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-wait-min", type=float, default=30.0)
    a = ap.parse_args(argv)
    key = os.environ.get("AFM_TWIN_KEY", "")
    if a.key_file:
        with open(os.path.expanduser(a.key_file)) as f:
            key = f.read().strip()
    if not key:
        sys.exit("No API key: export AFM_TWIN_KEY=afm_...  or pass --key-file FILE (never printed or saved).")
    sys.path.insert(0, os.path.abspath(a.client_dir))
    from afm_client import Twin  # noqa: E402

    os.makedirs(a.out, exist_ok=True)
    twin = Twin(URL, key=key)
    guard = Guard(twin, a.max_wait_min)
    guard.wait_idle("(start)")
    snap = json.loads(json.dumps(twin.settings()))
    with open(os.path.join(a.out, "settings_before.json"), "w") as f:
        json.dump(snap, f, indent=1)

    cases = draw_cases(a.n, a.seed)
    rows = []
    t0 = time.time()
    POINTS, LINES, ASPECT = 256, 32, "4:1"
    try:
        guard.wait_idle("(tune)")
        twin.set(params={"probe": "AC240"})
        twin.set(params={"profile": "lamellar", "roughness_rms": 3e-10}, tune={"t_target": 0.275})
        twin.tune(auto=True)
        for c in cases:
            tag = f"case {c['case']}"
            try:
                guard.wait_idle(f"({tag})")
                twin.set(params={"profile": "lamellar", "pitch": c["pitch_nm"] * 1e-9, "depth": c["depth_nm"] * 1e-9,
                                 "duty": c["duty"], "sidewall": c["sidewall"], "orientation": c["orientation"],
                                 "tip_shape": c["shape"], "tip_radius": float(f"{c['R_nm']:.4f}e-9"),
                                 "half_angle": c["half_angle"]})
                run = twin.image(mode="AC Mode", points=POINTS, lines=LINES, aspect=ASPECT,
                                 scan_size=c["scan_size_nm"] * 1e-9, scan_rate=1.0, setpoint_ac=0.8 * 0.275,
                                 gain=10.0, scan_angle=0.0, phase_offset=0.0)
                guard.ours.add(run.id)
                run.wait()
                Htr = run.image("Height", "Trace") * 1e9
                Hrt = run.image("Height", "Retrace") * 1e9
                Tt = run.image("Truth", "Trace") * 1e9            # scoring and semi-oracle only
                try:
                    run.delete()
                except Exception:  # noqa: BLE001
                    pass
                # retrace stored in the same x order as trace? keep the orientation that agrees better
                if np.corrcoef(Htr.ravel(), Hrt[:, ::-1].ravel())[0, 1] > np.corrcoef(Htr.ravel(), Hrt.ravel())[0, 1]:
                    Hrt = Hrt[:, ::-1]
                ok = np.isfinite(Htr).all(axis=1) & np.isfinite(Hrt).all(axis=1) & np.isfinite(Tt).all(axis=1)
                Htr, Hrt, Tt = Htr[ok], Hrt[ok], Tt[ok]
                H = remove_plane(np.minimum(Htr, Hrt))
                T = Tt - np.median(Tt)
                fx = c["scan_size_nm"]; fy = fx / 4.0
                x = (np.arange(POINTS) + 0.5) * fx / POINTS
                yl = ((np.arange(LINES) + 0.5) * fy / LINES)[ok]
                np.savez_compressed(os.path.join(a.out, f"case{c['case']:02d}.npz"), Htr=Htr, Hrt=Hrt, Truth=Tt, x=x, y=yl)
                f1, f2 = blind_estimates(x, yl, H, fx)
                so = semi_oracle(x, yl, H, T, f2.get("P", f1["P"]), f2["alpha"])
                sh = {0: "sphere", 1: "punch"}
                row = dict(c, pixel_nm=fx / POINTS,
                           theta_observable=bool(c["sidewall"] > 90 - c["half_angle"] + 2),
                           R_observable=(c["shape"] == "sphere"),
                           base_shape=sh[f1["shape"]], base_R=f1["R"], base_th=f1["th"],
                           fold_shape=sh[f2["shape"]], fold_R=f2["R"], fold_th=f2["th"], fold_alpha=f2["alpha"],
                           oracle_shape=sh[so["shape"]], oracle_R=so["R"], oracle_th=so["th"], truth_sidewall_fit=so["truth_beta"])
                rows.append(row)
                print(f"  {tag}: {c['shape']} R={c['R_nm']:.1f} th={c['half_angle']:.0f} | fold {row['fold_shape']} "
                      f"R={f2['R']:.1f} th={f2['th']:.0f} | oracle {row['oracle_shape']} R={so['R']:.1f} ({time.time() - t0:.0f} s)")
            except RuntimeError:
                raise
            except Exception as e:  # noqa: BLE001
                print(f"  {tag}: failed ({type(e).__name__}: {e}); next case")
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

    if not rows:
        print("no results")
        return
    with open(os.path.join(a.out, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def rerr(est, tru):
        return 100.0 * (est / tru - 1.0)
    L = ["case size px   slant  true          | baseline        | fold            | semi-oracle"]
    for r in rows:
        L.append(f"{r['case']:>4} {r['scan_size_nm']:>4.0f} {r['pixel_nm']:>4.1f} {r['orientation']:>5.1f}  "
                 f"{r['shape'][:3]} {r['R_nm']:5.1f} {r['half_angle']:4.0f} | {r['base_shape'][:3]} {r['base_R']:5.1f} {r['base_th']:4.0f} | "
                 f"{r['fold_shape'][:3]} {r['fold_R']:5.1f} {r['fold_th']:4.0f} | {r['oracle_shape'][:3]} {r['oracle_R']:5.1f} {r['oracle_th']:4.0f}")
    sph = [r for r in rows if r["R_observable"]]
    obs = [r for r in rows if r["theta_observable"]]
    for m in ("base", "fold", "oracle"):
        line = f"{m:>7}: "
        if sph:
            e = np.array([rerr(r[f"{m}_R"], r["R_nm"]) for r in sph])
            line += f"sphere R median |err| {np.median(np.abs(e)):.1f}% (bias {np.median(e):+.1f}%, worst {np.max(np.abs(e)):.0f}%), "
        line += f"shape right {100 * np.mean([r[f'{m}_shape'] == r['shape'] for r in rows]):.0f}%"
        if obs:
            line += f", half-angle median |err| {np.median([abs(r[f'{m}_th'] - r['half_angle']) for r in obs]):.1f} deg (n={len(obs)})"
        L.append(line)
    L.append(f"cases {len(rows)} (sphere {len(sph)}); punch radius on lamellar is not observable and is not scored; "
             f"time {time.time() - t0:.0f} s; files in {os.path.abspath(a.out)}")
    txt = "\n".join(L)
    with open(os.path.join(a.out, "summary.txt"), "w") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
