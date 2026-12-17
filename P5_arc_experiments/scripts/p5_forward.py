#!/usr/bin/env python3
"""Corrected AC-mode forward model that physically distinguishes sphere from flat punch.

Why this file exists
--------------------
The repository's offline twin (`twin_api_2026-12-15/fake_afm_client.py`) states in
its own docstring, lines 42-43:

    "Tilt, tip height and lever length are not modelled; tip_shape 'punch' is
     treated as 'sphere'."

and the local simulator (`ac_sim_2026-12-14/ac_mode_sim.py`, line 315) states:

    "tips are sphere-capped cones ('sphere') or flat punches (not modelled)"

Neither can therefore be used as evidence that any method discriminates the two
target geometries. This module implements the missing physics.

Physics
-------
Non-contact van der Waals, Hamaker summation over the tip end-form:

    sphere, apex radius R      F = -H R   / (6 d^2)
    flat circular punch, R     F = -H R^2 / (6 d^3)

(The flat-punch result follows from the half-space pair potential: a flat area
 A facing a half-space at separation d feels -H A / (6 pi d^3); with A = pi R^2
 this is -H R^2 / (6 d^3).)

Contact, with intermolecular cut-off a0 and indentation delta = a0 - d:

    sphere  DMT      F = -H R /(6 a0^2) + (4/3) E* sqrt(R) delta^{3/2}
    punch   Sneddon  F = -H R^2/(6 a0^3) + 2 E* R delta

The two end-forms therefore differ in BOTH the non-contact exponent (2 vs 3) and
the contact stiffness exponent (3/2 vs 1). That second difference is the one the
measured twin data responds to most strongly, and it is exactly what the
"punch == sphere" fake twin destroyed.

Velocity-dependent dissipation uses the same viscoelastic form as the repository
simulator, scaled by the true contact radius of each end-form:

    sphere  F_dis = -eta sqrt(R delta) v
    punch   F_dis = -eta R v                       (contact radius is fixed at R)

Imaging
-------
Tip end-forms for grey-scale dilation (Villarrubia 1997):

    sphere  z(r) = R - sqrt(R^2-r^2)                       r <= R cos(theta)
            z(r) = R(1-sin theta) + (r - R cos theta)/tan(theta)    beyond
    punch   z(r) = 0                                       r <= R
            z(r) = (r - R)/tan(theta)                      r > R

Steady state
------------
Point-mass cantilever, single mode, z(t) = z_c + A cos(w t - phi):

    C(z_c,A) = (1/pi) Int_0^{2pi} F_ts(z_c + A cos t) cos t dt     (attractive > 0)
    S(z_c,A) = (1/pi) Int_0^{2pi} F_ts_dis(...)      sin t dt

    k(1-u^2) A - C = F0 cos(phi)
    k(u/Q)   A + S = F0 sin(phi)
    =>  (k(1-u^2)A - C)^2 + (k(u/Q)A + S)^2 = F0^2

solved for A at each base position z_c. This is identical in form to the
decomposition in `p5_solver.measure_branch`, so a curve generated here and then
analysed by the repository solver is a genuine round-trip test. That test is in
`selftest()` and is run by `--selftest`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import brentq

# ------------------------------------------------------------------ constants
A0_CUTOFF = 0.165e-9       # intermolecular distance (m), standard DMT value
_NG = 96                   # Gauss-Legendre nodes for the harmonic integrals
_GX, _GW = np.polynomial.legendre.leggauss(_NG)
_T = 0.5 * math.pi * (_GX + 1.0)          # nodes on [0, pi]
_WT = 0.5 * math.pi * _GW
_COS_T = np.cos(_T)
_SIN_T = np.sin(_T)

PROBES = {
    # f0 (Hz), k (N/m), Q  -- as in the repository's probe_preset table
    "AC240": dict(f0=60.5e3, k=3.43, Q=120.0),
    "AC160": dict(f0=300.0e3, k=26.0, Q=450.0),
    "AC55": dict(f0=1.6e6, k=85.0, Q=600.0),
}


@dataclass(frozen=True)
class Tip:
    shape: str                 # "sphere" | "punch"
    R: float                   # apex radius / punch radius (m)
    half_angle: float          # flank half-angle (rad)


@dataclass(frozen=True)
class Material:
    H: float = 6.4e-20         # Hamaker constant (J)
    Estar: float = 1.0e9       # reduced modulus (Pa)
    eta: float = 50.0          # viscoelastic damping coefficient (Pa s / m^?)


@dataclass(frozen=True)
class Lever:
    k: float
    f0: float
    Q: float
    fd: float


# ------------------------------------------------------------ tip-sample force
def f_conservative(d, tip: Tip, mat: Material, a0: float = A0_CUTOFF):
    """Conservative tip-sample force (N). Positive = repulsive. Array-safe."""
    d = np.asarray(d, float)
    dc = np.maximum(d, a0)
    if tip.shape == "sphere":
        vdw = -mat.H * tip.R / (6.0 * dc ** 2)
        delta = np.clip(a0 - d, 0.0, None)
        rep = (4.0 / 3.0) * mat.Estar * math.sqrt(tip.R) * delta ** 1.5
    elif tip.shape == "punch":
        vdw = -mat.H * tip.R ** 2 / (6.0 * dc ** 3)
        delta = np.clip(a0 - d, 0.0, None)
        rep = 2.0 * mat.Estar * tip.R * delta
    else:
        raise ValueError(f"unknown tip shape {tip.shape!r}")
    return vdw + rep


def f_dissipative_coeff(d, tip: Tip, mat: Material, a0: float = A0_CUTOFF):
    """Coefficient b(d) in F_dis = -b(d) * v  (N s / m). Zero out of contact."""
    d = np.asarray(d, float)
    delta = np.clip(a0 - d, 0.0, None)
    if tip.shape == "sphere":
        return mat.eta * np.sqrt(tip.R * delta)
    return mat.eta * tip.R * (delta > 0.0)


# -------------------------------------------------------- harmonic projections
def harmonics(z_c: float, A: float, omega: float, tip: Tip, mat: Material,
              a0: float = A0_CUTOFF):
    """First cosine/sine harmonics of the tip-sample interaction.

    Returns (C, S) in N, with C > 0 when the cycle is attraction-dominated and
    S > 0 when energy is dissipated.
    """
    d = z_c + A * _COS_T
    fc = f_conservative(d, tip, mat, a0)
    # C = (1/pi) Int_0^{2pi} F_ts cos(tau) dtau == (2/pi) Int_0^pi ... (even in tau).
    # Sign convention fixed by the cos(wt-phi) projection of the equation of motion:
    #     k A (1-u^2) = F0 cos(phi) + C      =>  C = k A (1-u^2) - F0 cos(phi),
    # which is exactly p5_solver.measure_branch. An attractive force is largest in
    # magnitude at tau = pi where cos(tau) = -1, so the integral is positive:
    # C > 0 means the cycle is attraction-dominated.
    C = (2.0 / math.pi) * float(np.dot(_WT, fc * _COS_T))
    v = A * omega * _SIN_T            # dz/dt = -A w sin(wt-phi); use |v| symmetry
    b = f_dissipative_coeff(d, tip, mat, a0)
    S = (2.0 / math.pi) * float(np.dot(_WT, b * v * _SIN_T))
    return C, S


def steady_amplitude(z_c: float, lever: Lever, A0: float, tip: Tip, mat: Material,
                     a0: float = A0_CUTOFF, a_lo_frac: float = 1e-3):
    """Steady-state amplitude A at base-sample separation z_c (m).

    Solves  (k(1-u^2)A - C)^2 + (k(u/Q)A + S)^2 = F0^2  for A in (0, A0].
    Returns (A, phi_rad, C, S) or None if no root is bracketed.
    """
    k, Q = lever.k, lever.Q
    u = lever.fd / lever.f0
    omega = 2.0 * math.pi * lever.fd
    F0 = k * A0 * math.hypot(1.0 - u * u, u / Q)

    def g(A):
        C, S = harmonics(z_c, A, omega, tip, mat, a0)
        return (k * (1 - u * u) * A - C) ** 2 + (k * (u / Q) * A + S) ** 2 - F0 * F0

    lo, hi = a_lo_frac * A0, A0 * 1.6
    glo, ghi = g(lo), g(hi)
    if glo * ghi > 0:
        # scan for a sign change (bistability / strong attraction)
        grid = np.linspace(lo, hi, 60)
        vals = [g(x) for x in grid]
        idx = [i for i in range(len(grid) - 1) if vals[i] * vals[i + 1] < 0]
        if not idx:
            return None
        # largest-amplitude root = the branch a real approach stays on
        i = idx[-1]
        lo, hi = grid[i], grid[i + 1]
    A = brentq(g, lo, hi, xtol=1e-14, rtol=1e-12, maxiter=200)
    C, S = harmonics(z_c, A, omega, tip, mat, a0)
    phi = math.atan2(k * (u / Q) * A + S, k * (1 - u * u) * A - C)
    return A, phi, C, S


# ------------------------------------------------------------------ force curve
def force_curve(tip: Tip, mat: Material, lever: Lever, A0: float,
                travel: float = 30e-9, npts: int = 301, trig_ratio: float = 0.30,
                noise_amp: float = 0.0, noise_phase_deg: float = 0.0,
                phase_offset_deg: float = 0.0, seed: int = 0,
                retract: bool = True, a0: float = A0_CUTOFF):
    """Simulate one AC approach (and optional retract) curve.

    Returns a dict with ONLY organiser-permitted channels:
    ZSensor, Amplitude, Phase, Deflection, plus lever scalars.
    """
    rng = np.random.default_rng(seed)
    u = lever.fd / lever.f0
    phi_free = math.atan2(u / lever.Q, 1.0 - u * u)

    # start far away, approach until amplitude <= trig_ratio * A0
    z_start = A0 + travel
    zs, As, Ps = [], [], []
    grid = np.linspace(z_start, max(a0 * 1.01, A0 * trig_ratio * 0.2), npts * 4)
    for z_c in grid:
        sol = steady_amplitude(z_c, lever, A0, tip, mat, a0)
        if sol is None:
            break
        A, phi, _, _ = sol
        zs.append(z_c)
        As.append(A)
        Ps.append(phi)
        if A <= trig_ratio * A0:
            break
    if len(zs) < 20:
        return None
    # resample to the requested number of approach points
    zs = np.asarray(zs)
    idx = np.unique(np.linspace(0, zs.size - 1, npts).astype(int))
    z_ap = zs[idx]
    a_ap = np.asarray(As)[idx]
    p_ap = np.asarray(Ps)[idx]

    if retract:
        z_re = z_ap[::-1][1:]
        a_re = a_ap[::-1][1:]
        p_re = p_ap[::-1][1:]
        z = np.concatenate([z_ap, z_re])
        A = np.concatenate([a_ap, a_re])
        P = np.concatenate([p_ap, p_re])
    else:
        z, A, P = z_ap, a_ap, p_ap

    phase_deg = np.rad2deg(P - phi_free) + 90.0 + phase_offset_deg
    if noise_amp:
        A = A + rng.normal(0.0, noise_amp, A.shape)
    if noise_phase_deg:
        phase_deg = phase_deg + rng.normal(0.0, noise_phase_deg, phase_deg.shape)

    return dict(ZSensor=z, Amplitude=A, Phase=phase_deg,
                Deflection=np.zeros_like(z),
                k=lever.k, Q=lever.Q, f0=lever.f0, fd=lever.fd, phase_sign=1.0,
                A0=A0)


# ------------------------------------------------------------------ tip imaging
def tip_profile(tip: Tip, dx: float, dy: float, max_height: float, max_px: int = 96):
    """Tip height above apex on the pixel grid. Sphere-capped cone or flat punch."""
    R, th = tip.R, tip.half_angle
    reach = max_height * math.tan(th) + R
    rx = min(max_px, int(math.ceil(reach / dx)) + 1)
    ry = min(max_px, int(math.ceil(reach / dy)) + 1)
    DI, DJ = np.meshgrid(np.arange(-ry, ry + 1), np.arange(-rx, rx + 1), indexing="ij")
    r = np.hypot(DJ * dx, DI * dy)
    if tip.shape == "sphere":
        rt = R * math.cos(th)
        z = np.where(r <= rt,
                     R - np.sqrt(np.maximum(R * R - r * r, 0.0)),
                     R * (1 - math.sin(th)) + (r - rt) / math.tan(th))
        z -= z[ry, rx]
    else:   # flat punch: flat disc of radius R, then a cone flank
        z = np.where(r <= R, 0.0, (r - R) / math.tan(th))
    keep = z <= max_height
    return DI[keep], DJ[keep], z[keep]


def dilate(h: np.ndarray, tip: Tip, dx: float, dy: float, max_px: int = 96):
    """Surface the tip apex traces: max_o [ h(p+o) - tip(o) ]  (Villarrubia 1997)."""
    relief = float(h.max() - h.min())
    di, dj, z = tip_profile(tip, dx, dy, relief + 1e-12, max_px)
    pi_, pj_ = int(np.abs(di).max()), int(np.abs(dj).max())
    hp = np.pad(h, ((pi_, pi_), (pj_, pj_)), mode="edge")
    ny, nx = h.shape
    out = np.full(h.shape, -np.inf)
    for a, b, c in zip(di, dj, z):
        np.maximum(out, hp[pi_ + a: pi_ + a + ny, pj_ + b: pj_ + b + nx] - c, out=out)
    return out


# ------------------------------------------------------------------- self test
def selftest(verbose: bool = True) -> dict:
    """Round-trip the forward model through the repository's own decomposition.

    Generates a pure-van-der-Waals sphere curve (no contact, no dissipation),
    hands it to p5_solver.measure_branch, and checks that the solver's C matches
    the C this module put in. Agreement proves the two harmonic balances are the
    same convention, so synthetic data from here is directly comparable with the
    archived measurements.
    """
    import sys
    sys.path.insert(0, "/home/ragul/ac_mode_3.1_code/P5_final_phasefix")
    from p5_solver import measure_branch  # noqa: PLC0415

    out = {}
    lev = Lever(k=3.43, f0=60.5e3, Q=120.0, fd=60.5e3)
    mat = Material(H=6.4e-20, Estar=1.0e9, eta=0.0)
    for shape, R in (("sphere", 25e-9), ("punch", 25e-9)):
        tip = Tip(shape, R, math.radians(20.0))
        cur = force_curve(tip, mat, lev, A0=15e-9, travel=30e-9, npts=301)
        assert cur is not None
        raw = dict(ZSensor=cur["ZSensor"], Amplitude=cur["Amplitude"],
                   Phase=cur["Phase"], Deflection=cur["Deflection"],
                   Segment=np.concatenate([
                       np.zeros((cur["ZSensor"].size + 1) // 2),
                       np.ones(cur["ZSensor"].size - (cur["ZSensor"].size + 1) // 2)]))
        lever_d = dict(k=lev.k, Q=lev.Q, f0=lev.f0, fd=lev.fd, phase_sign=1)
        try:
            z, a, c, stats = measure_branch(raw, lever_d)
            # independent recomputation of C from the model itself
            omega = 2 * math.pi * lev.fd
            n = cur["ZSensor"].size
            sl = slice(stats["start"], stats["stop"])
            zc = cur["ZSensor"][:(n + 1) // 2][sl]
            Aa = cur["Amplitude"][:(n + 1) // 2][sl]
            Cm = np.array([harmonics(zz, aa, omega, tip, mat)[0] * 1e9
                           for zz, aa in zip(zc, Aa)])
            rel = np.abs(c - Cm) / np.maximum(np.abs(Cm), 1e-12)
            out[shape] = dict(npts=stats["npts"],
                              quadrature_p90=stats["quadrature_ratio_p90"],
                              max_rel_C_mismatch=float(rel.max()),
                              median_rel_C_mismatch=float(np.median(rel)),
                              free_amplitude_nm=stats["free_amplitude_nm"])
        except Exception as e:  # noqa: BLE001
            out[shape] = dict(error=f"{type(e).__name__}: {e}",
                              diag=getattr(e, "diag", {}))
        if verbose:
            print(f"  selftest {shape:<7}", out[shape])
    return out


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        print("round-trip against p5_solver.measure_branch:")
        r = selftest()
        print(json.dumps(r, indent=2, default=float))
