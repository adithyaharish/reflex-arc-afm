#!/usr/bin/env python3
"""
ac_mode_sim.py -- a quick AC-mode (tapping-mode) AFM simulator, in air.

WHAT IT IS FOR
    A practice ground for the Challenge 3.1 controller (reflexes + RL), and a
    stand-in if the organisers' digital twin is not available. It is NOT a
    replacement for the twin: every score in the entry must come from the twin.
    When we get twin access, set Probe/Material values from the twin's tune and
    force curves (see "MATCH TO THE TWIN" below).

HOW IT WORKS (three layers)
    1. One tap. The cantilever's first mode is a driven, damped point mass:
           m z'' + (m w0/Q) z' + k z = F0 cos(w t) + F_ts(z_c + z, z')
       (Garcia & San Paulo 1999, Phys. Rev. B 60:4961). The tip-sample force
       F_ts is DMT: van der Waals -H R / (6 d^2) outside contact; adhesion
       -H R / (6 a0^2) plus Hertz (4/3) E* sqrt(R) delta^1.5 in contact
       (same paper). An optional viscous term -eta sqrt(R delta) z' adds energy
       loss so that phase shows material contrast. That Kelvin-Voigt-type form
       follows the description in dForce (Guzman et al. 2015, Beilstein J.
       Nanotechnol., doi 10.3762/bjnano.6.36); we did not read its formula
       directly, so treat the exact form as ASSUMED.
    2. Steady states, precomputed once per probe/material/free amplitude.
       Writing z = A cos(w t - phi), a steady oscillation must satisfy the
       first-harmonic balance
           F0 cos(phi) = (k - m w^2) A - I_c(A, z_c)
           F0 sin(phi) = (m w0 w / Q) A + I_s(A, z_c)
       where I_c, I_s are the cos/sin Fourier projections of F_ts over one
       cycle. Amplitudes that make (..)^2 + (..)^2 = F0^2 are the possible
       steady states. Where there are two stable ones, the tip is bistable and
       can jump between the attractive and repulsive regimes.
    3. Fast scan. Each control step, the amplitude relaxes toward the stable
       steady state nearest to its current value, with time constant
       tau = 2Q/w0 (Albrecht et al. 1991, J. Appl. Phys. 69:668). A PI loop
       moves z to hold the amplitude at the setpoint. Peak force is computed
       from the CURRENT gap and amplitude, so force spikes at step edges are
       kept. The phase uses the harmonic-balance relation at the current state.
    4. Loop delays (class Loop, on by default). The amplitude reading passes a
       low-pass detector, and the Z actuator is a damped resonance, so the PI
       loop can ring and go unstable at high gain, as a real AFM does. Without
       them more gain always looked better (found 2026-12-14). Loop(enabled=
       False) gives the earlier delay-free model exactly.
    6. v4 (2026-12-15, after the organisers' problem statement): presets for the
       twin's three probes (PROBE_PRESETS), the twin's sample types (SimConfig.
       sample: flat, sinusoidal and blazed gratings, lamellar, stiff/soft,
       TipCheck spikes, terraces), any scan size and point count with
       rectangular frames (SimConfig.size_slow), and the tip's shape
       (SimConfig.tip_dilation: the tip follows the sample dilated by a
       sphere-capped cone or n-sided pyramid; Truth stays the undilated sample).
       random_config_v4() draws all of these. Defaults (terraces, square frame,
       no dilation) give v3.1 exactly (old/ac_mode_sim_v3.1_2026-12-15.py).
    5. Detachment reflex (Settings.boost, off by default). When the measured
       amplitude rises above A_up between the setpoint and the free amplitude,
       the excess is amplified and added to the error (dynamic PID of Kodera,
       Sakashita & Ando 2006, RSI 77:083704), which shortens "parachuting" after
       down-steps. The recorded amplitude error stays the raw one. boost = 0
       gives v2 exactly (checked 2026-12-15, old/ac_mode_sim_v2_2026-12-14.py).

    `python ac_mode_sim.py --selftest` checks layer 2 against a direct
    Runge-Kutta integration of layer 1 (the method Garcia & San Paulo used),
    checks the tune, and checks the phase-dissipation relation
    sin(phi) = A/A0 + Q E_dis / (pi k A A0) (Cleveland et al. 1998; Tamayo &
    Garcia 1998) at drive = resonance.

KNOWN SIMPLIFICATIONS (say so if you use the results)
    - One cantilever mode, no drift. Tip shape enters only as geometry (dilation,
      v4, optional); the force law uses the apex sphere R everywhere.
    - Amplitude transients: slow recovery with tau when the gap grows
      ("parachuting"), fast drop (tau * TAU_DOWN) when the tip hits the sample.
      The peak force of a hit is energy-limited and matches Runge-Kutta within
      a few % for sudden 1-4 nm steps; undershoot after a hit is not modelled.
    - Phase during transients is quasi-static (exact only at steady state).
    - Detector noise is white noise on the amplitude reading (ASSUMED level).
    - Loop delays: first-order amplitude detector, one Z resonance, a fixed
      controller period. Values are ASSUMED or taken from other instruments
      (see Loop); size them on the twin (see MATCH TO THE TWIN).
    - Gains are in OUR units: Ki in 1/s, Kp dimensionless, acting on the
      amplitude error in metres. Vendor "I gain %" and "P gain %" differ.

MATCH TO THE TWIN (day 1)
    Probe.f0, Probe.Q        <- from the twin's tune (sweep + fit)
    Probe.k                  <- from thermal tune or the twin's stated value
    Settings.A0              <- the twin's free amplitude in nm
    Material.E, Material.H   <- fit amplitude-distance / force curves if exposed
    SimConfig.amp_noise      <- std of the free amplitude over ~1 s
    SimConfig.loop (delays)  <- day-1 gain test, see calibrate_loop_delay():
        a) low I gain, scan over a step: fit_relaxation_rate() on the height
           gives the loop rate per vendor gain unit -> our Ki per vendor unit;
        b) raise I gain x1.25 per line until ringing_metric() jumps -> the
           twin's critical gain, in our units via a);
        c) calibrate_loop_delay(Ki_crit) scales the Z resonance until the
           simulator goes unstable at the same gain.

USAGE
    python ac_mode_sim.py --selftest            # physics checks, prints a table
    python ac_mode_sim.py --demo demo.png       # scan an image, save a figure
    python ac_mode_sim.py --bench               # lines per second
    python ac_mode_sim.py --gain-limit          # critical I gain, delays on vs off
    In code:
        sim = ACModeSim(SimConfig(), seed=0)
        s = Settings(A0=20e-9, setpoint=0.8, Ki=300, Kp=0.2, line_rate=1.0)
        sim.engage(s)
        out = sim.scan_line(s)       # one line, trace + retrace; dict of arrays + metrics
        img = sim.scan_image(s)      # whole image

Needs numpy. numba is optional (about 50-100x faster scanning); matplotlib only
for --demo.
"""
from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass, field, replace

import numpy as np

try:
    from numba import njit
    HAVE_NUMBA = True
except ImportError:  # pure-Python fallback: same results, much slower
    HAVE_NUMBA = False

    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda f: f


# Amplitude drop time when the tip hits the sample (gap suddenly smaller), as a
# fraction of tau = 2Q/w0. Lifting off recovers with tau itself ("parachuting").
# Rough fit to Runge-Kutta step tests: after a 1-4 nm step the drop is mostly
# done within ~50 cycles (tau is Q/pi ~ 160 cycles). RK also shows undershoot and
# sometimes a jump to the low-amplitude state; this model does not capture those.
TAU_DOWN = 0.125

# ----------------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------------
@dataclass
class Probe:
    """Cantilever and tip. Defaults: a typical stiff air cantilever (AC160-class:
    Yates, Labuda & Lysy 2017 measured f0 = 312.7 kHz, Q = 595 on one; nominal
    k is about 26 N/m). Replace with the twin's values once known."""
    f0: float = 300e3        # resonance (Hz)
    Q: float = 500.0         # quality factor in air
    k: float = 26.0          # spring constant (N/m)
    R: float = 10e-9         # tip radius (m), ASSUMED
    E_tip: float = 130e9     # silicon tip (Pa), ASSUMED
    nu_tip: float = 0.3
    a0: float = 0.165e-9     # intermolecular distance (m), as in dForce
    # v4 tip geometry, used only when SimConfig.tip_dilation is on (ASSUMED values)
    half_angle: float = math.radians(20.0)   # cone / face half-angle (rad)
    tip_sides: int = 0       # 0 = cone; 3 or 4 = pyramid (Olympus TS tips are 3-sided)

    @property
    def w0(self):
        return 2 * math.pi * self.f0

    @property
    def m(self):
        return self.k / self.w0 ** 2

    @property
    def tau(self):
        """Amplitude time constant 2Q/w0 (s)."""
        return 2 * self.Q / self.w0


@dataclass
class Material:
    """Sample material. Defaults from Garcia & San Paulo 1999 (SiO2: E = 70 GPa,
    H = 6.4e-20 J; polystyrene: E = 1.2 GPa, H = 7.1e-20 J; Poisson 0.3).
    eta (viscous loss) is ASSUMED; 0 means purely elastic."""
    name: str = "SiO2-like"
    E: float = 70e9          # Young's modulus (Pa)
    nu: float = 0.3
    H: float = 6.4e-20       # Hamaker constant (J)
    eta: float = 0.0         # viscosity in contact (Pa s), ASSUMED
    # v5 (2026-12-15, fitted to the twin): gap-dependent damping gamma_nc * exp(-(d-a0)/lam_nc)
    # (N s/m), acting before contact; 0 = v4. See TWIN_FORCE below.
    gamma_nc: float = 0.0
    lam_nc: float = 3e-9

    def estar(self, probe: Probe) -> float:
        """Effective modulus: 1/E* = (1-nu_t^2)/E_t + (1-nu_s^2)/E_s."""
        return 1.0 / ((1 - probe.nu_tip ** 2) / probe.E_tip + (1 - self.nu ** 2) / self.E)


@dataclass
class Loop:
    """Delays in the feedback loop, besides the cantilever's own tau = 2Q/w0.
    A PI loop on a first-order lag alone never goes unstable, so without these
    the simulator rewarded ever higher gain. Sources:
      - amplitude reading: "It takes at least a time of 1/(2fc) to measure the
        amplitude"; RMS-to-DC converters "require at least several oscillation
        cycles" (Ando, Uchihashi & Fukuma 2008, Prog. Surf. Sci. 83:337).
        Modelled as a first-order low-pass; det_cycles = 5 is ASSUMED.
      - Z actuator: one damped resonance. 6.35 kHz is the main Z resonance of
        the AFM actuator in Schitter, Rijkee & Phan 2008 (IEEE CDC, "Dual
        actuation for high-bandwidth nanopositioning"); the twin's may differ.
        Qz = 10 is ASSUMED (Ando 2008's scanner had a 17.1 us response at
        171 kHz before damping, i.e. Q ~ 9 by their Q/(pi f) rule).
      - controller update period 20 us (50 kHz loop) is ASSUMED.
    The tip follows the actuator; the recorded height is the Z command
    (as a drive-voltage height channel)."""
    enabled: bool = True
    det_cycles: float = 5.0     # detector low-pass time constant, in drive cycles
    fz: float = 6.35e3          # Z actuator resonance (Hz)
    Qz: float = 10.0            # Z actuator quality factor
    ctrl_period: float = 20e-6  # feedback update period (s)


@dataclass
class Settings:
    """The knobs the controller turns."""
    A0: float = 20e-9          # free amplitude (m)
    setpoint: float = 0.8      # A_sp / A0
    Ki: float = 300.0          # integral gain (1/s), our units
    Kp: float = 0.2            # proportional gain, our units
    line_rate: float = 1.0     # lines per second (one trace + one retrace)
    drive_drop: float = 0.05   # drive where the free amplitude is 5 % below the peak,
                               # low-frequency side (Asylum "target percent" -5 %, our reading)
    boost: float = 0.0         # detachment reflex (dynamic gain, Kodera, Sakashita & Ando 2006
                               # RSI 77:083704): when the detected amplitude rises above
                               # A_up = A_sp + boost_u (A0 - A_sp), the excess x boost is added
                               # to the error the PI loop sees. 0 = off (v2 behaviour).
    boost_u: float = 0.3       # threshold as a fraction of the gap A0 - A_sp


@dataclass
class SimConfig:
    probe: Probe = field(default_factory=Probe)
    materials: tuple = (
        Material("SiO2-like", 70e9, 0.3, 6.4e-20, 0.0),
        Material("polymer-like", 1.2e9, 0.3, 7.1e-20, 5.0),
    )
    n_px: int = 256            # points per line (the twin uses 256)
    n_lines: int = 256
    size: float = 1e-6         # scan size (m)
    step_height: float = 4e-9  # terrace step (m)
    n_steps: int = 2
    rough_rms: float = 0.3e-9  # surface roughness (m)
    rough_corr: float = 25e-9  # roughness correlation length (m)
    domain_frac: float = 0.3   # area fraction of material 2
    domain_corr: float = 120e-9
    amp_noise: float = 0.02e-9 # detector noise on the amplitude reading (m rms), ASSUMED
    z_range: float = 5e-6      # piezo range (m)
    loop: Loop = field(default_factory=Loop)
    # v4 (defaults reproduce v3.1)
    sample: str = "terraces"   # see SAMPLE_KINDS
    feature_height: float = 10e-9   # grating / island / spike height (m)
    feature_period: float = 200e-9  # grating or lamella period, island size (m)
    feature_density: float = 50.0   # TipCheck spikes per um^2
    size_slow: float | None = None  # slow-axis size (m); None = square frame of n_px lines (v3.1)
    tip_dilation: bool = False      # tip follows the sample dilated by the tip shape
    # v5: phase as the twin reports it (lever phase, no tune offset); see Tables
    raw_phase: bool = False
    # v5: the twin's own sample geometry (Parameters > Sample, read 2026-12-15): stiff/soft and
    # lamellar are trapezoid line gratings (pitch, depth, duty, sidewall); stiff/soft has
    # E_high on the lines (material 0) and E_low in the grooves (material 1); lamellar,
    # sinusoidal, blazed, flat and TipCheck are one material (E_sample). False = v4 shapes.
    twin_geometry: bool = False
    duty: float = 0.5               # line width / pitch at mid-height
    sidewall_deg: float = 85.0      # line sidewall angle from horizontal
    blaze_deg: float = 17.45        # blazed grating: long facet angle
    orientation_deg: float | None = None   # grooves along the slow axis at 0; None = random (v4)


def random_config(rng: np.random.Generator, base: SimConfig | None = None) -> SimConfig:
    """Domain randomisation for training. Ranges are ASSUMED; centre them on the
    twin's values once known. The twin card names step height, modulus and
    roughness as its randomised sample settings."""
    b = base or SimConfig()
    p = b.probe
    probe = replace(p,
                    f0=p.f0 * rng.uniform(0.85, 1.15),
                    Q=p.Q * rng.uniform(0.6, 1.5),
                    k=p.k * rng.uniform(0.6, 1.6),
                    R=rng.uniform(5e-9, 25e-9))
    E1 = 10 ** rng.uniform(math.log10(20e9), math.log10(150e9))
    E2 = 10 ** rng.uniform(math.log10(0.3e9), math.log10(10e9))
    mats = (Material("hard", E1, 0.3, rng.uniform(4e-20, 1e-19), 0.0),
            Material("soft", E2, 0.3, rng.uniform(4e-20, 1e-19), rng.uniform(0.0, 20.0)))
    out = replace(b, probe=probe, materials=mats,
                  step_height=rng.uniform(0.5e-9, 10e-9),
                  n_steps=int(rng.integers(0, 4)),
                  rough_rms=rng.uniform(0.05e-9, 1.0e-9),
                  rough_corr=rng.uniform(10e-9, 60e-9),
                  domain_frac=rng.uniform(0.0, 0.5),
                  amp_noise=rng.uniform(0.005e-9, 0.05e-9))
    if b.loop.enabled:   # ranges ASSUMED; drawn last so loop-off episodes are unchanged
        out = replace(out, loop=replace(b.loop,
                                        fz=b.loop.fz * 10 ** rng.uniform(-0.3, 0.3),
                                        Qz=rng.uniform(5.0, 30.0),
                                        det_cycles=rng.uniform(2.0, 20.0)))
    return out


# ----------------------------------------------------------------------------
# v4: the twin's probes and samples (organisers' problem statement, 2026-12-15)
# ----------------------------------------------------------------------------
PROBE_PRESETS = {
    # READ FROM THE TWIN 2026-12-15 (its Parameters after params={"probe": ...}): k, f0, Q,
    # tip radius, half-angle 20 deg (sphere-capped cone, 'sphere' tip shape), and the
    # amplitude sensitivity the twin reports ("free amplitude 1 V = ... nm"):
    # AC240 54.5 nm/V, AC160 39.24 nm/V, AC55 13.08 nm/V (TWIN_AMP_NM_PER_V below).
    # Not modelled here: the twin's cantilever tilt (11 deg), tip height, lever length.
    "AC240": dict(f0=60.5e3, k=3.43, Q=120.0, R=25e-9, half_angle=math.radians(20.0)),
    "AC160": dict(f0=300e3, k=26.0, Q=450.0, R=7e-9, half_angle=math.radians(20.0)),
    "AC55": dict(f0=1.6e6, k=85.0, Q=600.0, R=7e-9, half_angle=math.radians(20.0)),
}
TWIN_AMP_NM_PER_V = {"AC240": 54.5, "AC160": 39.24, "AC55": 13.08}
SAMPLE_KINDS = ("flat", "sinusoidal", "blazed", "lamellar", "stiff_soft", "tipcheck", "terraces")


def probe_preset(name: str, **over) -> Probe:
    return replace(Probe(), **{**PROBE_PRESETS[name], **over})


def random_config_v4(rng: np.random.Generator, probe: str | None = None, sample: str | None = None,
                     base: SimConfig | None = None, n_px_choices=(128, 256, 256, 512)) -> SimConfig:
    """Randomisation over what the twin's test suite varies: probe type, sample
    type, scan size (200 nm - 2 um) and frame. All jitter widths and feature
    ranges are ASSUMED; centre them on twin measurements once known."""
    b = base or SimConfig()
    name = probe or str(rng.choice(list(PROBE_PRESETS)))
    pr = probe_preset(name)
    # twin 2026-12-15: tip_radius 2-100 nm and half_angle 5-45 deg are settable; tips are
    # sphere-capped cones ('sphere') or flat punches (not modelled) -- no pyramids
    pr = replace(pr, f0=pr.f0 * rng.uniform(0.95, 1.05), Q=pr.Q * rng.uniform(0.6, 1.5),
                 k=pr.k * rng.uniform(0.8, 1.25), R=10 ** rng.uniform(math.log10(3e-9), math.log10(40e-9)),
                 half_angle=math.radians(rng.uniform(10.0, 30.0)), tip_sides=0)
    size = 10 ** rng.uniform(math.log10(200e-9), math.log10(2e-6))
    n_px = int(rng.choice(n_px_choices))
    aspect = int(rng.choice([1, 4]))
    kind = sample or str(rng.choice(SAMPLE_KINDS))
    E1 = 10 ** rng.uniform(math.log10(20e9), math.log10(150e9))
    E2 = 10 ** rng.uniform(math.log10(0.3e9), math.log10(10e9))
    mats = (Material("hard", E1, 0.3, rng.uniform(4e-20, 1e-19), 0.0),
            Material("soft", E2, 0.3, rng.uniform(4e-20, 1e-19), rng.uniform(0.0, 20.0)))
    dx = size / n_px
    if kind in ("sinusoidal", "blazed"):
        fh = 10 ** rng.uniform(math.log10(2e-9), math.log10(40e-9))
        fp = max(size / rng.uniform(3.0, 15.0), 8 * dx)
    elif kind == "lamellar":
        fh = rng.uniform(0.0, 3e-9)
        fp = max(10 ** rng.uniform(math.log10(20e-9), math.log10(100e-9)), 6 * dx)
    elif kind == "stiff_soft":
        fh = rng.uniform(-10e-9, 20e-9)
        fp = size / rng.uniform(4.0, 12.0)
    elif kind == "tipcheck":
        fh = rng.uniform(115e-9, 145e-9)         # tuned so relief (p1-p99) ~ 85 nm as on the twin
        fp = b.feature_period
    elif kind == "tipcheck_spikes":
        fh = rng.uniform(15e-9, 60e-9)
        fp = b.feature_period
    else:
        fh, fp = b.feature_height, b.feature_period
    out = replace(b, probe=pr, materials=mats, sample=kind, size=size, n_px=n_px,
                  n_lines=n_px // aspect, size_slow=size / aspect, tip_dilation=True,
                  feature_height=fh, feature_period=fp,
                  feature_density=(rng.uniform(800.0, 1000.0) if kind == "tipcheck"  # -> ~200 visible apexes per um^2
                                   else rng.uniform(150.0, 600.0)),
                  step_height=rng.uniform(0.5e-9, 10e-9), n_steps=int(rng.integers(1, 4)),
                  rough_rms=(rng.uniform(0.05e-9, 0.5e-9) if kind != "terraces"
                             else rng.uniform(0.05e-9, 1.0e-9)),
                  rough_corr=rng.uniform(10e-9, 60e-9),
                  domain_frac=rng.uniform(0.2, 0.5),
                  domain_corr=fp,
                  amp_noise=rng.uniform(0.005e-9, 0.05e-9))
    if b.loop.enabled:
        out = replace(out, loop=replace(b.loop, fz=b.loop.fz * 10 ** rng.uniform(-0.3, 0.3),
                                        Qz=rng.uniform(5.0, 30.0),
                                        det_cycles=rng.uniform(2.0, 20.0)))
    return out


# ----------------------------------------------------------------------------
# v5: fitted to the real twin (2026-12-15). See twin_fit_2026-12-15/README.md.
# ----------------------------------------------------------------------------
# Tip-sample interaction fitted to the twin's AC force curves (AC240, flat / lamellar /
# stiff-soft, A0 16-54 nm): the twin stays in the attractive regime down to A/A0 ~ 0.2
# even at 54 nm free amplitude, with energy loss before contact and a mean force of
# -0.3..-1.1 nN. v4 (H 6.4e-20 J, a0 0.165 nm, no damping) jumped into hard contact.
# H_eff and a0 together keep the AC240 contact adhesion H R / (6 a0^2) ~ 10 nN (twin:
# MinForce -6.5..-9.5 nN in contact). These are EFFECTIVE values (a fit, not a claim
# about the twin's internal model). Refit with twin_fit_2026-12-15/fit_force.py.
TWIN_FORCE = dict(H=6.4e-18, a0=1.65e-9, gamma_nc=1.0e-6, lam_nc=3.0e-9, eta=0.0)
# Per probe (fit_force.py on the twin runs we have; AC240 from 3 force curves + 6 images,
# AC160 and AC55 from 3 images each, so less certain). Missing keys fall back to TWIN_FORCE.
# AC160 / AC55 fits are weak (loss ~3 vs ~0.3 for AC240 curves): the twin taps them lightly
# with phase near 90 deg and a MinForce that grows with amplitude; no law in the searched family
# (H, a0, gamma_nc, lam_nc, eta) reproduced that. The best were the v4 attraction with a short-
# range (contact) damping for AC160 and plain v4 for AC55 (which the problem scripts run with a
# fixed rule anyway). Revisit with force curves on these probes.
# 2026-12-15 evening, 17 new twin force curves + 10 images (twin_fit_2026-12-15/data/meas):
# on the twin ALL probes stay on the attractive branch in force curves (AC160 A0 40 nm to
# phase 127 deg, AC55 A0 10 nm to 101 deg; mean force -1..-3.5 nN), and in images MinForce
# ~ -(4..7)e-7 N s/m x (2 pi f0 A0) for all three levers (a velocity-dependent loss).
# Tried: the AC240 law on all probes (curves better: AC160 loss 3.6 -> 2.1, AC55 5.3 -> 1.3)
# and one shared grid fit (curvefit.py, best H 2e-17, a0 3 nm, gamma 3e-6: loss 1.56 vs
# 1.69). Both lose the image regime (AC160 images: attractive 3/3 with the law below,
# 1/3 with the shared laws; AC55 with damping never taps, twin taps 4-15 nN). Kept the
# per-probe laws below: images are what training sees. AC55 without damping OVER-predicts
# force (5 nm: 17 vs twin 3.6 nN median), the safe side for training.
TWIN_FORCE_BY_PROBE = {"AC240": dict(TWIN_FORCE),
                       "AC160": dict(H=6.4e-20, a0=0.165e-9, gamma_nc=3e-6, lam_nc=0.3e-9, eta=0.0),
                       "AC55": dict(H=6.4e-20, a0=0.165e-9, gamma_nc=0.0, lam_nc=0.3e-9, eta=0.0)}


def twin_force(probe: str | None) -> dict:
    return {**TWIN_FORCE, **TWIN_FORCE_BY_PROBE.get(probe or "", {})}
TWIN_E_TIP = 169e9            # twin's tip modulus (Parameters > Lever & tip > E_tip)
TWIN_DEFAULTS = dict(E_sample=70e9, E_high=3e9, E_low=0.2e9, pitch=200e-9, depth=10e-9, duty=0.5,
                     sidewall=85.0, blaze=17.45, orientation=0.0, roughness_rms=0.5e-9,
                     roughness_corr=1e-9, noise=1e-13)
TWIN_PROFILE = {"stiff/soft": "stiff_soft", "lamellar": "lamellar", "sinusoidal": "sinusoidal",
                "blazed": "blazed", "flat": "flat", "TipCheck": "tipcheck"}


def twin_materials(params: dict, force: dict | None = None) -> tuple:
    """(material 0, material 1) for the twin's sample settings with the fitted force law.
    stiff/soft: 0 = lines (E_high), 1 = grooves (E_low); else both = E_sample."""
    f = {**twin_force(params.get("probe")), **(force or {})}
    prof = params.get("profile", "flat")
    if prof == "stiff/soft":
        E0, E1 = params.get("E_high", 3e9), params.get("E_low", 0.2e9)
    else:
        E0 = E1 = params.get("E_sample", 70e9)
    mk = lambda name, E: Material(name, float(E), 0.3, f["H"], f.get("eta", 0.0), gamma_nc=f["gamma_nc"],
                                  lam_nc=f["lam_nc"])
    return (mk("lines" if prof == "stiff/soft" else "sample", E0), mk("grooves", E1))


def twin_config(params: dict, scan: dict | None = None, force: dict | None = None,
                n_lines: int | None = None) -> SimConfig:
    """SimConfig that copies the twin's Parameters (settings()['params']) and scan size /
    points / lines / aspect (settings()['scan']): probe (k, f0, Q, tip radius, half-angle,
    E_tip), sample profile and geometry, moduli, roughness, phase convention. Not modelled:
    tilt, tip height, lever length (no effect on imaged geometry seen on the twin), the
    'punch' tip shape (treated as a sphere), Sader damping (constant Q), the detector noise
    density (mapped to amp_noise, ASSUMED 1 kHz pixel band)."""
    p = {**TWIN_DEFAULTS, **params}
    sc = scan or {}
    f = {**twin_force(p.get("probe")), **(force or {})}
    probe = Probe(f0=float(p.get("f0", 60.5e3)), Q=float(p.get("Q", 120.0)), k=float(p.get("k", 3.43)),
                  R=float(p.get("tip_radius", 25e-9)), E_tip=float(p.get("E_tip", TWIN_E_TIP)),
                  a0=f["a0"], half_angle=math.radians(float(p.get("half_angle", 20.0))), tip_sides=0)
    kind = TWIN_PROFILE.get(p.get("profile", "flat"), "flat")
    size = float(sc.get("scan_size", 1e-6))
    n_px = int(sc.get("points", 256))
    asp = int(str(sc.get("aspect", "1:1")).split(":")[0])
    lines = int(n_lines or sc.get("lines", n_px // asp))
    return SimConfig(probe=probe, materials=twin_materials(p, f), n_px=n_px, n_lines=lines, size=size,
                     size_slow=size / asp, sample=kind, tip_dilation=True, raw_phase=True,
                     twin_geometry=True,
                     feature_height=(float(p["depth"]) if kind != "tipcheck" else 130e-9),
                     feature_period=float(p["pitch"]), feature_density=900.0,
                     duty=float(p["duty"]), sidewall_deg=float(p["sidewall"]), blaze_deg=float(p["blaze"]),
                     orientation_deg=float(p["orientation"]),
                     rough_rms=(0.0 if kind == "tipcheck" else float(p["roughness_rms"])),
                     rough_corr=float(p["roughness_corr"]), domain_frac=0.0,
                     amp_noise=max(float(p.get("noise", 1e-13)) * math.sqrt(1e3), 1e-13))


def twin_settings(scan: dict, tune: dict, A0: float, ki_per_gain: float = 1000.0) -> Settings:
    """Settings for the twin's scan + tune values. A0 = free amplitude (m); setpoint_ac is
    in volts, so the ratio is setpoint_ac / free amplitude in volts (t_target after a tune)."""
    v_free = float(tune.get("t_target", 1.0))
    return Settings(A0=A0, setpoint=float(scan.get("setpoint_ac", 0.8)) / v_free,
                    Ki=float(scan.get("gain", 30.0)) * ki_per_gain, Kp=0.0,
                    line_rate=float(scan.get("scan_rate", 1.0)),
                    drive_drop=-float(tune.get("t_percent", -5.0)) / 100.0)


def random_config_v5(rng: np.random.Generator, probe: str | None = None, sample: str | None = None,
                     n_px_choices=(128, 256, 256, 512), force_jitter: float = 0.3) -> SimConfig:
    """Training worlds on the twin-fitted model: twin probe presets and sample geometry,
    twin moduli, raw phase, fitted force law with +-force_jitter (log) on H_eff, gamma_nc
    and +-15 % on a0, lam_nc. Sample ranges are centred on the twin's defaults (ASSUMED
    spread: the judges' hidden sets are not known)."""
    name = probe or str(rng.choice(list(PROBE_PRESETS)))
    pr = PROBE_PRESETS[name]
    j = lambda lo, hi: rng.uniform(lo, hi)
    params = dict(probe=name, f0=pr["f0"] * j(0.97, 1.03), Q=pr["Q"] * j(0.7, 1.4), k=pr["k"] * j(0.85, 1.2),
                  tip_radius=(pr["R"] if rng.uniform() < 0.4 else 10 ** j(math.log10(3e-9), math.log10(40e-9))),
                  half_angle=(20.0 if rng.uniform() < 0.5 else j(10.0, 30.0)), E_tip=TWIN_E_TIP)
    kind = sample or str(rng.choice(["flat", "sinusoidal", "blazed", "lamellar", "stiff/soft", "TipCheck"]))
    kind = {v: k for k, v in TWIN_PROFILE.items()}.get(kind, kind)
    params.update(profile=kind,
                  E_sample=10 ** j(math.log10(1e9), math.log10(170e9)),
                  E_high=10 ** j(math.log10(0.5e9), math.log10(30e9)),
                  E_low=10 ** j(math.log10(0.03e9), math.log10(1e9)),
                  pitch=(200e-9 if rng.uniform() < 0.4 else 10 ** j(math.log10(50e-9), math.log10(600e-9))),
                  depth=(10e-9 if rng.uniform() < 0.4 else 10 ** j(math.log10(2e-9), math.log10(40e-9))),
                  duty=j(0.3, 0.7), sidewall=j(60.0, 90.0), blaze=j(8.0, 30.0),
                  orientation=(0.0 if rng.uniform() < 0.6 else j(-90.0, 90.0)),
                  roughness_rms=j(0.1e-9, 1.0e-9), roughness_corr=10 ** j(math.log10(0.5e-9), math.log10(10e-9)),
                  noise=10 ** j(-13.5, -12.5))
    size = 10 ** j(math.log10(200e-9), math.log10(2e-6))
    n_px = int(rng.choice(n_px_choices))
    asp = int(rng.choice([1, 4]))
    tf = twin_force(name)
    fz = {"H": tf["H"] * math.exp(rng.uniform(-force_jitter, force_jitter)),
          "a0": tf["a0"] * j(0.85, 1.15),
          "gamma_nc": tf["gamma_nc"] * math.exp(rng.uniform(-force_jitter, force_jitter)),
          "lam_nc": tf["lam_nc"] * j(0.85, 1.15),
          "eta": tf.get("eta", 0.0) * math.exp(rng.uniform(-force_jitter, force_jitter))}
    cfg = twin_config(params, dict(scan_size=size, points=n_px, aspect=f"{asp}:1"), fz)
    if cfg.sample == "tipcheck":
        cfg = replace(cfg, feature_height=rng.uniform(115e-9, 145e-9), feature_density=rng.uniform(800.0, 1000.0))
    b = cfg.loop
    return replace(cfg, loop=replace(b, fz=b.fz * 10 ** rng.uniform(-0.3, 0.3), Qz=rng.uniform(5.0, 30.0),
                                     det_cycles=rng.uniform(2.0, 20.0)))


def drive_ratio(probe: Probe, drop: float) -> float:
    """w/w0 where the free amplitude is (1 - drop) of the peak, low side.
    Uses delta_f ~ (f0/2Q) sqrt(1/r^2 - 1) for high Q."""
    r = 1.0 - drop
    return 1.0 - math.sqrt(1.0 / r ** 2 - 1.0) / (2.0 * probe.Q)


def drive_force(probe: Probe, A0: float, r: float) -> float:
    """Drive force F0 that gives free amplitude A0 at w = r w0."""
    return probe.k * A0 * math.sqrt((1 - r * r) ** 2 + (r / probe.Q) ** 2)


# ----------------------------------------------------------------------------
# Layer 1: tip-sample force
# ----------------------------------------------------------------------------
def dmt_force(d, Estar, H, R, a0):
    """Conservative DMT force (N), positive = repulsive. Works on arrays."""
    d = np.asarray(d, dtype=float)
    out = -H * R / (6.0 * np.maximum(d, a0) ** 2)
    delta = np.clip(a0 - d, 0.0, None)
    return out + (4.0 / 3.0) * Estar * math.sqrt(R) * delta ** 1.5


@njit(cache=False)
def _f_ts(d, v, Estar, H, R, a0, eta, gnc=0.0, lnc=1e-9):
    """Full tip-sample force incl. viscous loss; v = tip velocity (m/s).
    v5: gnc * exp(-(d - a0) / lnc) is a gap-dependent damping (N s/m) that acts
    before contact too (constant gnc in contact); 0 = v4."""
    if d >= a0:
        return -H * R / (6.0 * d * d) - gnc * math.exp(-(d - a0) / lnc) * v
    dl = a0 - d
    return (-H * R / (6.0 * a0 * a0) + (4.0 / 3.0) * Estar * math.sqrt(R) * dl ** 1.5
            - eta * math.sqrt(R * dl) * v - gnc * v)


# ----------------------------------------------------------------------------
# Layer 2: first-harmonic projections and steady-state tables
# ----------------------------------------------------------------------------
_GLX, _GLW = np.polynomial.legendre.leggauss(16)


def harmonics(zc, A, w, Estar, H, R, a0, eta, gnc=0.0, lnc=1e-9):
    """I_c = (1/pi) int_0^2pi F cos(t) dt and I_s = (1/pi) int_0^2pi F sin(t) dt
    for z = A cos(t), gap d = zc + z. The cycle is split where contact starts, and
    each part uses 16-point Gauss-Legendre, so the contact kink is resolved.
    Broadcasts over zc and A (numpy arrays)."""
    zc, A = np.broadcast_arrays(np.asarray(zc, float), np.asarray(A, float))
    q = np.clip((a0 - zc) / np.maximum(A, 1e-15), -1.0, 1.0)
    thc = np.arccos(q)[..., None]                       # contact for theta in (thc, pi]
    x, wt = _GLX, _GLW
    t1 = thc * (x + 1) / 2
    w1 = thc / 2 * wt
    t2 = thc + (math.pi - thc) * (x + 1) / 2
    w2 = (math.pi - thc) / 2 * wt
    Ic = np.zeros(zc.shape)
    Is = np.zeros(zc.shape)
    for th, ww in ((t1, w1), (t2, w2)):
        d = zc[..., None] + A[..., None] * np.cos(th)
        F = dmt_force(d, Estar, H, R, a0)
        Ic += np.sum(F * np.cos(th) * ww, axis=-1)
        if eta > 0:
            delta = np.clip(a0 - d, 0.0, None)
            Is += np.sum(eta * np.sqrt(R * delta) * A[..., None] * w * np.sin(th) ** 2 * ww, axis=-1)
        if gnc > 0:
            g = gnc * np.exp(-np.clip(d - a0, 0.0, None) / lnc)
            Is += np.sum(g * A[..., None] * w * np.sin(th) ** 2 * ww, axis=-1)
    return Ic * (2 / math.pi), Is * (2 / math.pi)


@njit(cache=False)
def _harm(zc, A, w, Estar, H, R, a0, eta, gnc, lnc, x, wt):
    """Scalar version of harmonics() for the scan kernel."""
    if A < 1e-15:
        return 0.0, 0.0
    q = (a0 - zc) / A
    if q > 1.0:
        q = 1.0
    elif q < -1.0:
        q = -1.0
    thc = math.acos(q)
    Ic = 0.0
    Is = 0.0
    for part in range(2):
        if part == 0:
            lo, hi = 0.0, thc
        else:
            lo, hi = thc, math.pi
        half = (hi - lo) / 2.0
        if half <= 0.0:
            continue
        for i in range(x.shape[0]):
            th = lo + half * (x[i] + 1.0)
            d = zc + A * math.cos(th)
            if d >= a0:
                F = -H * R / (6.0 * d * d)
                if gnc > 0.0:
                    Is += gnc * math.exp(-(d - a0) / lnc) * A * w * math.sin(th) ** 2 * half * wt[i]
            else:
                dl = a0 - d
                F = -H * R / (6.0 * a0 * a0) + (4.0 / 3.0) * Estar * math.sqrt(R) * dl ** 1.5
                if eta > 0.0:
                    Is += eta * math.sqrt(R * dl) * A * w * math.sin(th) ** 2 * half * wt[i]
                if gnc > 0.0:
                    Is += gnc * A * w * math.sin(th) ** 2 * half * wt[i]
            Ic += F * math.cos(th) * half * wt[i]
    return Ic * 2.0 / math.pi, Is * 2.0 / math.pi


@njit(cache=False)
def _peak_force(zc, A, Estar, H, R, a0, k):
    """Peak repulsive force of one tap, limited by energy: the oscillator's free
    energy k A^2 / 2 is shared between the spring and the Hertz contact,
        k (A^2 - (u + delta)^2) / 2 = (8/15) E* sqrt(R) delta^2.5,  u = zc - a0.
    Matches Runge-Kutta for sudden 1-4 nm steps to within a few % (--selftest).
    Returns (largest force in the cycle, most attractive force in the cycle)."""
    u = zc - a0
    f_top = -H * R / (6.0 * (zc + A) ** 2)        # far end of the swing, about 0
    if u >= A:                                    # no contact this cycle
        dmin = zc - A
        return f_top, -H * R / (6.0 * dmin * dmin)
    fad = -H * R / (6.0 * a0 * a0)
    c = (8.0 / 15.0) * Estar * math.sqrt(R)
    d = A - u                                     # start at full overlap; Newton
    for _ in range(12):                           # converges from the right (f concave)
        f = 0.5 * k * (A * A - (u + d) ** 2) - c * d ** 2.5
        fp = -k * (u + d) - 2.5 * c * d ** 1.5
        if fp == 0.0:
            break
        dn = d - f / fp
        if dn < 0.0:
            dn = 0.0
        if abs(dn - d) < 1e-16:
            d = dn
            break
        d = dn
    fpk = fad + (4.0 / 3.0) * Estar * math.sqrt(R) * d ** 1.5
    return max(fpk, f_top), fad


@njit(cache=False)
def _min_force_dyn(zc, A, Estar, H, R, a0, eta, gnc, lnc, w):
    """v5: most attractive instant including the damping force on the way up
    (F_cons(d) - gamma(d) w A |sin t|), sampled over the cycle. The twin's MinForce grows
    with the tap speed (AC160 -10 -> -31 nN for A0 5 -> 39 nm), which a static adhesion
    cannot give. Contact force is the plain overlap Hertz (no energy limit) here."""
    best = 1e30
    for i in range(24):
        t = math.pi * (i + 0.5) / 24.0
        d = zc - A * math.cos(t)          # t = 0 at the bottom, moving up
        v = w * A * math.sin(t)
        if d >= a0:
            F = -H * R / (6.0 * d * d) - gnc * math.exp(-(d - a0) / lnc) * v
        else:
            dl = a0 - d
            F = (-H * R / (6.0 * a0 * a0) + (4.0 / 3.0) * Estar * math.sqrt(R) * dl ** 1.5
                 - (gnc + eta * math.sqrt(R * dl)) * v)
        if F < best:
            best = F
    return best


@njit(cache=False)
def _harm_grid(zc, A, w, Estar, H, R, a0, eta, gnc, lnc, x, wt, Ic, Is):
    """harmonics() on the grid zc x A with the scalar kernel (same quadrature)."""
    for i in range(zc.shape[0]):
        for j in range(A.shape[0]):
            c, s = _harm(zc[i], A[j], w, Estar, H, R, a0, eta, gnc, lnc, x, wt)
            Ic[i, j] = c
            Is[i, j] = s


@njit(cache=False)
def _harm_pairs(zc, A, w, Estar, H, R, a0, eta, gnc, lnc, x, wt, Ic, Is):
    """harmonics() on paired 1-D arrays zc[i], A[i]."""
    for i in range(zc.shape[0]):
        c, s = _harm(zc[i], A[i], w, Estar, H, R, a0, eta, gnc, lnc, x, wt)
        Ic[i] = c
        Is[i] = s


# v3.1 (2026-12-15): build the tables with the numba kernel when numba is present
# (~5-10x faster; same maths, differences at rounding level). False = v3 numpy path.
FAST_TABLES = True


def _harmonics_tab(zc, A, w, Estar, H, R, a0, eta, gnc, lnc, grid: bool):
    if FAST_TABLES and HAVE_NUMBA:
        zc = np.ascontiguousarray(zc, float).ravel()
        A = np.ascontiguousarray(A, float).ravel()
        if grid:
            Ic = np.empty((zc.size, A.size)); Is = np.empty((zc.size, A.size))
            _harm_grid(zc, A, w, Estar, H, R, a0, eta, gnc, lnc, _GLX, _GLW, Ic, Is)
        else:
            Ic = np.empty(zc.size); Is = np.empty(zc.size)
            _harm_pairs(zc, A, w, Estar, H, R, a0, eta, gnc, lnc, _GLX, _GLW, Ic, Is)
        return Ic, Is
    if grid:
        return harmonics(zc[:, None], A[None, :], w, Estar, H, R, a0, eta, gnc, lnc)
    return harmonics(zc, A, w, Estar, H, R, a0, eta, gnc, lnc)


class Tables:
    """For one probe, drive (A0, w/w0) and a set of materials: the stable
    steady-state amplitudes at every gap z_c (refined by bisection)."""

    def __init__(self, probe: Probe, materials, A0: float, r: float,
                 dz: float = 0.04e-9, nA: int = 320, raw_phase: bool = False):
        self.probe, self.A0, self.r = probe, A0, r
        k, m, w0, Q = probe.k, probe.m, probe.w0, probe.Q
        w = r * w0
        self.w = w
        self.cc = k - m * w * w
        self.cs = m * w0 * w / Q
        self.F0 = drive_force(probe, A0, r)
        self.zc = np.arange(-2e-9, A0 + 8e-9, dz)
        self.dz = dz
        self.A = np.linspace(0.003 * A0, 1.2 * A0, nA)
        self.da = self.A[1] - self.A[0]
        nz, nm = len(self.zc), len(materials)
        self.materials = materials
        self.roots = np.full((nm, nz, 2), np.nan)
        self.n_stable = np.zeros((nm, nz), np.int64)
        self.estar = np.array([mt.estar(probe) for mt in materials])
        self.H = np.array([mt.H for mt in materials])
        self.eta = np.array([mt.eta for mt in materials])
        self.gnc = np.array([getattr(mt, "gamma_nc", 0.0) for mt in materials])
        self.lnc = np.array([getattr(mt, "lam_nc", 3e-9) for mt in materials])
        for im in range(nm):
            Ic, Is = _harmonics_tab(self.zc, self.A, w, self.estar[im],
                                    self.H[im], probe.R, probe.a0, self.eta[im],
                                    self.gnc[im], self.lnc[im], grid=True)
            G = self._G(self.A[None, :], Ic, Is)
            self._roots(im, G)
        phi_free = math.degrees(math.atan2(self.cs * A0, self.cc * A0))
        # v4: the tune sets the free phase to 90 deg. v5 raw_phase (twin, read 2026-12-15): the
        # twin reports the lever's own phase (phase_offset 0): free phase 71.6 deg at Target
        # Percent -5 (Q 120), 90 deg only when driven at resonance; attractive = above 90.
        self.phase_offset = 0.0 if raw_phase else 90.0 - phi_free

    def _G(self, A, Ic, Is):
        return (self.cc * A - Ic) ** 2 + (self.cs * A + Is) ** 2 - self.F0 ** 2

    def _roots(self, im, G):
        """Stable steady states = upward zero crossings of G(A) (checked against
        Runge-Kutta in --selftest). Keep the lowest and the highest; refine each
        by bisection with the exact projections."""
        p = self.probe
        neg = G < 0
        up = neg[:, :-1] & ~neg[:, 1:]
        rows, cols, slot = [], [], []
        for iz in range(G.shape[0]):
            idx = np.flatnonzero(up[iz])
            self.n_stable[im, iz] = idx.size
            if idx.size == 0:
                self.roots[im, iz, 0] = self.A[-1]       # off the grid (should not happen)
                continue
            for j, i in enumerate((idx[0], idx[-1]) if idx.size > 1 else (idx[0],)):
                rows.append(iz); cols.append(i); slot.append(j)
        rows, cols, slot = np.array(rows), np.array(cols), np.array(slot)
        lo, hi = self.A[cols].copy(), self.A[cols + 1].copy()
        zc = self.zc[rows]
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            Ic, Is = _harmonics_tab(zc, mid, self.w, self.estar[im], self.H[im], p.R, p.a0,
                                    self.eta[im], self.gnc[im], self.lnc[im], grid=False)
            g = self._G(mid, Ic, Is)
            lo = np.where(g < 0, mid, lo)
            hi = np.where(g < 0, hi, mid)
        self.roots[im, rows, slot] = 0.5 * (lo + hi)

    def phase(self, im: int, zc: float, A: float) -> float:
        """Phase (deg, instrument convention: free = 90, repulsive < 90)."""
        p = self.probe
        Ic, Is = harmonics(zc, A, self.w, self.estar[im], self.H[im], p.R, p.a0, self.eta[im],
                           self.gnc[im], self.lnc[im])
        return math.degrees(math.atan2(self.cs * A + float(Is), self.cc * A - float(Ic))) + self.phase_offset

    def steady(self, im: int, zc: float):
        """Stable steady states at gap zc: list of (A, phase_deg, E_dis per cycle)."""
        iz = int(round((zc - self.zc[0]) / self.dz))
        iz = min(max(iz, 0), len(self.zc) - 1)
        zg = self.zc[iz]
        out = []
        p = self.probe
        for A in self.roots[im, iz]:
            if not np.isfinite(A):
                continue
            Ic, Is = harmonics(zg, A, self.w, self.estar[im], self.H[im], p.R, p.a0, self.eta[im],
                               self.gnc[im], self.lnc[im])
            out.append((float(A), self.phase(im, zg, A), float(Is) * math.pi * A, float(zg)))
        return out


# ----------------------------------------------------------------------------
# Layer 3: the scan kernel (per pixel, per control step)
# ----------------------------------------------------------------------------
@njit(cache=False)
def _target(roots, mi, zc, zc0, dz, A, A0):
    """Stable steady amplitude nearest to the current one, at gap zc."""
    nz = roots.shape[1]
    fz = (zc - zc0) / dz
    if fz > nz - 1:
        return A0, False
    hit = False
    if fz < 0.0:
        iz = 0
        hit = True
    else:
        iz = int(fz + 0.5)
    r0 = roots[mi, iz, 0]
    r1 = roots[mi, iz, 1]
    if r1 == r1 and abs(A - r1) < abs(A - r0):
        return r1, hit
    return r0, hit


@njit(cache=False)
def _scan_kernel(h, mat, zc0, dz, roots, estar, Hm, etam, gm, lm, R, a0, k, w, cs, cc, A0,
                 A_sp, Ki, Kp, dt, nsub, decay_up, decay_down, noise, xg, wg,
                 zp, zI, A, zmin, zmax,
                 out_z, out_err, out_ph, out_fmax, out_fmin, out_esd,
                 use_loop, det_a, f00, f01, f10, f11, zact, vact, Am,
                 boost_b, A_up, dyn_min):
    npx = h.shape[0]
    crash = 0
    if not use_loop:
        zact = zp
        Am = A
    for p in range(npx):
        mi = mat[p]
        hp = h[p]
        zs = 0.0
        es = 0.0
        fmx = -1e30
        fmn = 1e30
        e2s = 0.0
        hit = False
        zc = zact - hp
        for s in range(nsub):
            # the tip moves continuously: height and material are blended
            # linearly between pixel centres (weight wq on the neighbour q)
            fr = (s + 0.5) / nsub - 0.5
            q = p - 1 if fr < 0.0 else p + 1
            if q < 0 or q >= npx:
                q = p
            wq = abs(fr)
            hx = (1.0 - wq) * hp + wq * h[q]
            mq = mat[q]
            zc = zact - hx                       # the tip follows the actuator
            # 1. force of the taps in this step, before the amplitude adapts.
            #    Across a material boundary each material is evaluated at its own
            #    steady amplitude plus the current excess (A - blended target).
            tgt, hit1 = _target(roots, mi, zc, zc0, dz, A, A0)
            if mq != mi:
                tgt2, hit2 = _target(roots, mq, zc, zc0, dz, A, A0)
                tb = (1.0 - wq) * tgt + wq * tgt2
                ex = A - tb
                fmax, fmin = _peak_force(zc, tgt + ex, estar[mi], Hm[mi], R, a0, k)
                fmax2, fmin2 = _peak_force(zc, tgt2 + ex, estar[mq], Hm[mq], R, a0, k)
                fmax = (1.0 - wq) * fmax + wq * fmax2
                fmin = (1.0 - wq) * fmin + wq * fmin2
                tgt = tb
                hit1 = hit1 or hit2
            else:
                fmax, fmin = _peak_force(zc, A, estar[mi], Hm[mi], R, a0, k)
            if dyn_min:
                fd = _min_force_dyn(zc, A, estar[mi], Hm[mi], R, a0, etam[mi], gm[mi], lm[mi], w)
                if fd < fmin:
                    fmin = fd
            if hit1:
                hit = True
            if fmax > fmx:
                fmx = fmax
            if fmin < fmn:
                fmn = fmin
            # 2. amplitude relaxes toward the nearest stable steady state
            if tgt < A:
                A = tgt + (A - tgt) * decay_down    # hitting the sample: fast
            else:
                A = tgt + (A - tgt) * decay_up      # lifting off: slow (tau)
            # 3. amplitude detector (first-order low-pass), then PI feedback
            if use_loop:
                Am = det_a * Am + (1.0 - det_a) * A
            else:
                Am = A
            am_n = Am + noise[p * nsub + s]
            e = am_n - A_sp
            e_fb = e
            if boost_b > 0.0 and am_n > A_up:
                e_fb = e + boost_b * (am_n - A_up)   # detachment reflex
            zI -= Ki * e_fb * dt
            if zI < zmin:
                zI = zmin
            elif zI > zmax:
                zI = zmax
            zp = zI - Kp * e_fb
            if zp < zmin:
                zp = zmin
            elif zp > zmax:
                zp = zmax
            # 4. Z actuator: damped resonance driven by the command zp (exact
            #    zero-order-hold step of z'' = wz^2 (zp - z) - (wz/Qz) z')
            if use_loop:
                d = zact - zp
                d_new = f00 * d + f01 * vact
                vact = f10 * d + f11 * vact
                zact = zp + d_new
            else:
                zact = zp
            zs += zp
            es += e
            e2s += e * e
        if hit:
            crash += 1
        Ic, Is = _harm(zc, A, w, estar[mi], Hm[mi], R, a0, etam[mi], gm[mi], lm[mi], xg, wg)
        out_ph[p] = math.atan2(cs * A + Is, cc * A - Ic) * 57.29577951308232
        out_z[p] = zs / nsub
        out_err[p] = es / nsub
        out_fmax[p] = fmx
        out_fmin[p] = fmn
        out_esd[p] = math.sqrt(max(e2s / nsub - (es / nsub) ** 2, 0.0))
    return zp, zI, A, crash, zact, vact, Am


# ----------------------------------------------------------------------------
# Sample
# ----------------------------------------------------------------------------
def _smooth_field(rng, n, L, corr, ny=None, Ly=None):
    """Gaussian random field with Gaussian correlation, unit variance.
    n x n over L x L (v3.1), or ny x n over Ly x L."""
    ny = n if ny is None else ny
    Ly = L if Ly is None else Ly
    kx = np.fft.fftfreq(n, d=L / n)
    ky = np.fft.fftfreq(ny, d=Ly / ny)
    K2 = kx[None, :] ** 2 + ky[:, None] ** 2
    spec = np.exp(-(math.pi ** 2) * corr ** 2 * K2)
    f = np.fft.ifft2(np.fft.fft2(rng.normal(size=(ny, n))) * np.sqrt(spec)).real
    return (f - f.mean()) / (f.std() + 1e-30)


def make_sample(cfg: SimConfig, rng: np.random.Generator):
    """Terraces + roughness (height, m) and a two-material domain map (0/1).
    v4: other sample kinds or a rectangular frame go to _make_sample_v4."""
    if cfg.sample != "terraces" or cfg.size_slow is not None:
        return _make_sample_v4(cfg, rng)
    n, L = cfg.n_px, cfg.size
    x = (np.arange(n) + 0.5) / n * L
    X, Y = np.meshgrid(x, x)                       # rows = lines (slow axis y)
    h = np.zeros((n, n))
    if cfg.n_steps > 0 and cfg.step_height > 0:
        ang = rng.uniform(0, math.pi)
        proj = X * math.cos(ang) + Y * math.sin(ang)
        cuts = np.sort(rng.uniform(proj.min(), proj.max(), cfg.n_steps))
        h += cfg.step_height * np.searchsorted(cuts, proj)
    if cfg.rough_rms > 0:
        h += cfg.rough_rms * _smooth_field(rng, n, L, cfg.rough_corr)
    mat = np.zeros((n, n), np.int64)
    if cfg.domain_frac > 0 and len(cfg.materials) > 1:
        f = _smooth_field(rng, n, L, cfg.domain_corr)
        mat = (f > np.quantile(f, 1 - cfg.domain_frac)).astype(np.int64)
    return h, mat


def _make_sample_v4(cfg: SimConfig, rng: np.random.Generator):
    """The twin's sample types (problem statement: "Stiff/soft, lamellar,
    sinusoidal and blazed gratings, a flat sample, and TipCheck (sharp peaks)").
    Shapes and sizes are ASSUMED. Rows = lines (slow axis y), columns = points."""
    nx, Lx = cfg.n_px, cfg.size
    if cfg.size_slow is None:
        ny, Ly = nx, Lx
    else:
        ny, Ly = cfg.n_lines, cfg.size_slow
    x = (np.arange(nx) + 0.5) / nx * Lx
    y = (np.arange(ny) + 0.5) / ny * Ly
    X, Y = np.meshgrid(x, y)
    h = np.zeros((ny, nx))
    mat = np.zeros((ny, nx), np.int64)
    H, P, kind = cfg.feature_height, cfg.feature_period, cfg.sample
    ang = rng.uniform(0, math.pi)
    if getattr(cfg, "orientation_deg", None) is not None:
        ang = math.radians(cfg.orientation_deg)
    proj = X * math.cos(ang) + Y * math.sin(ang)
    frac = np.mod(proj / P + rng.uniform(0, 1), 1.0)
    if getattr(cfg, "twin_geometry", False) and kind in ("stiff_soft", "lamellar", "sinusoidal", "blazed"):
        if kind in ("stiff_soft", "lamellar"):
            run = H / math.tan(math.radians(max(cfg.sidewall_deg, 1.0)))   # sidewall horizontal run
            u = np.abs(frac - 0.5) * P                                    # distance from line centre
            h += H * np.clip((cfg.duty * P / 2 + run / 2 - u) / max(run, 1e-12), 0.0, 1.0)
            if kind == "stiff_soft" and len(cfg.materials) > 1:
                mat = (h < 0.5 * H).astype(np.int64)                      # 0 = lines, 1 = grooves
        elif kind == "sinusoidal":
            h += 0.5 * H * np.sin(2 * math.pi * frac)
        else:   # blazed: long facet at the blaze angle up to the depth, then a steep return
            L1 = min(H / math.tan(math.radians(max(cfg.blaze_deg, 0.5))), 0.95 * P)
            bl = L1 / P
            h += H * np.where(frac < bl, frac / bl, (1 - frac) / (1 - bl)) - 0.5 * H
        if cfg.rough_rms > 0:
            h += cfg.rough_rms * _smooth_field(rng, nx, Lx, cfg.rough_corr, ny, Ly)
        return h, mat
    if kind == "flat":
        pass
    elif kind == "terraces":
        if cfg.n_steps > 0 and cfg.step_height > 0:
            cuts = np.sort(rng.uniform(proj.min(), proj.max(), cfg.n_steps))
            h += cfg.step_height * np.searchsorted(cuts, proj)
        if cfg.domain_frac > 0 and len(cfg.materials) > 1:
            f = _smooth_field(rng, nx, Lx, cfg.domain_corr, ny, Ly)
            mat = (f > np.quantile(f, 1 - cfg.domain_frac)).astype(np.int64)
    elif kind == "sinusoidal":
        h += 0.5 * H * np.sin(2 * math.pi * frac)
    elif kind == "blazed":
        bl = rng.uniform(0.7, 0.9)                 # long gentle facet, short steep one
        h += H * np.where(frac < bl, frac / bl, (1 - frac) / (1 - bl)) - 0.5 * H
    elif kind == "lamellar":
        duty = rng.uniform(0.4, 0.6)
        if len(cfg.materials) > 1:
            mat = (frac < duty).astype(np.int64)
        h += H * (frac < duty)
    elif kind == "stiff_soft":
        if len(cfg.materials) > 1:
            f = _smooth_field(rng, nx, Lx, P, ny, Ly)
            mat = (f > np.quantile(f, 1 - cfg.domain_frac)).astype(np.int64)
        h += H * mat
    elif kind == "tipcheck":
        # Twin-matched 2026-12-15 (real twin TipCheck Truth, 400 nm frame): dense faceted
        # triangular grains, ~200 apexes per um^2, apex heights 50-110 nm above the lowest
        # point (relief p1-p99 84 nm, rms 18 nm), facet slopes in two groups near 45 and
        # 60 deg from horizontal (none steeper than 65 deg). Modelled as the upper envelope
        # of 3-sided pyramids with random orientation (most are hidden by taller ones, so
        # feature_density here is ~4.5x the visible apex density).
        npk = rng.poisson(cfg.feature_density * Lx * Ly * 1e12)
        dx, dy = Lx / nx, Ly / ny
        h[:] = 0.0
        for _ in range(int(npk)):
            x0, y0 = rng.uniform(-0.1 * Lx, 1.1 * Lx), rng.uniform(-0.1 * Ly, 1.1 * Ly)
            hk = H * rng.uniform(0.45, 1.0)
            s = math.tan(math.radians((60.0 if rng.uniform() < 0.6 else 45.0) + rng.uniform(-4.0, 3.0)))
            phi = rng.uniform(0, 2 * math.pi / 3)
            rad = 2.0 * hk / s                     # a facet reaches the base at most this far
            i0, i1 = max(0, int((y0 - rad) / dy)), min(ny, int((y0 + rad) / dy) + 2)
            j0, j1 = max(0, int((x0 - rad) / dx)), min(nx, int((x0 + rad) / dx) + 2)
            if i0 >= i1 or j0 >= j1:
                continue
            ox, oy = X[i0:i1, j0:j1] - x0, Y[i0:i1, j0:j1] - y0
            d = np.max([ox * math.cos(phi + q * 2 * math.pi / 3) + oy * math.sin(phi + q * 2 * math.pi / 3)
                        for q in range(3)], axis=0)
            np.maximum(h[i0:i1, j0:j1], hk - s * d, out=h[i0:i1, j0:j1])
    elif kind == "tipcheck_spikes":
        # v4 model (before twin matching): sharp spikes (cones, apex half-angle 5-12 deg)
        npk = rng.poisson(cfg.feature_density * Lx * Ly * 1e12)
        dx, dy = Lx / nx, Ly / ny
        for _ in range(int(npk)):
            x0, y0 = rng.uniform(0, Lx), rng.uniform(0, Ly)
            hk = H * rng.uniform(0.3, 1.0)
            ta = math.tan(math.radians(rng.uniform(5.0, 12.0)))
            rad = hk * ta
            i0, i1 = max(0, int((y0 - rad) / dy)), min(ny, int((y0 + rad) / dy) + 2)
            j0, j1 = max(0, int((x0 - rad) / dx)), min(nx, int((x0 + rad) / dx) + 2)
            if i0 >= i1 or j0 >= j1:
                continue
            r = np.hypot(X[i0:i1, j0:j1] - x0, Y[i0:i1, j0:j1] - y0)
            np.maximum(h[i0:i1, j0:j1], hk - r / ta, out=h[i0:i1, j0:j1])
    else:
        raise ValueError(f"unknown sample kind {kind!r}; use one of {SAMPLE_KINDS}")
    if cfg.rough_rms > 0:
        h += cfg.rough_rms * _smooth_field(rng, nx, Lx, cfg.rough_corr, ny, Ly)
    return h, mat


def tip_shape(probe: Probe, dx: float, dy: float, max_height: float, max_px: int = 64):
    """Tip surface height above the apex on the pixel grid, out to max_height.
    The tip is a sharp cone (tip_sides 0) or regular n-sided pyramid with face
    half-angle half_angle, blunted by the apex sphere R (Minkowski sum: exact
    sphere-capped cone for tip_sides 0). Returns (di, dj, z) for every offset
    with z <= max_height, at most max_px pixels from the apex each way."""
    R, th = probe.R, probe.half_angle
    rx = min(max_px, int(math.ceil((max_height * math.tan(th) / math.cos(math.pi / 3) + R) / dx)) + 1)
    ry = min(max_px, int(math.ceil((max_height * math.tan(th) / math.cos(math.pi / 3) + R) / dy)) + 1)
    DI, DJ = np.meshgrid(np.arange(-ry, ry + 1), np.arange(-rx, rx + 1), indexing="ij")
    Xo, Yo = DJ * dx, DI * dy
    r = np.hypot(Xo, Yo)
    rt = R * math.cos(th)
    if probe.tip_sides < 3:
        # sphere-capped cone, exact: sphere inside the tangent circle, cone outside
        z = np.where(r <= rt, R - np.sqrt(np.maximum(R * R - r * r, 0.0)),
                     R * (1 - math.sin(th)) + (r - rt) / math.tan(th))
    else:
        # n-sided pyramid blunted by the apex ball (Minkowski sum). By the minimax
        # theorem the lower surface is z(o) = max over m in conv{n_i} of
        #   m.o / tan(th) + R - R sqrt(1 + |m|^2 / tan(th)^2)
        # (n_i = unit face normals in the plane). A concave function: its free
        # maximum is the apex sphere; otherwise the maximum lies on the polygon's
        # edge, sampled finely here.
        T = math.tan(th)
        n = probe.tip_sides
        phis = np.arange(n) * 2 * math.pi / n + math.pi / 2
        nv = np.stack([np.cos(phis), np.sin(phis)], 1)
        zb = np.full(Xo.shape, -np.inf)
        for i in range(n):
            for u in np.linspace(0.0, 1.0, 257):
                mx, my = (1 - u) * nv[i] + u * nv[(i + 1) % n]
                val = (mx * Xo + my * Yo) / T + R - R * math.sqrt(1 + (mx * mx + my * my) / (T * T))
                np.maximum(zb, val, out=zb)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(r < R, T * r / np.sqrt(np.maximum(R * R - r * r, 1e-300)), np.inf)
            ux, uy = np.where(r > 0, Xo / np.where(r > 0, r, 1), 0), np.where(r > 0, Yo / np.where(r > 0, r, 1), 0)
        en = phis + math.pi / n                               # outward edge normals of the polygon
        proj = np.max([ux * math.cos(e) + uy * math.sin(e) for e in en], axis=0)
        inside = t * proj <= math.cos(math.pi / n)
        zs = R - np.sqrt(np.maximum(R * R - r * r, 0.0))
        z = np.where(inside, zs, zb)
    z -= z[ry, rx]
    keep = z <= max_height
    return DI[keep], DJ[keep], z[keep]


def dilate_surface(h: np.ndarray, probe: Probe, dx: float, dy: float, max_px: int = 64):
    """What the tip follows: max over tip offsets o of h(p + o) - tip(o)
    (grey-scale dilation; Villarrubia 1997 J. Res. NIST 102:425). Edges padded
    with the edge value."""
    relief = float(h.max() - h.min())
    di, dj, z = tip_shape(probe, dx, dy, relief + 1e-12, max_px)
    pi, pj = int(np.abs(di).max()), int(np.abs(dj).max())
    hp = np.pad(h, ((pi, pi), (pj, pj)), mode="edge")
    ny, nx = h.shape
    out = np.full(h.shape, -np.inf)
    for a, b, c in zip(di, dj, z):
        np.maximum(out, hp[pi + a: pi + a + ny, pj + b: pj + b + nx] - c, out=out)
    return out


# ----------------------------------------------------------------------------
# The simulator
# ----------------------------------------------------------------------------
class ACModeSim:
    """Quick AC-mode AFM. Call reset(), engage(settings), then scan_line()
    repeatedly, changing the settings between lines if you like."""

    def __init__(self, cfg: SimConfig | None = None, seed: int = 0):
        self.cfg = cfg or SimConfig()
        self.reset(seed)

    # -- setup ---------------------------------------------------------------
    def reset(self, seed: int | None = None, randomize: bool = False):
        self.rng = np.random.default_rng(seed)
        if randomize:
            self.cfg = random_config(self.rng, self.cfg)
        self.h, self.mat = make_sample(self.cfg, self.rng)
        self._dil = (None, None)     # (source array, dilated) cache, v4
        self._tables = {}
        self.line = 0
        self.zp = self.zI = self.zact = self.cfg.z_range / 2
        self.vact = 0.0              # Z actuator velocity (m/s)
        self.A = self.Am = None      # true and detected amplitude
        self.engaged = False
        self._prev = None            # (height, material) where the last line ended
        return self

    def rewind(self):
        """Back to line 0, not engaged. Keeps the sample and the cached tables
        (cheap; used by the gain tests)."""
        self.line = 0
        self.zp = self.zI = self.zact = self.cfg.z_range / 2
        self.vact = 0.0
        self.A = self.Am = None
        self.engaged = False
        self._prev = None
        return self

    def scan_surface(self) -> np.ndarray:
        """The surface the tip follows: self.h (Truth), dilated by the tip shape
        when cfg.tip_dilation is on. Recomputed when self.h is replaced (not when
        it is changed in place)."""
        if not getattr(self.cfg, "tip_dilation", False):
            return self.h
        src, dil = getattr(self, "_dil", (None, None))
        if src is not self.h:
            ny, nx = self.h.shape
            dx = self.cfg.size / nx
            dy = (self.cfg.size_slow if self.cfg.size_slow is not None else self.cfg.size) / ny
            dil = dilate_surface(self.h, self.cfg.probe, dx, dy)
            self._dil = (self.h, dil)
        return dil

    def tables(self, s: Settings) -> Tables:
        """Cached per (A0 rounded to 0.25 nm, drive)."""
        A0q = round(s.A0 / 0.25e-9) * 0.25e-9
        key = (A0q, s.drive_drop)
        if key not in self._tables:
            r = drive_ratio(self.cfg.probe, s.drive_drop)
            self._tables[key] = Tables(self.cfg.probe, self.cfg.materials, A0q, r,
                                       raw_phase=getattr(self.cfg, "raw_phase", False))
        return self._tables[key]

    def free_amplitude(self, s: Settings) -> float:
        return self.tables(s).A0

    # -- tune (free cantilever, no sample) ----------------------------------
    def sweep(self, f_start: float, f_end: float, n: int = 400, A_peak: float = 20e-9,
              noise: float | None = None):
        """Frequency sweep of the free cantilever. Returns f (Hz), A (m), phase (deg).
        Drive is set so the peak amplitude is about A_peak."""
        p = self.cfg.probe
        f = np.linspace(f_start, f_end, n)
        r = f / p.f0
        F0 = p.k * A_peak / p.Q
        den = np.sqrt((1 - r ** 2) ** 2 + (r / p.Q) ** 2)
        A = F0 / p.k / den
        ph = np.degrees(np.arctan2(r / p.Q, 1 - r ** 2))
        sig = self.cfg.amp_noise if noise is None else noise
        return f, A + self.rng.normal(0, sig, n), ph

    # -- engage --------------------------------------------------------------
    def engage(self, s: Settings, stop_ratio: float = 0.9):
        """Approach from far until A/A0 <= stop_ratio (rule from US 7,665,349),
        then hand over to the feedback at the current line's first pixel."""
        T = self.tables(s)
        rows = self.h.shape[0]
        im = int(self.mat[self.line % rows, 0])
        h0 = self.scan_surface()[self.line % rows, 0]
        A = T.A0
        zc = T.zc[-1]
        while zc > T.zc[0]:
            iz = int(round((zc - T.zc[0]) / T.dz))
            r0, r1 = T.roots[im, iz]
            tgt = r0 if not np.isfinite(r1) or abs(A - r0) <= abs(A - r1) else r1
            A = tgt                      # slow approach: amplitude follows its branch
            if A <= stop_ratio * T.A0:
                break
            zc -= 0.1e-9
        self.zp = h0 + zc
        # bumpless hand-over: the P term starts from where the approach stopped
        self.zI = self.zp + s.Kp * (A - s.setpoint * T.A0)
        self.A = self.Am = A
        self.zact, self.vact = self.zp, 0.0
        self.engaged = True
        return {"zc_nm": zc * 1e9, "A_nm": A * 1e9, "A_over_A0": A / T.A0}

    # -- scan ----------------------------------------------------------------
    def _pass(self, s, T, hrow, mrow, nsub, dt):
        n = hrow.size
        out = {k: np.empty(n) for k in ("z", "err", "ph", "fmax", "fmin", "esd")}
        noise = self.rng.normal(0.0, self.cfg.amp_noise, n * nsub)
        p, L = self.cfg.probe, self.cfg.loop
        if L.enabled:
            det_a = math.exp(-dt * p.f0 / L.det_cycles)     # tau_det = det_cycles / f0
            wz = 2 * math.pi * L.fz
            F = _expm2(np.array([[0.0, 1.0], [-wz * wz, -wz / L.Qz]]) * dt)
        else:
            det_a, F = 0.0, np.eye(2)
        Am = self.A if self.Am is None else self.Am
        zp, zI, A, crash, zact, vact, Am = _scan_kernel(
            hrow, mrow, T.zc[0], T.dz, T.roots, T.estar, T.H, T.eta, T.gnc, T.lnc, p.R, p.a0, p.k,
            T.w, T.cs, T.cc, T.A0, s.setpoint * T.A0, s.Ki, s.Kp, dt, nsub,
            math.exp(-dt / p.tau), math.exp(-dt / (p.tau * TAU_DOWN)), noise, _GLX, _GLW,
            self.zp, self.zI, self.A, 0.0, self.cfg.z_range,
            out["z"], out["err"], out["ph"], out["fmax"], out["fmin"], out["esd"],
            L.enabled, det_a, F[0, 0], F[0, 1], F[1, 0], F[1, 1],
            self.zact, self.vact, Am,
            float(s.boost), T.A0 * (s.setpoint + s.boost_u * (1.0 - s.setpoint)),
            bool(getattr(self.cfg, "raw_phase", False)))   # v5: MinForce includes the damping force
        self.zp, self.zI, self.A = zp, zI, A
        self.zact, self.vact, self.Am = zact, vact, Am
        out["ph"] += T.phase_offset
        out["crash"] = crash
        return out

    def scan_line(self, s: Settings) -> dict:
        """One line: trace (left to right) then retrace. Returns arrays in nm, deg
        and nN, plus per-line metrics for a controller or a reward."""
        if not self.engaged:
            self.engage(s)
        cfg, p = self.cfg, self.cfg.probe
        T = self.tables(s)
        j = self.line % self.h.shape[0]
        hrow, mrow = self.scan_surface()[j], self.mat[j]
        n_pts = hrow.size
        dt_px = 1.0 / (s.line_rate * 2 * n_pts)
        dt_max = 0.5 * p.tau * TAU_DOWN
        if cfg.loop.enabled:
            dt_max = min(dt_max, cfg.loop.ctrl_period)
        nsub = max(4, int(math.ceil(dt_px / dt_max)))
        dt = dt_px / nsub
        if self._prev is not None:
            # slow-axis move to the new line: ramp the height over one pixel time
            # (feedback on; outputs not recorded)
            self._pass(s, T, np.array([self._prev[0], hrow[0]]),
                       np.array([self._prev[1], mrow[0]], np.int64), nsub, dt)
        tr = self._pass(s, T, hrow, mrow, nsub, dt)
        rt = self._pass(s, T, hrow[::-1].copy(), mrow[::-1].copy(), nsub, dt)
        self._prev = (hrow[0], mrow[0])
        for k in ("z", "err", "ph", "fmax", "fmin"):
            rt[k] = rt[k][::-1]
        self.line += 1

        z_tr, z_rt = tr["z"] * 1e9, rt["z"] * 1e9
        true = self.h[j] * 1e9                      # Truth: the undilated sample
        reg_tr = tr["ph"] < 90.0                   # True = repulsive
        out = {
            "line": j,
            "height_trace_nm": z_tr, "height_retrace_nm": z_rt, "true_height_nm": true,
            "amp_error_nm": tr["err"] * 1e9, "phase_deg": tr["ph"],
            "fmax_nN": np.maximum(tr["fmax"], rt["fmax"]) * 1e9,
            "fmin_nN": np.minimum(tr["fmin"], rt["fmin"]) * 1e9,
            "repulsive": reg_tr,
            "material": mrow.copy(),
        }
        d = z_tr - true
        out["metrics"] = {
            "tracking_rms_nm": float(np.std(d)),
            "trace_retrace_rms_nm": float(np.std(z_tr - z_rt)),
            "amp_error_rms_nm": float(np.sqrt(np.mean(tr["err"] ** 2)) * 1e9),
            "max_force_nN": float(out["fmax_nN"].max()),
            "min_force_nN": float(out["fmin_nN"].min()),
            "frac_repulsive": float(reg_tr.mean()),
            "regime_flips": int(np.count_nonzero(np.diff(reg_tr.astype(np.int8)))),
            "crash_pixels": int(tr["crash"] + rt["crash"]),
            "line_time_s": 1.0 / s.line_rate,
            # pixel-to-pixel scatter of the amplitude error: rises when the loop
            # rings; computable from the twin's per-pixel data too
            "ringing_nm": ringing_metric(tr["err"] * 1e9),
            # simulator-only diagnostic: ripple of the error inside a pixel
            "sub_pixel_ripple_nm": float(np.median(tr["esd"]) * 1e9),
        }
        return out

    def scan_image(self, s: Settings, n_lines: int | None = None, controller=None) -> dict:
        """Scan n_lines. If controller is given, it is called after each line as
        controller(line_output, settings) -> new Settings (a per-line policy)."""
        n_lines = n_lines or self.cfg.n_lines
        keys = ("height_trace_nm", "height_retrace_nm", "true_height_nm", "amp_error_nm",
                "phase_deg", "fmax_nN", "fmin_nN", "repulsive", "material")
        img = {k: [] for k in keys}
        img["metrics"], img["settings"] = [], []
        for _ in range(n_lines):
            o = self.scan_line(s)
            for k in keys:
                img[k].append(o[k])
            img["metrics"].append(o["metrics"])
            img["settings"].append(s)
            if controller is not None:
                s = controller(o, s)
        for k in keys:
            img[k] = np.array(img[k])
        return img


# ----------------------------------------------------------------------------
# Loop-delay helpers (day-1 gain test; the same analysis runs on twin data)
# ----------------------------------------------------------------------------
def _expm2(M: np.ndarray) -> np.ndarray:
    """Matrix exponential of a small matrix (scaling and squaring + Taylor)."""
    nrm = float(np.abs(M).sum())
    j = max(0, int(math.ceil(math.log2(nrm))) + 1) if nrm > 0 else 0
    A = M / 2.0 ** j
    E = np.eye(M.shape[0])
    term = np.eye(M.shape[0])
    for k in range(1, 14):
        term = term @ A / k
        E = E + term
    for _ in range(j):
        E = E @ E
    return E


def ringing_metric(err_nm) -> float:
    """Pixel-to-pixel scatter of the amplitude error on one line (nm): a robust
    (median-based) std of successive differences, / sqrt(2). Edges and steps
    touch few pixels, so the median ignores them; a ringing or oscillating loop
    raises it along the whole line."""
    d = np.diff(np.asarray(err_nm, float))
    if d.size < 3:
        return float("nan")
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / math.sqrt(2))


def fit_relaxation_rate(z_nm, dt_px: float, i0: int) -> float:
    """Loop rate (1/s) from a height trace after a sudden change at pixel i0
    (a step edge, or a setpoint step). Fits z - z_end ~ exp(-rate t) on the
    part between 60 % and 8 % of the remaining jump. At low gain the rate is
    about Ki x dA/dz (dA/dz ~ 1 in this simulator: rate/Ki = 0.97-1.0 at
    Ki 40-80 /s on a 4 nm step), so on the twin it converts vendor I-gain units
    to ours. Use a gain where the relaxation spans 10-30 pixels, and check that
    doubling the gain doubles the rate (else the response is not linear)."""
    z = np.asarray(z_nm, float)[i0:]
    z_end = float(np.median(z[-max(3, z.size // 5):]))
    r = np.abs(z - z_end)
    r0 = r[0]
    if not r0 > 0:
        return float("nan")
    above = np.flatnonzero(r < 0.6 * r0)
    if above.size == 0:
        return float("nan")
    i1 = int(above[0])
    below = np.flatnonzero(r[i1:] < 0.08 * r0)
    i2 = i1 + (int(below[0]) if below.size else r.size - i1)
    if i2 - i1 < 3:
        return float("nan")
    t = np.arange(i1, i2) * dt_px
    return float(-np.polyfit(t, np.log(r[i1:i2]), 1)[0])


def flat_config(cfg: SimConfig | None = None) -> SimConfig:
    """Same instrument, flat single-material sample (for gain tests)."""
    c = cfg or SimConfig()
    return replace(c, step_height=0.0, n_steps=0, rough_rms=0.05e-9, domain_frac=0.0)


def critical_gain(sim: "ACModeSim", s: Settings, ki_start: float = 50.0,
                  factor: float = 1.25, ki_max: float = 1e6, n_lines: int = 3,
                  jump: float = 10.0, floor_nm: float = 0.01):
    """Raise Ki by `factor` per test until the ringing metric exceeds both
    jump x the lowest value seen so far and floor_nm (set floor_nm above the
    twin's noise). Mirrors the operator's rule "raise the gain until oscillation
    appears". Below the limit the metric falls with gain (better tracking), so
    the jump is sharp. Resolution is one factor step.
    Returns (Ki_crit or inf, value at ki_start, value at Ki_crit)."""
    def ring(ki):
        sim.rewind()
        s2 = replace(s, Ki=ki)
        sim.engage(s2)
        ms = [sim.scan_line(s2)["metrics"] for _ in range(n_lines)]
        return float(np.median([m["ringing_nm"] for m in ms[1:]]))
    base = low = ring(ki_start)
    ki = ki_start
    while ki < ki_max:
        ki *= factor
        r = ring(ki)
        if r > max(jump * low, floor_nm):
            return ki, base, r
        low = min(low, r)
    return float("inf"), base, float("nan")


def calibrate_loop_delay(ki_crit_target: float, cfg: SimConfig | None = None,
                         s: Settings | None = None, iters: int = 10, seed: int = 0) -> SimConfig:
    """Scale the Z resonance (a lumped stand-in for all loop delays) until the
    simulator's critical gain matches the twin's, in our units. Returns the
    updated SimConfig (sample settings unchanged)."""
    cfg = cfg or SimConfig()
    s = s or Settings()
    sim = ACModeSim(flat_config(cfg), seed=seed)
    lo, hi = math.log(cfg.loop.fz / 30), math.log(cfg.loop.fz * 30)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        sim.cfg = replace(sim.cfg, loop=replace(cfg.loop, enabled=True, fz=math.exp(mid)))
        kc = critical_gain(sim, s)[0]
        if kc < ki_crit_target:
            lo = mid          # goes unstable too early: actuator too slow
        else:
            hi = mid
    return replace(cfg, loop=replace(cfg.loop, enabled=True, fz=math.exp(0.5 * (lo + hi))))


# ----------------------------------------------------------------------------
# Tune helper (reference implementation for the doc's algorithm)
# ----------------------------------------------------------------------------
def estimate_f0_Q(f, A):
    """f0 from the peak, Q from the -3 dB width (linear interpolation)."""
    i = int(np.argmax(A))
    half = A[i] / math.sqrt(2.0)
    lo = i
    while lo > 0 and A[lo] > half:
        lo -= 1
    hi = i
    while hi < len(A) - 1 and A[hi] > half:
        hi += 1
    fl = f[lo] + (half - A[lo]) * (f[lo + 1] - f[lo]) / (A[lo + 1] - A[lo])
    fh = f[hi - 1] + (half - A[hi - 1]) * (f[hi] - f[hi - 1]) / (A[hi] - A[hi - 1])
    return f[i], f[i] / (fh - fl)


# ----------------------------------------------------------------------------
# Self-test: harmonic balance vs direct Runge-Kutta integration
# ----------------------------------------------------------------------------
@njit(cache=False)
def _rk4_tap(zc, A_init, phi_init, k, m, w0, w, Q, F0, Estar, H, R, a0, eta, gnc, lnc,
             n_cycles, steps_per_cycle, n_avg):
    """Integrate m z'' = -k z - (m w0/Q) z' + F0 cos(w t) + F_ts. Returns the
    first-harmonic amplitude and phase over the last n_avg cycles, the energy
    dissipated per cycle, and the peak repulsive force."""
    T = 2.0 * math.pi / w
    h = T / steps_per_cycle
    z = A_init * math.cos(phi_init)
    v = A_init * w * math.sin(phi_init)
    t = 0.0
    X = 0.0
    Y = 0.0
    Ed = 0.0
    Fpk = -1e30
    c = m * w0 / Q
    n_tot = n_cycles * steps_per_cycle
    n_start = (n_cycles - n_avg) * steps_per_cycle
    for i in range(n_tot):
        # RK4
        a1 = (-k * z - c * v + F0 * math.cos(w * t) + _f_ts(zc + z, v, Estar, H, R, a0, eta, gnc, lnc)) / m
        z2 = z + 0.5 * h * v
        v2 = v + 0.5 * h * a1
        a2 = (-k * z2 - c * v2 + F0 * math.cos(w * (t + 0.5 * h)) + _f_ts(zc + z2, v2, Estar, H, R, a0, eta, gnc, lnc)) / m
        z3 = z + 0.5 * h * v2
        v3 = v + 0.5 * h * a2
        a3 = (-k * z3 - c * v3 + F0 * math.cos(w * (t + 0.5 * h)) + _f_ts(zc + z3, v3, Estar, H, R, a0, eta, gnc, lnc)) / m
        z4 = z + h * v3
        v4 = v + h * a3
        a4 = (-k * z4 - c * v4 + F0 * math.cos(w * (t + h)) + _f_ts(zc + z4, v4, Estar, H, R, a0, eta, gnc, lnc)) / m
        z += h * (v + 2 * v2 + 2 * v3 + v4) / 6.0
        v += h * (a1 + 2 * a2 + 2 * a3 + a4) / 6.0
        t += h
        if i >= n_start:
            X += z * math.cos(w * t) * h
            Y += z * math.sin(w * t) * h
            F = _f_ts(zc + z, v, Estar, H, R, a0, eta, gnc, lnc)
            Ed -= F * v * h
            if F > Fpk:
                Fpk = F
    Tav = n_avg * T
    X *= 2.0 / Tav
    Y *= 2.0 / Tav
    return math.sqrt(X * X + Y * Y), math.atan2(Y, X), Ed / n_avg, Fpk


@njit(cache=False)
def _rk4_step(zc1, zc2, A_init, phi_init, k, m, w0, w, Q, F0, Estar, H, R, a0, eta, gnc=0.0, lnc=1e-9):
    """Steady tapping at gap zc1 for 200 cycles, then the gap jumps to zc2.
    Returns the peak force over the first 5 cycles after the jump, and the
    amplitude (half peak-to-peak) 40 cycles after it."""
    spc = 400
    T = 2.0 * math.pi / w
    h = T / spc
    z = A_init * math.cos(phi_init)
    v = A_init * w * math.sin(phi_init)
    t = 0.0
    c = m * w0 / Q
    Fpk = -1e30
    lo = 1e30
    hi = -1e30
    for cyc in range(241):
        zc = zc1 if cyc < 200 else zc2
        for i in range(spc):
            a1 = (-k * z - c * v + F0 * math.cos(w * t) + _f_ts(zc + z, v, Estar, H, R, a0, eta, gnc, lnc)) / m
            z2 = z + 0.5 * h * v
            v2 = v + 0.5 * h * a1
            a2 = (-k * z2 - c * v2 + F0 * math.cos(w * (t + 0.5 * h)) + _f_ts(zc + z2, v2, Estar, H, R, a0, eta, gnc, lnc)) / m
            z3 = z + 0.5 * h * v2
            v3 = v + 0.5 * h * a2
            a3 = (-k * z3 - c * v3 + F0 * math.cos(w * (t + 0.5 * h)) + _f_ts(zc + z3, v3, Estar, H, R, a0, eta, gnc, lnc)) / m
            z4 = z + h * v3
            v4 = v + h * a3
            a4 = (-k * z4 - c * v4 + F0 * math.cos(w * (t + h)) + _f_ts(zc + z4, v4, Estar, H, R, a0, eta, gnc, lnc)) / m
            z += h * (v + 2 * v2 + 2 * v3 + v4) / 6.0
            v += h * (a1 + 2 * a2 + 2 * a3 + a4) / 6.0
            t += h
            if 200 <= cyc < 205:
                F = _f_ts(zc + z, v, Estar, H, R, a0, eta, gnc, lnc)
                if F > Fpk:
                    Fpk = F
            if cyc == 240:
                if z < lo:
                    lo = z
                if z > hi:
                    hi = z
    return Fpk, 0.5 * (hi - lo)


def selftest(verbose: bool = True) -> bool:
    ok = True
    probe = Probe()
    sim = ACModeSim(SimConfig(probe=probe), seed=1)

    # 1. tune: recover f0 and Q from a noisy sweep
    f, A, _ = sim.sweep(probe.f0 - 3e3, probe.f0 + 3e3, n=1200, A_peak=20e-9)
    f0e, Qe = estimate_f0_Q(f, A)
    e1 = abs(f0e / probe.f0 - 1)
    e2 = abs(Qe / probe.Q - 1)
    ok &= e1 < 0.002 and e2 < 0.05
    if verbose:
        print(f"[tune] f0 {f0e/1e3:.2f} kHz (true {probe.f0/1e3:.2f}), Q {Qe:.0f} (true {probe.Q:.0f})"
              f"  -> {'PASS' if e1 < 0.002 and e2 < 0.05 else 'FAIL'}")

    # 2. harmonic balance vs Runge-Kutta, hard and lossy-soft materials, r = 1
    A0 = 20e-9
    mats = (Material("SiO2-like", 70e9, 0.3, 6.4e-20, 0.0),
            Material("polymer-like", 1.2e9, 0.3, 7.1e-20, 5.0),
            # v5: non-contact damping (twin fit) checked against RK4 as well
            Material("v5-damped", 70e9, 0.3, 6.4e-19, 0.0, gamma_nc=1e-6, lam_nc=3e-9))
    T = Tables(probe, mats, A0, 1.0)
    if verbose:
        print("[balance vs RK4] material, gap/A0, branch: A_hb  A_rk4 (nm) | phase_hb  phase_rk4 (deg)"
              " | Cleveland sin(phi) check")
    worst_A, worst_ph, worst_cl = 0.0, 0.0, 0.0
    n_cyc = int(4 * probe.Q / math.pi) + 60          # about 4 tau, from the balance solution
    for im, mt in enumerate(mats):
        for gap in (0.95, 0.8, 0.6, 0.4):
            for (A_hb, ph_hb, _, zg) in T.steady(im, gap * A0):
                ph_raw = ph_hb - T.phase_offset
                A_rk, phi_rk, Ed, Fpk = _rk4_tap(
                    zg, A_hb, math.radians(ph_raw), probe.k, probe.m, probe.w0, T.w,
                    probe.Q, T.F0, mt.estar(probe), mt.H, probe.R, probe.a0, mt.eta, mt.gamma_nc, mt.lam_nc,
                    n_cyc, 400, 40)
                dA = abs(A_rk - A_hb) / A0
                dph = abs(math.degrees(phi_rk) - ph_raw)
                # Cleveland / Tamayo-Garcia: sin(phi) = A/A0 + Q E_dis / (pi k A A0), at w = w0
                cl = A_rk / A0 + probe.Q * Ed / (math.pi * probe.k * A_rk * A0)
                dcl = abs(math.sin(phi_rk) - cl)
                fp_model = _peak_force(zg, A_hb, mt.estar(probe), mt.H, probe.R, probe.a0, probe.k)[0]
                worst_A, worst_ph, worst_cl = max(worst_A, dA), max(worst_ph, dph), max(worst_cl, dcl)
                if verbose:
                    print(f"   {mt.name:12s} {gap:4.2f}: A {A_hb*1e9:6.2f} vs {A_rk*1e9:6.2f} nm | "
                          f"phase {ph_raw:7.2f} vs {math.degrees(phi_rk):7.2f} | sin {math.sin(phi_rk):.4f} "
                          f"vs {cl:.4f} | Fpeak model {fp_model*1e9:6.2f} vs RK4 {Fpk*1e9:6.2f} nN")
    pass2 = worst_A < 0.01 and worst_ph < 1.0 and worst_cl < 0.01
    ok &= pass2
    if verbose:
        print(f"   worst |dA|/A0 = {worst_A:.4f}, worst dphase = {worst_ph:.2f} deg, "
              f"worst Cleveland mismatch = {worst_cl:.4f}  -> {'PASS' if pass2 else 'FAIL'}")

    # 2b. a sudden step up (tip hits the sample): first-tap peak force, model vs RK4
    if verbose:
        print("[step up, gap shrinks suddenly] first-taps peak force: model vs RK4")
    worst_step = 0.0
    for im, mt in enumerate(mats):
        if mt.gamma_nc > 0:
            # v5: RK4's peak includes the damping force; the model's peak (MaxForce) is the
            # conservative force only, as the twin's MaxForce reads ~0 in its damped attractive regime
            continue
        for step in (1e-9, 2e-9, 4e-9):
            A_hb, ph_hb, _, zg = T.steady(im, 0.8 * A0)[-1]
            Fpk_rk, A_rk_after = _rk4_step(zg, zg - step, A_hb, math.radians(ph_hb - T.phase_offset),
                                           probe.k, probe.m, probe.w0, T.w, probe.Q, T.F0,
                                           mt.estar(probe), mt.H, probe.R, probe.a0, mt.eta, mt.gamma_nc, mt.lam_nc)
            Fm = _peak_force(zg - step, A_hb, mt.estar(probe), mt.H, probe.R, probe.a0, probe.k)[0]
            rel = abs(Fm / Fpk_rk - 1)
            worst_step = max(worst_step, rel)
            st2 = T.steady(im, zg - step)
            tgt = min(st2, key=lambda x: abs(x[0] - A_hb))[0]
            A_m = tgt + (A_hb - tgt) * math.exp(-40.0 / (probe.Q / math.pi * TAU_DOWN))
            if verbose:
                print(f"   {mt.name:12s} step {step*1e9:.0f} nm: model {Fm*1e9:7.1f} nN, RK4 {Fpk_rk*1e9:7.1f} nN"
                      f"  ({rel*100:.0f} % off) | amplitude 40 cycles later: model {A_m*1e9:5.2f}, "
                      f"RK4 {A_rk_after*1e9:5.2f} nm (info only)")
    pass2b = worst_step < 0.25
    ok &= pass2b
    if verbose:
        print(f"   worst {worst_step*100:.0f} %  -> {'PASS' if pass2b else 'FAIL'} (tolerance 25 %)")

    # 3. bistability exists somewhere for the hard sample at small A0
    T2 = Tables(probe, mats[:1], 8e-9, 1.0)
    bist = np.flatnonzero(T2.n_stable[0] >= 2)
    if verbose:
        if bist.size:
            print(f"[bistability] hard sample, A0 = 8 nm: two stable states for gaps "
                  f"{T2.zc[bist[0]]*1e9:.2f}-{T2.zc[bist[-1]]*1e9:.2f} nm")
        else:
            print("[bistability] none found at A0 = 8 nm (fine, depends on parameters)")

    # 4. a scan runs and the feedback tracks
    sim = ACModeSim(SimConfig(n_px=128, n_lines=16), seed=3)
    s = Settings()
    sim.engage(s)
    ms = [sim.scan_line(s)["metrics"] for _ in range(8)]
    trk = np.median([m["tracking_rms_nm"] for m in ms])
    pass4 = np.isfinite(trk) and trk < 2.0
    ok &= pass4
    if verbose:
        m = ms[-1]
        print(f"[scan] tracking rms {trk:.2f} nm, max force {m['max_force_nN']:.2f} nN, "
              f"repulsive {m['frac_repulsive']*100:.0f} %  -> {'PASS' if pass4 else 'FAIL'}")

    # 5. loop delays: a finite gain limit with delays on, none with them off
    kc_on = critical_gain(ACModeSim(flat_config(), seed=0), Settings())[0]
    kc_off = critical_gain(ACModeSim(flat_config(SimConfig(loop=Loop(enabled=False))), seed=0),
                           Settings())[0]
    pass5 = 1e3 < kc_on < 1e6 and not math.isfinite(kc_off)
    ok &= pass5
    if verbose:
        print(f"[loop delays] critical I gain with delays: {kc_on:.0f} /s; without: "
              f"{'none up to 1e6' if not math.isfinite(kc_off) else f'{kc_off:.0f}'} /s"
              f"  -> {'PASS' if pass5 else 'FAIL'}")
        print("ALL PASS" if ok else "SOME CHECKS FAILED")
    return bool(ok)


# ----------------------------------------------------------------------------
# Demo figure and benchmark
# ----------------------------------------------------------------------------
def demo(path: str, n: int = 128, seed: int = 2):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = SimConfig(n_px=n, n_lines=n)
    sim = ACModeSim(cfg, seed=seed)
    s = Settings(A0=20e-9, setpoint=0.75, Ki=300.0, Kp=0.2, line_rate=1.0)
    sim.engage(s)
    img = sim.scan_image(s)
    ht = img["height_trace_nm"]
    ht = ht - np.median(ht, axis=1, keepdims=True)  # line-by-line flatten
    tru = img["true_height_nm"] - np.median(img["true_height_nm"], axis=1, keepdims=True)
    panels = [
        (tru, "Sample: true height (nm)", "copper"),
        (ht, "Measured height, trace (nm)", "copper"),
        (img["amp_error_nm"], "Amplitude error (nm)", "RdBu_r"),
        (img["phase_deg"], "Phase (deg; <90 = repulsive)", "viridis"),
        (img["fmax_nN"], "Peak force per pixel (nN)", "magma"),
        (img["material"].astype(float), "Material map (0 hard, 1 soft)", "gray"),
    ]
    fig, ax = plt.subplots(2, 3, figsize=(12, 7.6))
    for a, (data, title, cmap) in zip(ax.ravel(), panels):
        lo, hi = np.percentile(data, [2, 98] if "Phase" in title else [1, 99])
        im = a.imshow(data, cmap=cmap, vmin=lo, vmax=hi if hi > lo else lo + 1,
                      extent=[0, cfg.size * 1e6, cfg.size * 1e6, 0])
        a.set_title(title, fontsize=10)
        a.set_xlabel("µm", fontsize=8)
        fig.colorbar(im, ax=a, fraction=0.046, pad=0.03)
    m = img["metrics"]
    fig.suptitle(
        "SIMULATED DEMO (our quick AC-mode simulator, not the twin)  |  "
        f"A0 = {s.A0*1e9:.0f} nm, setpoint {s.setpoint:.2f}, {s.line_rate:g} line/s  |  "
        f"tracking rms {np.median([x['tracking_rms_nm'] for x in m]):.2f} nm, "
        f"peak force median {np.median(img['fmax_nN']):.1f} nN, max {img['fmax_nN'].max():.1f} nN",
        fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    return img


def bench(n_lines: int = 20):
    sim = ACModeSim(SimConfig(), seed=0)
    s = Settings()
    t = time.time()
    sim.tables(s)
    t_tab = time.time() - t
    sim.engage(s)
    sim.scan_line(s)               # compile
    t = time.time()
    for _ in range(n_lines):
        sim.scan_line(s)
    dt = (time.time() - t) / n_lines
    print(f"numba: {HAVE_NUMBA}; table build {t_tab:.2f} s; {dt*1e3:.1f} ms per 256-point line "
          f"(trace + retrace) = {1/dt:.0f} lines/s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--demo", metavar="PNG")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--gain-limit", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)
    if a.demo:
        demo(a.demo)
        print("saved", a.demo)
    if a.bench:
        bench()
    if a.gain_limit:
        for lab, c in (("delays on ", flat_config()),
                       ("delays off", flat_config(SimConfig(loop=Loop(enabled=False))))):
            kc = critical_gain(ACModeSim(c, seed=0), Settings())[0]
            print(f"{lab}: critical I gain {kc:.0f} /s (flat sample, default settings)")
    if not (a.selftest or a.demo or a.bench or a.gain_limit):
        ap.print_help()
