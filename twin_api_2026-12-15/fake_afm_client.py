"""
fake_afm_client.py (v2) -- an offline stand-in for the organisers' afm_client.py, built on
our simulator (ac_mode_sim v4). 2026-12-15.

v2 MIRRORS THE REAL CLIENT (official/afm_client.py, downloaded from smartafm.com on
2026-12-15) and the setting names and ranges read from the twin itself the same day:
same classes (Twin, Run, Line, TwinError), same method names and arguments, nested
settings {'scan', 'params', 'force', 'tune'}, SI units (Amplitude in metres, setpoint_ac
in volts). A script tested here runs on the twin by changing one import:
    from fake_afm_client import Twin   ->   from afm_client import Twin

FAKE-ONLY extras: Twin(..., seed=, hidden_gain_scale=, randomize=) and Twin.truth()
(the hidden values, for our own checks; on the real twin they are its Parameters).

READ FROM THE REAL TWIN (2026-12-15)
    scan: mode 'AC Mode', scan_size 5e-8..4e-6, points 16..1024, lines 8..512,
          aspect '1:1'|'2:1'|'4:1'|'8:1', scan_rate 0.1..10, scan_angle, setpoint_ac 0.01..5 V,
          gain 0..100, drive_amp 0.001..2 V, drive_freq, phase_offset, frame 'up'|'down'
    params: probe AC240|AC160|AC55 (loads k, f0, Q, tip_radius, half_angle), profile
          'stiff/soft'|'lamellar'|'sinusoidal'|'blazed'|'flat'|'TipCheck', pitch, depth,
          roughness_rms, roughness_corr, E_sample, E_high, E_low, tip_shape, noise, ...
    force: force_dist, velocity, trig_ratio, x, y, dwell, sample_rate, lpf
    tune:  t_width, t_target (V), t_percent
    Probe presets: ac_mode_sim.PROBE_PRESETS and TWIN_AMP_NM_PER_V.
    Changing setpoint_ac, gain, scan_rate and drive_amp between held lines works on the twin.
    Force-curve columns: Time, Segment, ZSensor, Deflection, Force, Amplitude, Phase.
    frame 'down': the first scanned line is image row lines - 1.

STILL GUESSED (check on the twin)
    - The twin's integral gain unit vs our Ki (1/s): hidden_gain_scale (default 1000, MEASURED
      2026-12-15: the twin starts ringing at gain ~45 (AC240) / ~50 (AC160), flat sample, 16 nm
      free amplitude, setpoint 80 %, at 2 and 8 Hz; our simulator's critical Ki for the same
      AC240 case is ~45,700 /s -> ~1000 per twin unit. Was a guess of 40).
    - Drive amplitude per volt of free amplitude for AC160 / AC55 (AC240: 0.1053 V -> 1 V).
    - Key names inside schema(), run.metrics() and line.metrics (we use error_rms,
      trace_retrace_rms, phase_mean, attractive_fraction as in the problem statement).
    - The twin's TipCheck is dense faceted grains (~100 nm relief); our 'tipcheck' is
      sharp cones. Gratings, lamellar and stiff/soft follow our own geometry.

SIMULATOR LIMITS
    MaxForce/MinForce per pixel over trace and retrace together. NormMean and Deflection
    are zeros. Tilt, tip height and lever length are not modelled; tip_shape 'punch' is
    treated as 'sphere'. A new image redraws the noise, not the sample.
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
from dataclasses import replace

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "ac_sim_2026-12-14"))
from ac_mode_sim import (ACModeSim, Material, SimConfig, Settings, probe_preset,  # noqa: E402
                         estimate_f0_Q, drive_ratio, PROBE_PRESETS, TWIN_AMP_NM_PER_V)

__all__ = ["Twin", "Run", "Line", "TwinError"]

_KP = 0.1                     # proportional gain, not exposed (hidden; GUESS)
_DRIVE_PER_V = {"AC240": 0.10526, "AC160": 0.10526, "AC55": 0.10526}   # drive V per V of free amplitude
                              # (AC240 measured on the twin; AC160 / AC55 GUESSED equal)
_PROFILE_KIND = {"stiff/soft": "stiff_soft", "lamellar": "lamellar", "sinusoidal": "sinusoidal",
                 "blazed": "blazed", "flat": "flat", "TipCheck": "tipcheck"}
_ASPECT = {"1:1": 1, "2:1": 2, "4:1": 4, "8:1": 8}

DEFAULTS = {
    "scan": {"mode": "AC Mode", "scan_size": 1e-06, "points": 256, "lines": 64, "aspect": "4:1",
             "scan_angle": 0.0, "gain": 30.0, "frame": "down", "scan_rate": 1.0, "setpoint_ac": 0.8,
             "drive_amp": 0.1, "drive_freq": 60500.0, "phase_offset": 0.0},
    "params": {"probe": "AC240", "k": 3.43, "f0": 60500.0, "Q": 120.0, "tip_radius": 2.5e-08,
               "half_angle": 20.0, "tilt": 11.0, "tip_height": 1.5e-05, "lever_length": 0.000225,
               "tip_shape": "sphere", "damping_model": "constant Q per mode", "E_tip": 1.69e11,
               "profile": "stiff/soft", "pitch": 2e-07, "depth": 1e-08, "duty": 0.5, "sidewall": 85.0,
               "blaze": 17.45, "orientation": 0.0, "roughness_rms": 5e-10, "roughness_corr": 1e-09,
               "E_sample": 7e10, "E_high": 3e9, "E_low": 2e8, "noise": 1e-13},
    "force": {"force_dist": 2e-07, "velocity": 4e-07, "trig_ratio": 0.3, "x": 0.0, "y": 0.0, "dwell": 0.0,
              "sample_rate": 20000.0, "lpf": 10000.0},
    "tune": {"t_width": 5000.0, "t_target": 1.0, "t_percent": -5.0},
}
LIMITS = {
    "scan": {"scan_size": (5e-8, 4e-6), "points": (16, 1024), "lines": (8, 512), "scan_rate": (0.1, 10.0),
             "scan_angle": (-180, 180), "setpoint_ac": (0.01, 5.0), "gain": (0.0, 100.0),
             "drive_amp": (0.001, 2.0), "drive_freq": (5e3, 2.5e6), "phase_offset": (-180, 180),
             "mode": ["AC Mode"], "frame": ["up", "down"], "aspect": list(_ASPECT)},
    "params": {"probe": list(PROBE_PRESETS), "k": (0.05, 200), "f0": (1e4, 2e6), "Q": (10, 2000),
               "tip_radius": (2e-9, 1e-7), "half_angle": (5, 45), "tilt": (0, 20), "tip_shape": ["sphere", "punch"],
               "profile": list(_PROFILE_KIND), "pitch": (2e-8, 2e-6), "depth": (0, 2e-7), "duty": (0.1, 0.9),
               "sidewall": (30, 90), "blaze": (1, 45), "orientation": (-90, 90), "roughness_rms": (0, 5e-9),
               "roughness_corr": (5e-10, 2e-7), "E_sample": (1e7, 5e11), "E_high": (1e7, 5e11),
               "E_low": (1e7, 5e11), "noise": (0, 1e-11)},
    "force": {"force_dist": (1e-8, 1e-6), "velocity": (1e-8, 1e-5), "trig_ratio": (0.1, 0.95)},
    "tune": {"t_width": (100, 2e5), "t_target": (0.05, 5.0), "t_percent": (-50, 50)},
}
# settings a held / running image takes over from the next line (checked on the twin)
LIVE_SCAN = {"setpoint_ac", "gain", "drive_amp", "drive_freq", "scan_rate", "scan_angle", "phase_offset"}
_UNITS = {"Height": "m", "ZSensor": "m", "Amplitude": "m", "Phase": "deg", "Deflection": "m", "Truth": "m",
          "MaxForce": "N", "MinForce": "N", "NormMean": "N"}


class TwinError(RuntimeError):
    """The server refused a request; the message says why."""


def _check(group: str, d: dict):
    for k, v in d.items():
        if k not in DEFAULTS[group]:
            raise TwinError(f"400: unknown {group} setting {k!r}")
        lim = LIMITS[group].get(k)
        if isinstance(lim, list) and v not in lim:
            raise TwinError(f"400: {k} must be one of {lim}")
        if isinstance(lim, tuple) and not (lim[0] <= float(v) <= lim[1]):
            raise TwinError(f"400: {k} = {v} outside {lim[0]}..{lim[1]}")


class Line:
    """One scan line: line (its row in the image), number (its place in the scan order),
    setpoint (m of amplitude), data[channel][direction] (numpy), metrics (dict)."""

    def __init__(self, number, row, setpoint_m, data, metrics, units):
        self.number, self.line, self.setpoint = number, row, setpoint_m
        self.sweep = None
        self.metrics = metrics
        self.units = units
        self.data = data

    def __repr__(self):
        return f"<Line {self.line} (#{self.number}) {list(self.data)}>"


class Run:
    """An image (or force curve) on the fake server. The scan happens in this process."""

    def __init__(self, twin: "Twin", kind: str, hold: bool = False, curve: dict | None = None):
        self.twin, self.kind, self._hold = twin, kind, hold
        self.id = f"fake-{twin._next_id()}"
        self._curve = curve
        self._done = 0
        self.n_lines = 0
        if kind != "image":
            return
        st = twin._state["scan"]
        self.scan = dict(st)
        self.n_lines = int(st["lines"])
        self.rows = list(range(self.n_lines))[::-1] if st["frame"] == "down" else list(range(self.n_lines))
        self.store = {(c, d): np.full((self.n_lines, int(st["points"])), np.nan)
                      for c in _UNITS for d in ("Trace", "Retrace")}
        self.line_metrics = []
        self.sim_time_s = 0.0
        self._released = True
        self._pending = None
        self._stopped = False

    # -- scanning ------------------------------------------------------------------
    def _scan_one(self):
        tw = self.twin
        row = self.rows[self._done]
        tw.sim.line = row                              # the sample row under this line
        s = tw._settings_from(self.scan)
        o = tw.sim.scan_line(s)
        sp_m = s.setpoint * s.A0
        amp_tr = sp_m + o["amp_error_nm"] * 1e-9
        amp_rt = sp_m + o.get("amp_error_retrace_nm", o["amp_error_nm"]) * 1e-9
        z = np.zeros_like(amp_tr)
        d = {"Height": (o["height_trace_nm"] * 1e-9, o["height_retrace_nm"] * 1e-9),
             "ZSensor": (o["height_trace_nm"] * 1e-9, o["height_retrace_nm"] * 1e-9),
             "Amplitude": (amp_tr, amp_rt), "Phase": (o["phase_deg"], o["phase_deg"].copy()),
             "Truth": (o["true_height_nm"] * 1e-9, o["true_height_nm"] * 1e-9),
             "MaxForce": (o["fmax_nN"] * 1e-9, o["fmax_nN"] * 1e-9),
             "MinForce": (o["fmin_nN"] * 1e-9, o["fmin_nN"] * 1e-9),
             "NormMean": (z, z.copy()), "Deflection": (z, z.copy())}
        for c, (tr, rt) in d.items():
            self.store[(c, "Trace")][row] = tr
            self.store[(c, "Retrace")][row] = rt
        err = np.concatenate([amp_tr - sp_m, amp_rt - sp_m])
        self.line_metrics.append({"error_rms": float(np.sqrt(np.mean(err ** 2))),
                                  "trace_retrace_rms": float(np.std(d["Height"][0] - d["Height"][1])),
                                  "phase_mean": float(np.mean(o["phase_deg"])),
                                  "attractive_fraction": float(np.mean(o["phase_deg"] > 90.0))})
        dt = 1.0 / float(self.scan["scan_rate"])
        self.sim_time_s += dt
        tw.sim_time_s += dt
        self._done += 1

    def _apply(self, scan=None, params=None):
        scan = dict(scan or {})
        _check("scan", scan)
        bad = [k for k in scan if k not in LIVE_SCAN]
        if bad:
            raise TwinError(f"400: fake twin: {bad} cannot change during a scan")
        if params:
            raise TwinError("400: fake twin: Parameters cannot change during a scan")
        self.scan.update(scan)
        self.twin._state["scan"].update(scan)        # they become the present settings (as on the twin)

    def lines(self, after: int = 0, channels=None, follow: bool = True):
        """The scan lines from number `after` on, each as soon as it is scanned."""
        chans = list(channels) if channels else list(_UNITS)
        n = after
        while n < self.n_lines and not self._stopped:
            while self._done <= n:
                if self._hold and self._done > 0:
                    if not self._released:
                        raise TwinError("fake twin: hold=True -- call run.next() after each line")
                    if self._pending is not None:
                        self._apply(**self._pending)
                    self._pending, self._released = None, False
                self._scan_one()
            row = self.rows[n]
            d = {c: {"Trace": self.store[(c, "Trace")][row].copy(),
                     "Retrace": self.store[(c, "Retrace")][row].copy()} for c in chans}
            s = self.twin._settings_from(self.scan)
            yield Line(n, row, s.setpoint * s.A0, d, self.line_metrics[n], {c: _UNITS[c] for c in chans})
            n += 1
            if not follow and n >= self._done:
                return

    def next(self, scan=None, params=None) -> dict:
        """With hold=True: apply these settings (optional) and scan the next line."""
        self._pending = {"scan": scan, "params": params}
        self._released = True
        return {"ok": True}

    def set(self, scan=None, params=None) -> dict:
        self._apply(scan, params)
        return {"ok": True}

    def hold(self, on: bool = True) -> dict:
        self._hold = bool(on)
        self._released = True
        return {"hold": self._hold}

    def stop(self):
        self._stopped = True
        return {"ok": True}

    def state(self) -> dict:
        if self.kind != "image" or self._done >= self.n_lines:
            st = "done"
        else:
            st = "stopped" if self._stopped else "running"
        return {"id": self.id, "status": st, "lines_done": self._done}

    @property
    def status(self) -> str:
        return self.state()["status"]

    def wait(self, poll: float = 0.0) -> dict:
        if self.kind == "image":
            for _ in self.lines():
                if self._hold:
                    self.next()
        return self.state()

    def metrics(self) -> dict:
        lm = getattr(self, "line_metrics", [])
        if not lm:
            return {}
        out = {k: float(np.mean([x[k] for x in lm])) for k in lm[0]}
        out["lines"] = len(lm)
        out["simulated_time_s"] = self.sim_time_s
        return out

    def image(self, channel="Height", direction="Trace") -> np.ndarray:
        return self.store[(channel, direction)].copy()

    def force_curve(self) -> dict:
        return {k: np.asarray(v, float) for k, v in self._curve.items()}

    def download(self, name: str, path: str | None = None) -> str:
        """Saves .npz instead of images.h5 / curve.csv (fake)."""
        path = path or f"{self.id}_{name}.npz"
        if self.kind == "image":
            np.savez_compressed(path, **{f"{c}_{d}": a for (c, d), a in self.store.items()})
        else:
            np.savez_compressed(path, **self._curve)
        return path

    def __repr__(self):
        return f"<Run {self.id}>"


class Twin:
    """Fake twin, one user. Fake-only keywords: seed (sample and noise), hidden_gain_scale
    (our Ki in 1/s per twin gain unit), randomize (draw hidden lever and tip values around
    the preset, as a judge might)."""

    def __init__(self, url: str = "fake://", key: str = "", timeout: float = 60.0, seed: int = 0,
                 hidden_gain_scale: float = 1000.0, randomize: bool = False):
        self.url, self.seed = url, seed
        self._rng = np.random.default_rng(seed)
        self._gain_scale = hidden_gain_scale
        self._randomize = randomize
        self._state = copy.deepcopy(DEFAULTS)
        self._ids = 0
        self.sim_time_s = 0.0
        self.sim = None
        self._key = None
        self._load_probe(self._state["params"]["probe"])
        self._build()

    # -- hidden plumbing -------------------------------------------------------------
    def _next_id(self):
        self._ids += 1
        return self._ids

    def _load_probe(self, name):
        p = PROBE_PRESETS[name]
        upd = {"k": p["k"], "f0": p["f0"], "Q": p["Q"], "tip_radius": p["R"],
               "half_angle": math.degrees(p["half_angle"])}
        if self._randomize:
            r = self._rng
            upd.update(k=upd["k"] * r.uniform(0.8, 1.25), f0=upd["f0"] * r.uniform(0.97, 1.03),
                       Q=upd["Q"] * r.uniform(0.7, 1.4),
                       tip_radius=10 ** r.uniform(math.log10(3e-9), math.log10(40e-9)),
                       half_angle=r.uniform(10.0, 30.0))
        self._state["params"].update(upd)
        self._state["params"]["probe"] = name
        self._state["scan"]["drive_freq"] = upd["f0"]

    @property
    def invols(self):
        """Hidden: m of amplitude per V (the twin shows it as 'free amplitude 1 V = ... nm')."""
        return TWIN_AMP_NM_PER_V[self._state["params"]["probe"]] * 1e-9

    def _cfg(self) -> SimConfig:
        sc, pa = self._state["scan"], self._state["params"]
        n, nl = int(sc["points"]), int(sc["lines"])
        size = float(sc["scan_size"])
        probe = replace(probe_preset(pa["probe"]), k=pa["k"], f0=pa["f0"], Q=pa["Q"], R=pa["tip_radius"],
                        half_angle=math.radians(pa["half_angle"]), tip_sides=0)
        kind = _PROFILE_KIND[pa["profile"]]
        if kind == "stiff_soft":
            mats = (Material("hard", pa["E_high"], 0.3, 6e-20, 0.0), Material("soft", pa["E_low"], 0.3, 6e-20, 5.0))
        else:
            mats = (Material("hard", pa["E_sample"], 0.3, 6e-20, 0.0), Material("soft", pa["E_sample"], 0.3, 6e-20, 0.0))
        fh = pa["depth"] if kind != "tipcheck" else 100e-9      # twin TipCheck relief ~100 nm (seen 2026-12-15)
        dens = float(np.random.default_rng(self.seed + 7).uniform(150, 600))
        return replace(SimConfig(), probe=probe, materials=mats, sample=kind, size=size, n_px=n, n_lines=nl,
                       size_slow=size / _ASPECT[sc["aspect"]], tip_dilation=True, feature_height=fh,
                       feature_period=pa["pitch"], feature_density=dens,
                       rough_rms=pa["roughness_rms"], rough_corr=max(pa["roughness_corr"], 1e-9),
                       domain_frac=pa["duty"], domain_corr=pa["pitch"])

    def _build(self):
        sc, pa = self._state["scan"], self._state["params"]
        key = (json.dumps(pa, sort_keys=True), sc["scan_size"], sc["points"], sc["lines"], sc["aspect"])
        if key != self._key:
            self.sim = ACModeSim(self._cfg(), seed=self.seed)
            self._key = key

    def _settings_from(self, scan: dict) -> Settings:
        name = self._state["params"]["probe"]
        A0_V = scan["drive_amp"] / _DRIVE_PER_V[name]
        A0 = A0_V * self.invols
        sp = min(max(scan["setpoint_ac"] / A0_V, 0.0), 1.0) if A0_V > 0 else 0.0
        return Settings(A0=A0, setpoint=sp, Ki=scan["gain"] * self._gain_scale, Kp=_KP,
                        line_rate=scan["scan_rate"], drive_drop=0.05)

    def truth(self) -> dict:
        """FAKE ONLY: the hidden instrument values."""
        p = self._state["params"]
        return {"tip_radius": p["tip_radius"], "half_angle": p["half_angle"], "k": p["k"], "f0": p["f0"],
                "Q": p["Q"], "invols_m_per_V": self.invols, "gain_scale": self._gain_scale}

    # -- settings (as the real client) ---------------------------------------------------
    def schema(self) -> dict:
        """GUESSED shape (the real one is GET /api/me): {group: {key: {default, min, max | choices}}}."""
        out = {}
        for g, d in DEFAULTS.items():
            out[g] = {}
            for k, v in d.items():
                lim = LIMITS[g].get(k)
                e = {"default": v}
                if isinstance(lim, tuple):
                    e.update(min=lim[0], max=lim[1])
                elif isinstance(lim, list):
                    e["choices"] = lim
                out[g][k] = e
        return out

    def settings(self) -> dict:
        """The present settings: {'scan': {...}, 'params': {...}, 'force': {...}, 'tune': {...}}."""
        return copy.deepcopy(self._state)

    def set(self, scan=None, params=None, force=None, tune=None) -> dict:
        for g, d in (("scan", scan), ("params", params), ("force", force), ("tune", tune)):
            if d:
                _check(g, d)
        if params and "probe" in params:
            self._load_probe(params["probe"])
            params = {k: v for k, v in params.items() if k != "probe"}
        for g, d in (("scan", scan), ("params", params), ("force", force), ("tune", tune)):
            if d:
                self._state[g].update(d)
        self._build()
        return {"settings": self.settings()}

    def reset_parameters(self):
        self._state["params"] = copy.deepcopy(DEFAULTS["params"])
        self._load_probe("AC240")
        self._build()
        return {"settings": self.settings()}

    # -- runs ---------------------------------------------------------------------------
    def image(self, hold: bool = False, params: dict | None = None, **scan) -> Run:
        self.set(scan=scan or None, params=params or None)
        self.sim.rng = np.random.default_rng(int(self._rng.integers(1 << 31)))   # new noise seed per run
        self.sim.rewind()
        return Run(self, "image", hold=hold)

    def tune(self, auto: bool = False) -> dict:
        """Frequency sweep of the free lever; auto=True sets drive_freq and drive_amp for t_target."""
        p = self.sim.cfg.probe
        tt = self._state["tune"]
        A_V = tt["t_target"]
        f = np.linspace(p.f0 * (1 - 3 / p.Q), p.f0 * (1 + 3 / p.Q), 600)
        _, A, ph = self.sim.sweep(f[0], f[-1], f.size, A_peak=A_V * self.invols)
        f0, Q = estimate_f0_Q(f, A)
        df = float(f0 * drive_ratio(replace(p, f0=f0, Q=Q), -tt["t_percent"] / 100.0))
        if auto:
            self._state["scan"]["drive_freq"] = df
            self._state["scan"]["drive_amp"] = A_V * _DRIVE_PER_V[self._state["params"]["probe"]]
        return dict(frequency=f, amplitude=A / self.invols, phase=ph, f0=float(f0), q=float(Q),
                    drive_frequency=df, settings=self.settings())

    def force_curve(self, params: dict | None = None, **force) -> Run:
        """AC force curve at the frame centre with the present drive. Columns as the twin's curve.csv."""
        self.set(force=force or None, params=params or None)
        fo = self._state["force"]
        s = self._settings_from(self._state["scan"])
        T = self.sim.tables(s)
        row = self.sim.h.shape[0] // 2
        im = int(self.sim.mat[row, self.sim.h.shape[1] // 2])
        n = 400
        zs = np.linspace(T.zc[-1], max(T.zc[0], T.zc[-1] - fo["force_dist"]), n)

        def walk(z, A):
            As, phs = [], []
            for zc in z:
                iz = min(max(int(round((zc - T.zc[0]) / T.dz)), 0), len(T.zc) - 1)
                r0, r1 = T.roots[im, iz]
                A = r0 if not np.isfinite(r1) or abs(A - r0) <= abs(A - r1) else r1
                As.append(A)
                phs.append(T.phase(im, T.zc[iz], A))
            return np.array(As), np.array(phs), A
        Aa, pa, Aend = walk(zs, T.A0)
        Ar, pr, _ = walk(zs[::-1], Aend)
        z = np.concatenate([zs, zs[::-1]]) - zs[-1]
        curve = {"Time": np.arange(2 * n) * (fo["force_dist"] / fo["velocity"]) / n,
                 "Segment": np.r_[np.zeros(n), np.ones(n)], "ZSensor": z,
                 "Deflection": np.zeros(2 * n), "Force": np.zeros(2 * n),
                 "Amplitude": np.concatenate([Aa, Ar]), "Phase": np.concatenate([pa, pr])}
        return Run(self, "force", curve=curve)

    def runs(self) -> list[dict]:
        return []

    def sweep(self, *a, **kw):
        raise NotImplementedError("fake twin: sweep() not modelled; loop over image() instead")
