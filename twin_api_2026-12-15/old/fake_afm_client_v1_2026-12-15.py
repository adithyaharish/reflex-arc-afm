"""
fake_afm_client.py -- an offline stand-in for the organisers' afm_client.py, built on
our simulator (ac_mode_sim v4). 2026-12-15.

WHY
    Our entry scripts must call the twin through afm_client.Twin. That file comes
    from the twin's API page after login, and the twin is shared and slow. This
    fake copies the calls shown in the organisers' problem statement (v7, pages
    4-5), so every script can be written and tested now, offline, and then run on
    the real twin by changing one import:
        from fake_afm_client import Twin   ->   from afm_client import Twin

WHAT IS COPIED FROM THE STATEMENT (names as printed there)
    twin = Twin(url, key="afm_...")
    twin.tune(auto=True)                          # Auto Tune: drive frequency and amplitude
    run = twin.image(mode="AC Mode", points=64, lines=64, scan_rate=1,
                     setpoint_ac=0.5, gain=20, hold=True)
    run.wait(); run.image("Height"); run.image("MaxForce"); run.metrics(); run.download(path)
    for line in run.lines(channels=["Height", "Phase", "MaxForce"]):
        line.data["MaxForce"]["Trace"], line.data["MaxForce"]["Retrace"]
        run.next(scan={"setpoint_ac": sp})        # settings for the next line, then go on
    twin.settings(), twin.set(...), twin.schema(), twin.force_curve(...), twin.sweep(...)
    Units SI (m, N, Hz, V, s). Phase in degrees, above 90 = attractive.
    Per line and per run: error_rms, trace_retrace_rms, phase_mean, attractive_fraction.

WHAT IS GUESSED (check against the real afm_client.py and twin.schema())
    - Setting names other than mode, points, lines, scan_rate, setpoint_ac, gain:
      scan_size, drive_amplitude, drive_frequency, probe, sample (see SCHEMA).
    - Return shapes of tune(), force_curve(), metrics() and line.metrics.
    - Whether scan_rate and scan_size can change between lines (the statement says
      setpoint, gain and drive can change while scanning; it does not list rate).
      Here scan_rate CAN change between lines; set FIXED_RATE = True to forbid it.
    - Hidden instrument values (the "truth" a script must not read): our Ki (1/s) per
      twin gain unit, the amplitude sensitivity (m/V), the proportional gain.
    - Truth and MaxForce are readable here, as in the statement's example (MaxForce).
      Whether a scored script may read Truth is an open organiser question; the entry
      scripts do NOT read Truth.

SIMULATOR LIMITS
    MaxForce/MinForce are per pixel over trace and retrace together (same array in
    both). NormMean and Deflection are not modelled (zeros). A new image keeps the
    sample but draws a new noise seed. Changing scan size or points redraws the
    sample at the new size (same kind and seed), which a real sample would not do.
"""
from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import replace

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "ac_sim_2026-12-14"))
from ac_mode_sim import (ACModeSim, SimConfig, Settings, probe_preset, random_config_v4,  # noqa: E402
                         estimate_f0_Q, drive_ratio, PROBE_PRESETS)

FIXED_RATE = False

# hidden instrument values per probe (ASSUMED; AC240 sensitivity from the statement's
# screenshot "Free amplitude 1 V = 54.5 nm")
_INVOLS = {"AC240": 54.5e-9, "AC160": 30e-9, "AC55": 20e-9}     # m of amplitude per V
_GAIN_SCALE = 40.0       # our Ki (1/s) per twin gain unit (hidden)
_KP = 0.1                # proportional gain, not exposed (hidden)

SCHEMA = {
    "mode": {"unit": "", "choices": ["AC Mode", "Contact"]},
    "scan_size": {"unit": "m", "min": 10e-9, "max": 10e-6},
    "points": {"unit": "", "min": 16, "max": 1024},
    "lines": {"unit": "", "min": 2, "max": 512},
    "scan_rate": {"unit": "Hz", "min": 0.05, "max": 20.0},
    "setpoint_ac": {"unit": "V", "min": 0.0, "max": 10.0},
    "gain": {"unit": "", "min": 0.0, "max": 1000.0},
    "drive_amplitude": {"unit": "V", "min": 0.0, "max": 10.0},
    "drive_frequency": {"unit": "Hz", "min": 1e3, "max": 5e6},
    "probe": {"unit": "", "choices": list(PROBE_PRESETS)},
    "sample": {"unit": "", "choices": ["flat", "sinusoidal", "blazed", "lamellar", "stiff_soft",
                                       "tipcheck", "terraces"]},
}


class Line:
    def __init__(self, index, data, metrics):
        self.index = index
        self.data = data
        self.metrics = metrics


class Run:
    """One image. With hold=True, lines() stops after each line until next() is called."""

    def __init__(self, twin: "Twin", scan: dict, hold: bool):
        self.twin, self.hold = twin, hold
        self.scan = dict(scan)
        self.n_lines = int(scan["lines"])
        self._pending = None
        self._released = True
        self.done = False
        self.store = {k: [] for k in ("Height", "HeightRetrace", "Amplitude", "Phase", "ZSensor",
                                      "Truth", "MaxForce", "MinForce")}
        self.line_metrics = []
        self.sim_time_s = 0.0
        self._gen = None

    # -- lines -----------------------------------------------------------------
    def _scan_one(self, i):
        tw = self.twin
        s = tw._settings_from(self.scan)
        o = tw.sim.scan_line(s)
        A0 = s.A0
        amp_tr = s.setpoint * A0 + o["amp_error_nm"] * 1e-9
        d = {
            "Height": (o["height_trace_nm"] * 1e-9, o["height_retrace_nm"] * 1e-9),
            "ZSensor": (o["height_trace_nm"] * 1e-9, o["height_retrace_nm"] * 1e-9),
            "Amplitude": (amp_tr, amp_tr.copy()),
            "Phase": (o["phase_deg"], o["phase_deg"].copy()),
            "Truth": (o["true_height_nm"] * 1e-9, o["true_height_nm"] * 1e-9),
            "MaxForce": (o["fmax_nN"] * 1e-9, o["fmax_nN"] * 1e-9),
            "MinForce": (o["fmin_nN"] * 1e-9, o["fmin_nN"] * 1e-9),
            "NormMean": (np.zeros_like(amp_tr), np.zeros_like(amp_tr)),
            "Deflection": (np.zeros_like(amp_tr), np.zeros_like(amp_tr)),
        }
        m = {
            "error_rms": float(np.sqrt(np.mean((o["amp_error_nm"] * 1e-9) ** 2))),
            "trace_retrace_rms": float(np.std((o["height_trace_nm"] - o["height_retrace_nm"]) * 1e-9)),
            "phase_mean": float(np.mean(o["phase_deg"])),
            "attractive_fraction": float(np.mean(o["phase_deg"] > 90.0)),
        }
        for k in ("Height", "Amplitude", "Phase", "ZSensor", "Truth", "MaxForce", "MinForce"):
            self.store[k].append(d[k][0])
        self.store["HeightRetrace"].append(d["Height"][1])
        self.line_metrics.append(m)
        self.sim_time_s += 1.0 / float(self.scan["scan_rate"])
        self.twin.sim_time_s += 1.0 / float(self.scan["scan_rate"])
        return d, m

    def lines(self, channels=("Height",)):
        if self._gen is None:
            self._gen = self._iter(list(channels))
        return self._gen

    def _iter(self, channels):
        for i in range(self.n_lines):
            if self.hold and i > 0:
                if not self._released:
                    raise RuntimeError("hold=True: call run.next() after each line")
                if self._pending:
                    self._apply(self._pending)
                self._pending, self._released = None, False
            d, m = self._scan_one(i)
            yield Line(i, {c: {"Trace": d[c][0], "Retrace": d[c][1]} for c in channels}, m)
            if not self.hold:
                self._released = True
        self.done = True

    def _apply(self, scan):
        bad = [k for k in scan if k not in ("setpoint_ac", "gain", "drive_amplitude", "scan_rate")]
        if bad:
            raise ValueError(f"cannot change {bad} during a scan (fake twin)")
        if FIXED_RATE and "scan_rate" in scan:
            raise ValueError("scan_rate cannot change during a scan (FIXED_RATE)")
        self.scan.update(scan)

    def next(self, scan: dict | None = None):
        self._pending = dict(scan or {})
        self._released = True

    def wait(self):
        g = self.lines()
        for _ in g:
            if self.hold:
                self.next()
        return self

    # -- results ---------------------------------------------------------------
    def image(self, channel: str, direction: str = "Trace"):
        k = "HeightRetrace" if (channel == "Height" and direction == "Retrace") else channel
        return np.array(self.store[k])

    def metrics(self) -> dict:
        lm = self.line_metrics
        if not lm:
            return {}
        out = {k: float(np.mean([x[k] for x in lm])) for k in lm[0]}
        out["lines"] = len(lm)
        out["simulated_time_s"] = self.sim_time_s
        return out

    def download(self, path: str):
        """Saves .npz (the real twin gives images.h5)."""
        np.savez_compressed(path if path.endswith(".npz") else path + ".npz",
                            **{k: np.array(v) for k, v in self.store.items() if v})


class Twin:
    """Fake twin. Extra keyword arguments choose the hidden instrument and sample:
    probe ("AC240" default, as on the twin), sample (a SAMPLE_KINDS name), seed."""

    def __init__(self, url: str = "fake://", key: str | None = None, probe: str = "AC240",
                 sample: str = "sinusoidal", seed: int = 0, cfg: SimConfig | None = None):
        self.url, self.seed = url, seed
        self._rng = np.random.default_rng(seed)
        self.sim_time_s = 0.0
        self.calls = 0
        if cfg is None:
            cfg = random_config_v4(np.random.default_rng(seed), probe=probe, sample=sample)
        self.cfg = cfg
        self.probe_name = probe
        self.invols = _INVOLS.get(probe, 30e-9)
        self.state = {"mode": "AC Mode", "scan_size": 1e-6, "points": 256, "lines": 64,
                      "scan_rate": 1.0, "setpoint_ac": 0.8, "gain": 20.0,
                      "drive_amplitude": 0.1, "drive_frequency": cfg.probe.f0,
                      "probe": probe, "sample": cfg.sample}
        self._amp_per_drive = 10.0     # free amplitude (V) per drive (V) near resonance, hidden
        self.sim = None
        self._geom = None
        self._build()

    # -- hidden plumbing -------------------------------------------------------
    def _build(self):
        st = self.state
        geom = (st["scan_size"], int(st["points"]), int(st["lines"]))
        if geom != self._geom:
            n, nl = int(st["points"]), int(st["lines"])
            cfg = replace(self.cfg, size=st["scan_size"], n_px=n, n_lines=nl,
                          size_slow=st["scan_size"] * nl / n)
            self.sim = ACModeSim(cfg, seed=self.seed)
            self._geom = geom

    def _settings_from(self, scan: dict) -> Settings:
        A0 = scan["drive_amplitude"] * self._amp_per_drive * self.invols
        sp = min(max(scan["setpoint_ac"] / (scan["drive_amplitude"] * self._amp_per_drive), 0.0), 1.0)
        return Settings(A0=A0, setpoint=sp, Ki=scan["gain"] * _GAIN_SCALE, Kp=_KP,
                        line_rate=scan["scan_rate"], drive_drop=0.05)

    # -- public API (as in the problem statement) --------------------------------
    def settings(self) -> dict:
        d = dict(self.state)
        d["free_amplitude_V"] = d["drive_amplitude"] * self._amp_per_drive
        return d

    def schema(self) -> dict:
        return json.loads(json.dumps(SCHEMA))

    def set(self, **kw):
        for k, v in kw.items():
            if k not in SCHEMA:
                raise KeyError(f"unknown setting {k!r}")
            self.state[k] = v
        if "probe" in kw:
            p = kw["probe"]
            self.cfg = replace(self.cfg, probe=replace(self.cfg.probe, **PROBE_PRESETS[p]))
            self.invols, self.probe_name, self._geom = _INVOLS[p], p, None
        if "sample" in kw:
            self.cfg = replace(self.cfg, sample=kw["sample"])
            self._geom = None
        self._build()
        return self.settings()

    def tune(self, auto: bool = True, target_amp: float = 1.0, target_percent: float = -5.0) -> dict:
        """Auto Tune: finds the resonance, drives target_percent below it, sets the drive
        so the free amplitude is target_amp (V). Returns the sweep and the fit."""
        self.calls += 1
        p = self.cfg.probe
        f = np.linspace(p.f0 * 0.9, p.f0 * 1.1, 4000)
        _, A, ph = self.sim.sweep(f[0], f[-1], f.size, A_peak=target_amp * self.invols)
        fpk = float(f[int(np.argmax(A))])
        f2, A2, ph2 = self.sim.sweep(fpk * (1 - 3 / p.Q), fpk * (1 + 3 / p.Q), 600,
                                     A_peak=target_amp * self.invols)
        f0, Q = estimate_f0_Q(f2, A2)
        self.state["drive_frequency"] = float(f0 * drive_ratio(replace(p, f0=f0, Q=Q), -target_percent / 100.0))
        self.state["drive_amplitude"] = target_amp / self._amp_per_drive
        return {"f0": float(f0), "Q": float(Q), "drive_frequency": self.state["drive_frequency"],
                "drive_amplitude": self.state["drive_amplitude"], "frequency": f2,
                "amplitude": A2 / self.invols, "phase": ph2}

    def image(self, mode: str = "AC Mode", hold: bool = False, **scan) -> Run:
        if mode != "AC Mode":
            raise NotImplementedError("fake twin: AC Mode only")
        self.calls += 1
        for k, v in scan.items():
            if k not in SCHEMA:
                raise KeyError(f"unknown setting {k!r}")
            self.state[k] = v
        self._build()
        self.sim.rng = np.random.default_rng(int(self._rng.integers(1 << 31)))   # new noise seed
        self.sim.rewind()
        return Run(self, dict(self.state), hold)

    def force_curve(self, mode: str = "AC Mode", force_dist: float = 100e-9, points: int = 400) -> dict:
        """AC-mode curve at the frame centre: amplitude (V) and phase (deg) vs z (m),
        approach then retract, with the current drive."""
        self.calls += 1
        s = self._settings_from(self.state)
        T = self.sim.tables(s)
        row = self.sim.h.shape[0] // 2
        im = int(self.sim.mat[row, self.sim.h.shape[1] // 2])
        zs = np.linspace(T.zc[-1], max(T.zc[0], T.zc[-1] - force_dist), points)

        def walk(z, A):
            As, phs = [], []
            for zc in z:
                iz = min(max(int(round((zc - T.zc[0]) / T.dz)), 0), len(T.zc) - 1)
                r0, r1 = T.roots[im, iz]
                A = r0 if not np.isfinite(r1) or abs(A - r0) <= abs(A - r1) else r1
                As.append(A); phs.append(T.phase(im, T.zc[iz], A))
            return np.array(As), np.array(phs), A
        Aa, pa, Aend = walk(zs, T.A0)
        Ar, pr, _ = walk(zs[::-1], Aend)
        return {"z": zs - zs[-1], "amplitude_approach": Aa / self.invols, "phase_approach": pa,
                "amplitude_retract": Ar[::-1] / self.invols, "phase_retract": pr[::-1]}

    def sweep(self, *a, **kw):
        raise NotImplementedError("fake twin: sweep() not modelled; loop over image() instead")
