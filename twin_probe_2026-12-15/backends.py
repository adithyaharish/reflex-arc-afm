"""
backends.py -- one interface for the organisers' digital twin and for our simulator.

Every probe, fit and match-check script talks to a Backend, so the same code runs
on the twin (TwinBackend, to be filled in after login) and on our simulator
(SimBackend). SimBackend can also play a FAKE TWIN with hidden parameters, which is
how the whole pipeline is tested before we have twin access (selftest.py).

Units at this interface (our units, the language of ac_mode_sim.Settings):
    A0 in m, setpoint as A_sp/A0, line_rate in lines/s, Ki in "native" gain units
    of the backend, Kp passed through. OursUnits(backend, factor) converts our Ki
    (1/s) to native units: Ki_native = Ki_ours / factor. The probe measures factor.

Line outputs (dict, same keys as ac_mode_sim.ACModeSim.scan_line where the twin
can provide them):
    height_trace_nm, height_retrace_nm, amp_error_nm, phase_deg (trace),
    fmax_nN, fmin_nN (per pixel; the 3.1 card says the twin gives min/max force)
observable_metrics() computes line metrics ONLY from these, so twin and simulator
are measured the same way (no true-height metrics).

Server budget: every scan_line counts one line (~4 s on the twin server at 1 Hz,
3.1 card); tune and approach curves count as calls.
"""
from __future__ import annotations
import os as _os; _CODE_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # folder that holds the ac_* folders

import math
import sys
from dataclasses import replace

import numpy as np

sys.path.insert(0, _CODE_ROOT + "/ac_sim_2026-12-14")
from ac_mode_sim import (ACModeSim, SimConfig, Settings, Tables, drive_ratio,  # noqa: E402
                         estimate_f0_Q, ringing_metric)

SERVER_S_PER_LINE = 4.0   # 3.1 card: "a 1 Hz, 256 point linescan takes about 4 seconds"


# ----------------------------------------------------------------------------
# Metrics from observables only
# ----------------------------------------------------------------------------
def observable_metrics(out: dict, s: Settings) -> dict:
    err = np.asarray(out["amp_error_nm"], float)
    ph = np.asarray(out["phase_deg"], float)
    zt, zr = np.asarray(out["height_trace_nm"], float), np.asarray(out["height_retrace_nm"], float)
    fmax = np.asarray(out["fmax_nN"], float)
    rep = ph < 90.0
    gap_nm = s.A0 * 1e9 * (1.0 - s.setpoint)
    return {
        "amp_error_rms_nm": float(np.sqrt(np.mean(err ** 2))),
        "trace_retrace_rms_nm": float(np.std(zt - zr)),
        "max_force_nN": float(fmax.max()),
        "median_force_nN": float(np.median(fmax)),
        "p95_force_nN": float(np.percentile(fmax, 95)),
        "frac_repulsive": float(rep.mean()),
        "regime_flips": int(np.count_nonzero(np.diff(rep.astype(np.int8)))),
        "ringing_nm": ringing_metric(err),
        "detached_px": int(np.count_nonzero(err > 0.5 * gap_nm)),
    }


# ----------------------------------------------------------------------------
# Simulator backend (also the fake twin)
# ----------------------------------------------------------------------------
class SimBackend:
    """Our simulator behind the Backend interface.

    native_gain_scale: Ki_internal (our 1/s) = Ki_native x scale. 1.0 for our own
        simulator; a hidden value when playing a fake twin, so the probe has to
        recover the unit conversion the way it will on the real twin.
    repeat_row: if set, every line re-scans this sample row ("slow scan disable",
        a standard instrument feature; whether the twin allows it is organiser
        question 4). None = advance one row per line, like a normal frame.
    """

    name = "sim"

    def __init__(self, cfg: SimConfig | None = None, seed: int = 0,
                 native_gain_scale: float = 1.0, repeat_row: int | None = None,
                 report_k: bool = True):
        self.sim = ACModeSim(cfg or SimConfig(), seed=seed)
        self.scale = native_gain_scale
        self.repeat_row = repeat_row
        self.report_k = report_k
        self.lines_used = 0
        self.calls = 0

    # -- instrument information --------------------------------------------
    def info(self) -> dict:
        c = self.sim.cfg
        d = {"n_px": c.n_px, "scan_size_m": c.size}
        if self.report_k:       # ASSUMED the twin states its spring constant
            d["k_N_per_m"] = c.probe.k
        return d

    # -- tune ----------------------------------------------------------------
    def tune(self) -> dict:
        """Coarse then fine frequency sweep of the free lever; returns f0, Q and
        the fine sweep. On the twin this is its own auto-tune."""
        self.calls += 1
        f, A, _ = self.sim.sweep(50e3, 600e3, 20000)
        fpk = float(f[int(np.argmax(A))])
        f2, A2, ph2 = self.sim.sweep(fpk * 0.985, fpk * 1.015, 800)
        f0, Q = estimate_f0_Q(f2, A2)
        return {"f0_Hz": float(f0), "Q": float(Q), "f_Hz": f2, "amp_m": A2, "phase_deg": ph2}

    # -- settings conversion -------------------------------------------------
    def _internal(self, s: Settings) -> Settings:
        return replace(s, Ki=s.Ki * self.scale)

    # -- engage / withdraw ---------------------------------------------------
    def engage(self, s: Settings) -> dict:
        self.calls += 1
        if self.repeat_row is not None:
            self.sim.line = self.repeat_row
        return self.sim.engage(self._internal(s))

    def withdraw(self):
        self.sim.rewind()

    # -- one line ------------------------------------------------------------
    def scan_line(self, s: Settings) -> dict:
        if self.repeat_row is not None:
            self.sim.line = self.repeat_row
        out = self.sim.scan_line(self._internal(s))
        self.lines_used += 1
        keep = ("height_trace_nm", "height_retrace_nm", "amp_error_nm", "phase_deg", "fmax_nN", "fmin_nN")
        res = {k: out[k] for k in keep}
        res["obs"] = observable_metrics(res, s)
        res["sim_truth"] = {"true_height_nm": out["true_height_nm"], "metrics": out["metrics"]}
        return res

    # -- AC-mode approach curve (amplitude and phase vs Z) --------------------
    def approach_curve(self, s: Settings, dz_nm: float = 0.1, stop_ratio: float = 0.2) -> dict:
        """Approach from far until A/A0 <= stop_ratio, then retract. The amplitude
        follows its own branch (slow approach), so bistability shows as a jump and
        as hysteresis between approach and retract (Garcia & San Paulo 2000)."""
        self.calls += 1
        s = self._internal(s)
        T = self.sim.tables(s)
        row = self.repeat_row if self.repeat_row is not None else self.sim.line % self.sim.h.shape[0]
        im = int(self.sim.mat[row, 0])
        def walk(zs, A):
            As, phs = [], []
            for zc in zs:
                iz = int(round((zc - T.zc[0]) / T.dz))
                iz = min(max(iz, 0), len(T.zc) - 1)
                r0, r1 = T.roots[im, iz]
                A = r0 if not np.isfinite(r1) or abs(A - r0) <= abs(A - r1) else r1
                As.append(A); phs.append(T.phase(im, T.zc[iz], A))
            return np.array(As), np.array(phs), A
        z_down = np.arange(T.zc[-1], T.zc[0], -dz_nm * 1e-9)
        A_app, ph_app, A_end = walk(z_down, T.A0)
        n = len(A_app)
        hit = np.flatnonzero(A_app <= stop_ratio * T.A0)
        if hit.size:
            n = int(hit[0]) + 1
        z_app = z_down[:n]
        A_app, ph_app = A_app[:n], ph_app[:n]
        A_ret, ph_ret, _ = walk(z_app[::-1], A_app[-1])
        return {"A0_nm": T.A0 * 1e9,
                "z_nm": z_app * 1e9, "amp_app_nm": A_app * 1e9, "phase_app_deg": ph_app,
                "z_ret_nm": z_app[::-1] * 1e9, "amp_ret_nm": A_ret * 1e9, "phase_ret_deg": ph_ret}

    # -- simulator-only helpers (used by fit.py, never on the twin) -----------
    def set_profile(self, h_nm: np.ndarray, material: int = 0):
        """Make every row of the sample this measured height profile (nm)."""
        h = np.asarray(h_nm, float) * 1e-9
        n = self.sim.cfg.n_px
        assert h.size == n, (h.size, n)
        self.sim.h = np.tile(h, (n, 1))
        self.sim.mat = np.full((n, n), material, np.int64)
        self.sim._prev = None


# ----------------------------------------------------------------------------
# Unit wrapper: our Ki (1/s) in, native Ki to the backend
# ----------------------------------------------------------------------------
class OursUnits:
    """Wrap a backend so callers pass Ki in our units (1/s). factor = our Ki per
    native unit, measured by probe.measure_gain_units()."""

    def __init__(self, backend, factor: float):
        self.be, self.factor = backend, factor

    def __getattr__(self, k):
        return getattr(self.be, k)

    def _n(self, s: Settings) -> Settings:
        return replace(s, Ki=s.Ki / self.factor)

    def engage(self, s):
        return self.be.engage(self._n(s))

    def scan_line(self, s):
        out = self.be.scan_line(self._n(s))
        out["obs"] = observable_metrics(out, s)
        return out

    def approach_curve(self, s, **kw):
        return self.be.approach_curve(self._n(s), **kw)


# ----------------------------------------------------------------------------
# The organisers' twin, through afm_client.Twin (or fake_afm_client.Twin offline)
# ----------------------------------------------------------------------------
def connect_twin(url: str | None = None, key: str | None = None):
    """Real twin: the organisers' afm_client.py (copy in ../twin_api_2026-12-15/official/);
    key from the environment variable AFM_TWIN_KEY, never from code."""
    sys.path.insert(0, _CODE_ROOT + "/twin_api_2026-12-15/official")
    from afm_client import Twin                  # organisers' client (requests + numpy)
    key = key or _os.environ.get("AFM_TWIN_KEY")
    if not key:
        raise RuntimeError("set AFM_TWIN_KEY to your twin API key (starts with afm_)")
    return Twin(url or _os.environ.get("AFM_TWIN_URL", "https://smartafm.com"), key=key)


def _pick(d: dict, *names, default=None):
    """First key found in d (also one level down), for return shapes we have not seen."""
    for n in names:
        if isinstance(d, dict) and n in d:
            return d[n]
    for v in (d.values() if isinstance(d, dict) else []):
        if isinstance(v, dict):
            for n in names:
                if n in v:
                    return v[n]
    return default


def _curve(tw, **force) -> dict:
    """An AC force curve as numpy columns (Time, Segment, ZSensor, Deflection, Force,
    Amplitude [m], Phase [deg]), from the real client (a Run) or a plain dict."""
    r = tw.force_curve(**force)
    if hasattr(r, "wait"):
        r.wait()
        r = r.force_curve()
    return {k: np.asarray(v, float) for k, v in r.items()}


class TwinBackend:
    """The twin behind the Backend interface, through the organisers' afm_client.py as
    downloaded from the twin on 2026-12-15 (nested settings {'scan','params','force','tune'};
    image(hold=True, **scan); run.lines(channels); run.next(scan=...); force_curve() -> Run).
    Units: amplitudes come back in METRES; setpoint_ac and drive_amp are in volts.

    One "line" here = one line of a held image. A frame of frame_lines lines is started on
    engage() (or when the previous frame ends); settings for the next line go through
    run.next(scan=...). Our Settings map to the twin as:
        A0 (m)       -> drive_amp (V) = A0 / invols * drive_per_V
        setpoint     -> setpoint_ac (V) = setpoint x A0 / invols
        Ki (native)  -> gain (0..100);   line_rate -> scan_rate;   Kp: not exposed, ignored
    invols = m of amplitude per V of the amplitude signal (free amplitude of an AC force
    curve / tune target); drive_per_V = drive_amp / tune target after tune(auto=True).
    Works the same on fake_afm_client.Twin (v2), which is how it is tested offline.
    """

    name = "twin"
    KEYS = {"drive": "drive_amp", "size": "scan_size", "rate": "scan_rate",
            "sp": "setpoint_ac", "gain": "gain", "points": "points", "lines": "lines"}
    CHANNELS = ["Height", "Amplitude", "Phase", "MaxForce", "MinForce"]

    def __init__(self, twin=None, points: int = 256, frame_lines: int = 64,
                 scan_size: float | None = None, invols: float | None = None, profile: str | None = None):
        self.tw = twin if twin is not None else connect_twin()
        self.points, self.frame_lines, self.scan_size = points, frame_lines, scan_size
        self.invols = invols
        self.drive_per_V = None
        self.repeat_row = None            # no slow-scan disable in the API
        self.run, self._it, self._last = None, None, None
        self.lines_used = 0
        self.calls = 0
        if profile:
            self.tw.set(params={"profile": profile})

    def _group(self, g):
        st = self.tw.settings()
        return st.get(g, {}) if isinstance(st, dict) else {}

    # -- information -------------------------------------------------------------
    def info(self) -> dict:
        sc, pa = self._group("scan"), self._group("params")
        d = {"n_px": int(sc.get("points", self.points)),
             "scan_size_m": float(sc.get("scan_size", self.scan_size or 1e-6)), "raw": self.tw.settings()}
        if "k" in pa:                     # the stated (calibrated) spring constant, as on a real AFM
            d["k_N_per_m"] = float(pa["k"])
        return d

    def describe(self) -> dict:
        """Everything the twin says about its settings (print it)."""
        return {"settings": self.tw.settings(), "schema": self.tw.schema()}

    # -- tune ----------------------------------------------------------------------
    t_percent = 0.0     # 2026-12-15 twin fit: drive at resonance so phase > 90 deg reads attractive
                        # as the twin scores it (twin default -5 gives free phase 71.6 deg); None = keep

    def tune(self) -> dict:
        self.calls += 1
        if self.t_percent is not None:
            self.tw.set(tune={"t_percent": float(self.t_percent)})
        r = self.tw.tune(auto=True) or {}
        st = r.get("settings") or self.tw.settings()
        free_V = float(_pick(st.get("tune", {}), "t_target", default=1.0))
        drive = float(_pick(st.get("scan", {}), "drive_amp", default=np.nan))
        self.drive_per_V = drive / free_V if free_V and np.isfinite(drive) else None
        out = {"f0_Hz": float(_pick(r, "f0", default=np.nan)), "Q": float(_pick(r, "q", "Q", default=np.nan))}
        if self.invols is None:
            self.calibrate_invols()
        for a_, b_ in (("f_Hz", "frequency"), ("amp_m", "amplitude"), ("phase_deg", "phase")):
            if b_ in r:
                out[a_] = np.asarray(r[b_], float) * ((self.invols or 1.0) if a_ == "amp_m" else 1.0)
        return out

    def calibrate_invols(self, force_dist: float = 100e-9) -> float:
        """m of amplitude per V of the amplitude signal: the free amplitude at the start of an
        AC force curve (in m) over the tune target (V). Call after tune(auto=True)."""
        self.calls += 1
        c = _curve(self.tw, force_dist=force_dist)
        A = c["Amplitude"]
        seg = c.get("Segment", np.zeros_like(A))
        A_free = float(np.median(A[seg == 0][: max(5, len(A) // 20)]))
        free_V = float(self._group("tune").get("t_target", 1.0))
        self.invols = A_free / free_V
        return self.invols

    # -- settings -------------------------------------------------------------------
    def _scan(self, s: Settings) -> dict:
        if self.invols is None or self.drive_per_V is None:
            raise RuntimeError("run tune() first")
        A0_V = s.A0 / self.invols
        return {self.KEYS["drive"]: float(np.clip(A0_V * self.drive_per_V, 0.001, 2.0)),
                self.KEYS["sp"]: float(np.clip(s.setpoint * A0_V, 0.01, 5.0)),
                self.KEYS["gain"]: float(np.clip(s.Ki, 0.0, 100.0)),
                self.KEYS["rate"]: float(np.clip(s.line_rate, 0.1, 10.0))}

    # -- engage / withdraw ------------------------------------------------------------
    def engage(self, s: Settings) -> dict:
        self.withdraw()
        self.calls += 1
        sc = self._scan(s)
        sc[self.KEYS["points"]], sc[self.KEYS["lines"]] = self.points, self.frame_lines
        if self.scan_size is not None:
            sc[self.KEYS["size"]] = self.scan_size
        self.run = self.tw.image(hold=True, mode="AC Mode", **sc)
        self._it = iter(self.run.lines(channels=self.CHANNELS))
        self._last = None
        return {"A_over_A0": float("nan")}

    def withdraw(self):
        if self.run is not None:
            try:
                if self.run.status in ("queued", "running"):
                    self.run.stop()
            except Exception:  # noqa: BLE001 -- already ended
                pass
        self.run, self._it, self._last = None, None, None

    # -- one line ----------------------------------------------------------------------
    def scan_line(self, s: Settings) -> dict:
        if self.run is None:
            self.engage(s)
        elif self._last is not None:
            sc = self._scan(s)
            self.run.next(scan={k: v for k, v in sc.items() if self._last.get(k) != v})
        try:
            line = next(self._it)
        except StopIteration:                    # frame ended: start the next one
            self.engage(s)
            line = next(self._it)
        self._last = self._scan(s)
        D = line.data
        tr = lambda c: np.asarray(D[c]["Trace"], float)
        rt = lambda c: np.asarray(D[c]["Retrace"], float)
        res = {"height_trace_nm": tr("Height") * 1e9, "height_retrace_nm": rt("Height") * 1e9,
               "amp_error_nm": (tr("Amplitude") - s.setpoint * s.A0) * 1e9,
               "phase_deg": tr("Phase"),
               "fmax_nN": np.maximum(tr("MaxForce"), rt("MaxForce")) * 1e9,
               "fmin_nN": np.minimum(tr("MinForce"), rt("MinForce")) * 1e9,
               "twin_metrics": getattr(line, "metrics", None)}
        self.lines_used += 1
        res["obs"] = observable_metrics(res, s)
        return res

    # -- AC approach curve -----------------------------------------------------------
    def approach_curve(self, s: Settings, dz_nm: float = 0.1, stop_ratio: float = 0.2) -> dict:
        self.withdraw()
        self.calls += 1
        sc = self._scan(s)
        self.tw.set(scan={k: v for k, v in sc.items() if k != self.KEYS["rate"]})
        c = _curve(self.tw, trig_ratio=max(0.1, stop_ratio))
        z, A, ph = c["ZSensor"], c["Amplitude"], c["Phase"]
        seg = c.get("Segment", np.zeros_like(z))
        ext, ret = seg == 0, seg == 1
        z0 = z[ext].min() if ext.any() else 0.0
        return {"A0_nm": float(A[ext][0] * 1e9) if ext.any() else float("nan"),
                "z_nm": (z[ext] - z0) * 1e9, "amp_app_nm": A[ext] * 1e9, "phase_app_deg": ph[ext],
                "z_ret_nm": (z[ret] - z0) * 1e9, "amp_ret_nm": A[ret] * 1e9, "phase_ret_deg": ph[ret]}
