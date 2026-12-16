"""
twin_common.py -- small helpers shared by the problem scripts (run_p*.py). numpy only.
Written for the organisers' afm_client.py as downloaded from the twin on 2026-12-15
(nested settings: twin.settings()['scan' | 'params' | 'force' | 'tune']; twin.set(scan=,
params=, force=, tune=); amplitudes in metres, setpoint_ac and drive in volts).

    twin = connect(fake=False)                    # key from the environment variable AFM_TWIN_KEY
    nm_per_V = amplitude_sensitivity(twin)        # from an AC force curve (Amplitude is in m)
    free_V = set_free_amplitude(twin, 15e-9, nm_per_V)   # re-tunes for a 15 nm free amplitude
"""
from __future__ import annotations

import os
import sys

import numpy as np

_TC_HERE = os.path.dirname(os.path.abspath(__file__))
GAIN_RANGE = (0.0, 100.0)            # the twin's integral gain range (read 2026-12-15)
# Measured on the twin 2026-12-15 (flat sample, 16.35 nm free amplitude, setpoint 80 %, 128 points):
# the feedback starts ringing at gain ~45 (AC240; 2 Hz and 8 Hz alike) and ~50 (AC160, 2 Hz); the
# lowest feedback error was at gain 40 (2 Hz) and 30 (8 Hz). The twin's default gain is 30.
TWIN_CRITICAL_GAIN = {"AC240": 45.0, "AC160": 50.0}
TWIN_START_GAIN = 30.0
KI_PER_TWIN_GAIN = 1000.0            # our simulator's Ki (1/s) per twin gain unit (AC240 match)
SETPOINT_RANGE = (0.01, 5.0)         # V
SCAN_RATE_RANGE = (0.1, 10.0)        # Hz
TUNE_TARGET_RANGE = (0.05, 5.0)      # V
DRIVE_T_PERCENT = 0.0                 # 2026-12-15 twin fit: tune at resonance (twin default -5); phase > 90
                                      # then reads attractive as the twin scores it. None = keep the twin's


def connect(fake: bool = False, seed: int = 0, **fake_kw):
    """The twin (afm_client.Twin; key from AFM_TWIN_KEY) or our offline fake."""
    if fake:
        sys.path.insert(0, os.path.join(_TC_HERE, "..", "twin_api_2026-12-15"))
        from fake_afm_client import Twin
        if not hasattr(Twin, "truth"):       # single-file build: only the official client is inside
            sys.exit("--fake needs the folder version (twin_api_2026-12-15/fake_afm_client.py)")
        return Twin(seed=seed, **fake_kw)
    sys.path.insert(0, os.path.join(_TC_HERE, "..", "twin_api_2026-12-15", "official"))
    from afm_client import Twin
    key = os.environ.get("AFM_TWIN_KEY")
    if not key:
        sys.exit("set AFM_TWIN_KEY (your twin API key) in the environment")
    return Twin(os.environ.get("AFM_TWIN_URL", "https://smartafm.com"), key=key)


def group(twin, name: str) -> dict:
    """One group of the present settings ('scan', 'params', 'force', 'tune')."""
    st = twin.settings()
    return dict(st.get(name, {})) if isinstance(st, dict) else {}


def _col(d: dict, *names):
    for n in names:
        for k in d:
            if k.lower().startswith(n.lower()):
                return np.asarray(d[k], float)
    raise KeyError(f"none of {names} in {list(d)}")


def amplitude_sensitivity(twin, force_dist: float = 1e-7) -> float | None:
    """m of free amplitude per V of the amplitude signal: free amplitude (m, start of an AC force
    curve, far from the sample) / free amplitude (V, tune target). Tunes first (auto), so the
    drive gives exactly the tune target. None if not usable."""
    try:
        if DRIVE_T_PERCENT is not None:
            twin.set(tune={"t_percent": DRIVE_T_PERCENT})
        twin.tune(auto=True)
        run = twin.force_curve(force_dist=force_dist)
        run.wait()
        c = run.force_curve()
        A = _col(c, "Amplitude")
        seg = _col(c, "Segment") if any(k.lower().startswith("segment") for k in c) else np.zeros_like(A)
        A_free_m = float(np.median(A[seg == 0][: max(5, len(A) // 20)]))
        free_V = float(group(twin, "tune").get("t_target", 1.0))
        return A_free_m / free_V if free_V > 0 and A_free_m > 0 else None
    except Exception:  # noqa: BLE001 -- unknown return shape: caller falls back
        return None


def set_free_amplitude(twin, target_m: float, m_per_V: float | None) -> float:
    """Re-tune so the free amplitude is target_m. Returns the free amplitude in V (the unit of
    setpoint_ac). Without a sensitivity, keeps the present tune target."""
    tune = group(twin, "tune")
    free_V = float(tune.get("t_target", 1.0))
    if m_per_V:
        free_V = float(np.clip(target_m / m_per_V, *TUNE_TARGET_RANGE))
        twin.set(tune={"t_target": free_V})
    if DRIVE_T_PERCENT is not None:
        twin.set(tune={"t_percent": DRIVE_T_PERCENT})
    twin.tune(auto=True)
    return free_V


def choose_profile(twin, name: str) -> tuple[str | None, str]:
    """Select a sample profile by its twin name ('TipCheck', 'flat', ...). Returns (name, note).
    name 'keep' (or empty) leaves the sample that is already selected (the judges' choice)."""
    if not name or str(name).lower() == "keep":
        try:
            return group(twin, "params").get("profile"), "kept the selected sample"
        except Exception as e:  # noqa: BLE001
            return None, f"kept the selected sample (could not read its name: {e})"
    try:
        twin.set(params={"profile": name})
        return name, "ok"
    except Exception as e:  # noqa: BLE001
        return None, f"could not select {name!r} ({e}); using the present sample"
