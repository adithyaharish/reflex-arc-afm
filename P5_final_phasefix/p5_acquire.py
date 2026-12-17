"""Acquisition shared by the blind entry and the development operator."""

import math
import time

import numpy as np

from p5_io import write_json
from p5_solver import Reject, empty, from_height

SUCCESS = {"done", "finished", "complete", "completed", "success", "succeeded"}
TERMINAL = SUCCESS | {"failed", "error", "cancelled", "canceled", "stopped", "aborted"}
BUSY = {"running", "queued", "pending", "paused", "held", "stopping"}

SCAN_CONTROLS = (
    "mode",
    "scan_size",
    "aspect",
    "points",
    "lines",
    "scan_rate",
    "scan_angle",
    "phase_offset",
    "setpoint_ac",
    "gain",
    "drive_amp",
    "drive_freq",
    "frame",
)


def same(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (float, int)) and isinstance(b, (float, int)):
        return math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-20)
    return a == b


class Acquisition:
    """Run one requested measurement at a time. No settings writes or cleanup."""

    def __init__(self, twin):
        self.twin = twin
        self.blocked = False

    def block(self, message):
        self.blocked = True
        raise RuntimeError(message)

    def idle(self, minutes=0.0):
        if self.blocked:
            raise RuntimeError("session blocked, no further writes")
        if not math.isfinite(minutes) or minutes < 0:
            self.block("invalid idle wait")
        end = time.monotonic() + minutes * 60
        while True:
            try:
                runs = self.twin.runs()
                if not isinstance(runs, list):
                    raise TypeError
                statuses = [str(r["status"]).lower() for r in runs]
            except Exception:  # noqa: BLE001  Unknown client errors must block further writes.
                self.block("cannot verify run status")
            if any(s not in TERMINAL | BUSY for s in statuses):
                self.block("unknown run status")
            if not any(s in BUSY for s in statuses):
                return
            if time.monotonic() >= end:
                self.block("account is busy")
            time.sleep(min(3.0, max(0.0, end - time.monotonic())))

    def before(self):
        self.idle()

    def after(self, method, kwargs):
        """Development runs can add restoration checks here."""

    def acquire(self, method, folder, **kwargs):
        self.before()
        try:
            run = method(**kwargs)
            write_json(folder / "run.json", {"id": run.id})
            end = time.monotonic() + 3900
            while True:
                status = str(run.state()["status"]).lower()
                if status in TERMINAL:
                    break
                if status not in BUSY or time.monotonic() >= end:
                    self.block("run terminal status not confirmed")
                time.sleep(2.0)
        except BaseException:
            self.blocked = True
            raise
        self.after(method, kwargs)
        if status not in SUCCESS:
            raise RuntimeError("acquisition ended with status " + status)
        return run


def save_frame(run, folder, dx, dy, include_ac):
    """Save measured channels from one completed run, in both directions."""
    fields = [("Height", "height_m", "retrace_m")]
    if include_ac:
        fields.extend(
            [
                ("Amplitude", "amplitude_m", "retrace_amplitude_m"),
                ("Phase", "phase_deg", "retrace_phase_deg"),
            ]
        )
    arrays = {}
    for channel, forward, reverse in fields:
        arrays[forward] = np.asarray(run.image(channel, "Trace"), float)
        arrays[reverse] = np.asarray(run.image(channel, "Retrace"), float)
    np.savez_compressed(folder / "height.npz", **arrays, dx_m=dx, dy_m=dy)
    return arrays


def read_scan(twin):
    scan = twin.settings()["scan"]
    if scan.get("mode") != "AC Mode":
        raise Reject("current scan must be AC Mode")
    return {k: scan[k] for k in SCAN_CONTROLS if k in scan}


def assigned_image(guard, out, include_ac=False):
    """Return a height estimate and the verified controls, or None to block more runs."""
    before = read_scan(guard.twin)
    points, lines = int(before["points"]), int(before["lines"])
    w = float(before["scan_size"])
    left, right = map(float, str(before["aspect"]).split(":"))
    if (
        not np.isfinite([left, right, w]).all()
        or min(left, right, w) <= 0
        or not 16 <= points <= 1024
        or not 16 <= lines <= 512
    ):
        raise Reject("unsupported frame or missing scan geometry")
    dx, dy = w / points, w * right / left / lines
    folder = out / "image"
    folder.mkdir()
    write_json(folder / "scan.json", before)
    run = guard.acquire(guard.twin.image, folder, hold=False)
    arrays = save_frame(run, folder, dx, dy, include_ac)
    ht, hr = arrays["height_m"], arrays["retrace_m"]
    if any(a.shape != (lines, points) or not np.isfinite(a).all() for a in arrays.values()):
        return empty("incomplete frame, no additional acquisition"), None
    if not same(before, read_scan(guard.twin)):
        return empty("scan settings changed during imaging"), None
    image = from_height(ht, dx, dy, hr)
    write_json(folder / "estimate.json", image)
    return image, before
