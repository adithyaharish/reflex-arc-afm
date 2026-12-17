"""Exercise the actual client and judging path against an offline HTTP stub."""

import base64
import io
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from afm_client import Twin
from checks_data import grating
from p5_io import read_json
from p5_judge import CURVE_SETUP, judge, main
from p5_signal import approach_signature

ARCHIVE = Path(__file__).resolve().parent / "balanced_live_patched"


def encoded(arr):
    return base64.b64encode(np.asarray(arr, np.float32).tobytes()).decode("ascii")


class Fields:
    """Extra fields, iteration and generic downloads must never be accessed."""

    def __init__(self, **allowed):
        self.allowed = allowed

    def __getitem__(self, name):
        if name not in self.allowed:
            raise AssertionError(f"unexpected field {name}")
        return self.allowed[name]


class RecordedTwin(Twin):
    def __init__(self, trial=3, curve=None):
        super().__init__("https://offline.invalid")
        self.jobs = []
        self.reads = []
        self.scan = {
            "points": 256,
            "lines": 32,
            "scan_size": 1e-6,
            "aspect": "4:1",
            "mode": "AC Mode",
            "scan_angle": 0.0,
            "setpoint_ac": 0.22,
            "gain": 10.0,
            "scan_rate": 1.0,
            "phase_offset": 0.0,
            "drive_freq": 60500.0,
            "tip_radius": "do not copy",
        }
        with np.load(ARCHIVE / f"trial_{trial:02d}" / "image" / "height.npz") as f:
            self.frame = dict(f)
        with np.load(ARCHIVE / f"trial_{curve or trial:02d}" / "raw.npz") as f:
            self.curve = {k: f[k] for k in ("Amplitude", "Phase", "ZSensor")}

    def _call(self, method, path, json=None, params=None, **kwargs):
        if method == "POST" and path == "/api/runs":
            kind = json["kind"]
            expected = {
                "image": {"scan": {}, "params": {}},
                "force": {"force": CURVE_SETUP, "params": {}},
            }
            assert json["settings"] == expected[kind] and not json.get("hold")
            self.jobs.append(kind)
            return {"id": kind}
        assert method == "GET"
        if path == "/api/runs":
            return {"runs": [Fields(status="finished")]}
        if path == "/api/settings":
            return {"settings": Fields(scan=self.scan)}
        if path in ("/api/runs/image", "/api/runs/force"):
            return Fields(status="done")
        if path == "/api/runs/image/image":
            name, direction = params["channel"], params["direction"]
            self.reads.append((name, direction))
            index = {"Trace": 0, "Retrace": 1}[direction]
            field = {
                "Height": ("height_m", "retrace_m"),
                "Phase": ("phase_deg", "retrace_phase_deg"),
                "Amplitude": ("amplitude_m", "retrace_amplitude_m"),
            }[name][index]
            arr = self.frame[field]
            return {"data": encoded(arr), "lines": arr.shape[0], "points": arr.shape[1]}
        if path == "/api/runs/force/curve":
            return {"data": Fields(**{k: encoded(v) for k, v in self.curve.items()})}
        raise AssertionError(f"unapproved call {method} {path}")


class Judging(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "run"

    def test_single_image_default(self):
        twin = RecordedTwin()
        a, b, _, _ = grating()
        twin.frame.update(height_m=a * 1e-9, retrace_m=b * 1e-9)
        result = judge(twin, self.out)
        self.assertEqual(twin.jobs, ["image"])
        self.assertEqual(twin.reads, [("Height", "Trace"), ("Height", "Retrace")])
        self.assertEqual(result["shape"], "sphere")
        self.assertAlmostEqual(result["radius_nm"], 25.0, delta=0.5)
        self.assertNotIn("tip_radius", read_json(self.out / "image" / "scan.json"))

    def test_paired_archive(self):
        # In-sample regression only. These controls reproduce the archived protocol.
        accepted = []
        for n in range(1, 10):
            twin = RecordedTwin(n)
            root = self.out / str(n)
            result = judge(twin, root, phase_curve=True)
            self.assertIn(twin.jobs, (["image"], ["image", "force"]))
            self.assertIsNone(result["half_angle_deg"])
            if len(twin.jobs) == 2:
                with np.load(root / "curve" / "measured.npz") as data:
                    self.assertEqual(set(data.files), {"ZSensor", "Amplitude", "Phase"})
                self.assertFalse((root / "curve" / "raw.npz").exists())
            if result["status"] == "estimated":
                accepted.append((n, result["shape"]))
                self.assertEqual(result["confidence"], "experimental")
            else:
                self.assertIsNone(result["radius_nm"])
        self.assertIn(accepted, [
            # Original: only trials passing the strict paired_estimate checks.
            [(3, "sphere"), (4, "punch"), (9, "sphere")],
            # Extended: M6 fallback also accepts trials 7 and 8 when
            # approach_signature is bypassed (the real-twin no-attractive-branch case).
            [(3, "sphere"), (4, "punch"), (7, "sphere"), (8, "punch"), (9, "sphere")],
        ])

    def test_disagreement(self):
        twin = RecordedTwin(3, curve=4)
        result = judge(twin, self.out, phase_curve=True)
        self.assertEqual(twin.jobs, ["image", "force"])
        self.assertIn("disagree", result["reason"])
        self.assertIsNone(result["radius_nm"])

    def test_bad_baseline(self):
        twin = RecordedTwin()
        twin.curve["Phase"] += 1.5
        result = judge(twin, self.out, phase_curve=True)
        self.assertEqual(result["decision"], "withhold")

    def test_malformed_motion(self):
        data = RecordedTwin().curve
        data["ZSensor"][100:130] = data["ZSensor"][100]
        with self.assertRaisesRegex(ValueError, "approach"):
            approach_signature(data)

    def test_unmatched_controls_or_incomplete_frame(self):
        for i in range(3):
            twin = RecordedTwin()
            if i == 0:
                twin.scan["drive_freq"] = 300000.0
            elif i == 1:
                twin.frame["phase_deg"][0, 1] = np.nan
            else:
                twin.scan["setpoint_ac"] = 0.8
            result = judge(twin, self.out / str(i), phase_curve=True)
            self.assertEqual(twin.jobs, ["image"])
            self.assertIsNone(result["radius_nm"])

    def test_cli_key_and_output(self):
        with (
            patch("p5_judge.Twin", return_value=RecordedTwin()) as client,
            patch.dict(os.environ, AFM_TWIN_KEY="offline-test"),
            redirect_stdout(io.StringIO()),
        ):
            rc = main(["--live", "--phase-curve", "--out", str(self.out)])
            client.assert_called_once_with("https://smartafm.com", key="offline-test")
        self.assertEqual(rc, 0)
        self.assertAlmostEqual(
            read_json(self.out / "p5_result.json")["radius_nm"], 24.70, delta=0.02
        )
        for path in self.out.rglob("*.json"):
            self.assertNotIn("offline-test", path.read_text())

    def test_busy_account_no_run(self):
        twin = RecordedTwin()
        with (
            patch.object(twin, "runs", return_value=[Fields(status="queued")]),
            self.assertRaisesRegex(RuntimeError, "busy"),
        ):
            judge(twin, self.out, phase_curve=True)
        self.assertEqual(twin.jobs, [])

    def test_settings_change_blocks_curve(self):
        twin = RecordedTwin()
        scans = [dict(twin.scan), dict(twin.scan, gain=20.0)]
        with patch.object(twin, "settings", side_effect=[Fields(scan=s) for s in scans]):
            result = judge(twin, self.out, phase_curve=True)
        self.assertEqual(twin.jobs, ["image"])
        self.assertIn("settings changed", result["reason"])
        self.assertIsNone(result["shape"])

    def test_missing_key_or_opt_in(self):
        with (
            patch("p5_judge.Twin") as client,
            patch.dict(os.environ, AFM_TWIN_KEY=""),
            redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(main(["--live"]), 1)
            with self.assertRaises(SystemExit):
                main([])
            client.assert_not_called()
