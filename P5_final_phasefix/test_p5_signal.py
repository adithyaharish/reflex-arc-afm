"""Offline regressions for measured phase and development workflows."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from p5_experiment import run_validation, scan_assigned
from p5_io import read_json
from p5_pilot import pilot
from p5_signal import analyze, curve_signature, flank, image_file, response, signature
from p5_solver import solve
from synthetic import example
from test_p5 import FakeRun, FakeTwin

ROOT = Path(__file__).resolve().parent
BAL = ROOT / "balanced_live_patched"


def trial(n):
    return BAL / f"trial_{n:02d}" / "image" / "height.npz"


class PilotTwin(FakeTwin):
    def __init__(self):
        super().__init__()
        self.cfg["params"].update(
            orientation=0.0, pitch=200e-9, depth=40e-9, sidewall=85.0, duty=0.5
        )
        self.images = 0

    def tune(self, auto):
        with np.load(BAL / "trial_00" / "tune.npz", allow_pickle=False) as tune:
            return dict(tune)

    def force_curve(self, **kw):
        raise AssertionError("image-only pilot requested a curve")

    def image(self, **kw):
        self.images += 1

        def read(channel, direction):
            k = {"Height": "height_m", "Amplitude": "amplitude_m", "Phase": "phase_deg"}[channel]
            if direction == "Retrace":
                k = "retrace_m" if k == "height_m" else "retrace_" + k
            with np.load(trial(3)) as s:
                return s[k]

        return SimpleNamespace(id="mock", state=lambda: {"status": "finished"}, image=read)


class Signal(unittest.TestCase):
    def setUp(self):
        self.cal = read_json(ROOT / "calibration.json")["image"]
        self.args = {
            "probe": "AC240",
            "free_nm": 15.0,
            "sp": 0.80,
            "free_phase_deg": 90.0,
            "phase_offset_deg": 0.0,
        }
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "out"

    def test_reference(self):
        with np.load(BAL / "trial_00" / "raw.npz") as data:
            raw = dict(data)
        r = solve(raw, read_json(BAL / "trial_00" / "lever.json"))
        self.assertEqual(r["diagnostics"]["npts"], 97)
        self.assertGreater(r["diagnostics"]["c_min_nN"], 0)
        self.assertAlmostEqual(r["diagnostics"]["quadrature_ratio_p90"], 0.58968, places=4)
        self.assertEqual(r["status"], "uncertain")

    def test_on_resonance(self):
        c, s = response(110, 0.8)
        self.assertTrue(c > 0 and s > 0)

    def test_sensor_range(self):
        for kw in [
            {"probe": "AC160"},
            {"sp": 0.6},
            {"free_phase_deg": 76},
            {"free_nm": 10},
            {"phase_offset_deg": 1.0},
        ]:
            with self.assertRaises(ValueError):
                analyze(trial(3), self.cal, **{**self.args, **kw})

    def test_inputs_only(self):
        expected = analyze(trial(3), self.cal, **self.args)
        self.assertEqual(expected["shape"], "sphere")
        self.assertIsNone(expected["half_angle_deg"])
        with np.load(trial(3)) as orig:
            np.savez(
                str(self.out),
                **dict(orig),
                Truth=np.array([np.nan]),
                MaxForce=np.array([0]),
                tip_radius=3e-9,
                tip_shape="punch",
                half_angle=12,
            )
        self.assertEqual(expected, analyze(str(self.out) + ".npz", self.cal, **self.args))

    def test_outlier_and_plateau(self):
        self.assertEqual(analyze(trial(6), self.cal, **self.args)["status"], "withhold")
        self.assertIsNone(
            flank(np.zeros((32, 256)), np.zeros((32, 256)), 4.0, 8.0)["candidate_deg"]
        )

    def test_mismatched_pitch(self):
        shifted = dict(self.cal, pitch_nm=250.0)
        answer = analyze(trial(3), shifted, **self.args)
        self.assertEqual(answer["status"], "withhold")
        self.assertIn("trace period outside calibration", answer["warnings"])
        self.assertIn("retrace period outside calibration", answer["warnings"])

    def test_unsuitable_data(self):
        h, b, _, _, a, ar, p, pr = image_file(trial(1))
        for bad in [a * 0, a * 2, a * np.nan, a[:1]]:
            with self.assertRaises(ValueError):
                signature(h, b, bad, ar, p, pr)
        with self.assertRaises(ValueError):
            curve_signature(np.arange(80)[::-1], np.ones(80) * 15, np.ones(80) * 90)

    def test_reference_continuation(self):
        twin = FakeTwin()
        old = twin.settings()
        args = SimpleNamespace(
            out=self.out,
            plan="quick",
            live=True,
            dedicated_account=True,
            max_wait_min=0,
            images=True,
            continue_images=True,
        )
        with patch.object(twin, "force_curve", return_value=FakeRun(example(points=3)[0])):
            self.assertEqual(run_validation(twin, args), 2)
        self.assertEqual(twin.settings(), old)
        self.assertTrue((self.out / "trial_00" / "reference_failure.json").is_file())
        self.assertTrue((self.out / "trial_04" / "image" / "height.npz").is_file())
        self.assertFalse((self.out / "reference.json").exists())

    def test_save_extra_channels(self):
        t = PilotTwin()
        t.cfg["scan"].update(mode="AC Mode", points=256, lines=32, scan_size=1e-6, aspect="4:1")
        args = SimpleNamespace(
            out=self.out, live=True, max_wait_min=0, allow_curve=False, save_ac=True
        )
        scan_assigned(t, args)
        self.assertEqual(t.images, 1)
        self.assertTrue(
            np.allclose(image_file(self.out / "image" / "height.npz")[6], image_file(trial(3))[6])
        )

    def test_opt_in(self):
        t = PilotTwin()
        with self.assertRaises(ValueError):
            pilot(t, SimpleNamespace(live=False))
        self.assertEqual(t.changes, [])

    def test_mock_panel(self):
        t = PilotTwin()
        old = t.settings()
        args = SimpleNamespace(
            out=self.out, live=True, dedicated_account=True, change_tip_and_sample=True
        )
        self.assertEqual(
            pilot(t, args), 2
        )  # same frame for all tips, intentionally fails the pilot
        self.assertEqual(t.images, 8)
        self.assertEqual(t.settings(), old)
        self.assertEqual(read_json(self.out / "restoration.json")["state"], "verified")
        self.assertEqual(read_json(self.out / "summary.json")["test_count"], 6)
