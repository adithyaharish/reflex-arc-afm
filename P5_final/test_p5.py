"""Offline regression suite. Never calls the API or reads credentials."""
import contextlib
import csv
import io
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import p5_experiment as exp
import p5_solver as s
from p5_force_spectroscopy import main
from p5_io import load_curve, save_curve, write_json, read_json, channels
from synthetic import example, PROBES


class Inference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = s.calibrate(*example(), 25)

    def test_reference_and_blind_matrix(self):
        self.assertAlmostEqual(self.ref["H_J"]/6.4e-20, 1., places=6)
        for probe in PROBES:
            for shape, radius in (("sphere", 50), ("punch", 30)):
                with self.subTest(probe=probe, shape=shape):
                    result = s.solve(*example(shape, radius, probe, phase_bias=17., delta=.01), self.ref)
                    self.assertEqual(result["shape"], shape, result)
                    self.assertLess(abs(result["radius_nm"]/radius-1), .02)

    def test_exact_harmonics(self):
        ct = np.cos(np.linspace(0., 2*np.pi, 4000, endpoint=False))
        for n in (2, 3):
            for d in (.21, .6, 3.):
                numeric = (-2*ct/(d+15*(1+ct))**n).mean()
                closed = np.exp(s.log_unit_force(d, 15, n))
                self.assertAlmostEqual(numeric/closed, 1., places=10)

    def test_reproduce_short_window_problem(self):
        # Review's 3 actual selected points, including the 0.1 degree phase change.
        a = np.array([14.685, 14.62215798, 14.55403144])
        z = np.array([15.35166195, 15.25166195, 15.15166195])
        phase = np.array([101.76278709, 102.98733169, 104.00638447])
        with self.assertRaisesRegex(s.Reject, "insufficient"):
            s.fit_branch(z, a, -3.43*15/120*np.cos(np.deg2rad(phase)))
        for n in [3, 5, 14]:
            result = s.solve(*example(points=n, perturb=.1), self.ref)
            self.assertEqual(result["status"], "uncertain")
            self.assertIsNone(result["radius_nm"])

    def test_competitor_at_distance_bound(self):
        r = s.solve(*example("sphere", 5, "AC55"), self.ref)
        self.assertEqual(r["status"], "uncertain")
        self.assertIn("bound", r["reason"])

    def test_no_calibration_no_radius(self):
        r = s.solve(*example())
        self.assertEqual((r["status"], r["shape"], r["radius_nm"]), ("shape_only", "sphere", None))
        with self.assertRaises(s.Reject):
            s.calibrate(*example("punch", 30), 25)
        self.assertIsNone(s.solve(*example(), {"H_J": .064})["radius_nm"])

    def test_changed_material_remains_conditional(self):
        r = s.solve(*example(H=.064*1.2), self.ref)
        self.assertAlmostEqual(r["radius_nm"], 30., places=5)
        self.assertEqual(r["confidence"], "conditional")

    def test_qc_failures(self):
        for key in ("Amplitude", "Phase", "Segment", "Deflection", "ZSensor"):
            raw, lever = example()
            raw[key][1] = np.nan
            self.assertEqual(s.solve(raw, lever, self.ref)["status"], "uncertain")
        raw, lever = example()
        raw["Phase"][18:] = 98.
        self.assertIn("dissipative", s.solve(raw, lever, self.ref)["reason"])
        raw, lever = example()
        raw["Segment"][20] = 1
        self.assertIn("extend", s.solve(raw, lever, self.ref)["reason"])
        raw, lever = example()
        raw["Amplitude"][:] = 15e-9
        self.assertIn("interaction", s.solve(raw, lever, self.ref)["reason"])

    def test_retract_and_z_orientation(self):
        raw, lever = example()
        raw["ZSensor"] *= -1
        raw = {k: np.r_[x, x[::-1]] for k, x in raw.items()}
        raw["Segment"][len(raw["Phase"])//2:] = 1.
        raw.update(Truth=np.array([123.]), MaxForce=np.array([999.]), tip_radius=32)
        self.assertAlmostEqual(s.solve(raw, lever, self.ref)["radius_nm"], 25., places=5)

    def test_ambiguous_or_unstable(self):
        z, a, c, _ = s.estimate_branch(*example())
        choice, fit, fits, margin = s.compare(z, a, c)
        with patch("p5_solver.compare", return_value=(choice, fit, fits, .03)):
            self.assertIn("close", s.fit_branch(z, a, c)["reason"])
        with patch("p5_solver.compare", side_effect=[
                (choice, fit, fits, margin), ("punch", fit, fits, .9)]):
            self.assertIn("unstable", s.fit_branch(z, a, c)["reason"])
        with patch("p5_solver.least_squares", return_value=SimpleNamespace(success=False)):
            self.assertIn("optimizer", s.solve(*example(), self.ref)["reason"])

    def test_image_combination(self):
        record = dict(tip_radius_m=25e-9, shape="sphere", confidence="high", fake_truth={"tip_radius": 20})
        image = s.image_result(record)
        self.assertEqual(s.combine(image, s.empty("bad"))["confidence"], "image")
        self.assertEqual(s.combine(image, s.solve(*example(), self.ref))["confidence"], "corroborated")
        for different in (example("punch", 25), example("sphere", 50)):
            r = s.combine(image, s.solve(*different, self.ref))
            self.assertEqual(r["status"], "uncertain")
            self.assertIsNone(r["shape"])
        record["confidence"] = "low"
        self.assertEqual(s.image_result(record)["status"], "uncertain")
        self.assertEqual(s.from_height(np.zeros((32, 32)), 1e-9, 1e-9)["status"], "uncertain")

    def test_image_engine(self):
        # Exercise real image code, including finite flatness checks and confidence.
        yy, xx = np.mgrid[:64, :64]
        h = np.maximum(0., 20-((xx%21-10)**2+(yy%21-10)**2)*.6)*1e-9
        img = s.from_height(h, 4e-9, 4e-9, h)
        # This pattern has two incompatible shape estimates. It must not get a radius.
        self.assertEqual(img["status"], "uncertain")
        self.assertEqual(img["route"], "morphology")
        self.assertIsNone(img["radius_nm"])
        json.dumps(img, allow_nan=False)

    def test_csv_roundtrip(self):
        raw, lever = example()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_json(folder/"lever.json", lever)
            with (folder/"data.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["ZSensor (nm)", "Amplitude [m]", "Phase (deg)", "Deflection (m)", "Segment"])
                w.writerows(zip(raw["ZSensor"]*1e9, raw["Amplitude"], raw["Phase"],
                                raw["Deflection"], raw["Segment"]))
            measured, constants = load_curve(folder/"data.csv", folder/"lever.json")
            self.assertAlmostEqual(s.solve(measured, constants, self.ref)["radius_nm"], 25., places=5)
        with self.assertRaises(s.Reject):
            channels(dict(raw, **{"ZSensor (m)": raw["ZSensor"]}))

    def test_cli_workflow(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            p = Path(tmp)
            save_curve(p/"test.npz", *example())
            ref, out = str(p/"ref.json"), str(p/"result.json")
            self.assertEqual(main(["calibrate", "--curve", str(p/"test.npz"), "--radius-nm", "25", "--out", ref]), 0)
            self.assertEqual(main(["estimate", "--curve", str(p/"test.npz"), "--calibration", ref, "--out", out]), 0)
            self.assertEqual(read_json(out)["status"], "estimated")
            save_curve(p/"short.npz", *example(points=3))
            self.assertEqual(main(["estimate", "--curve", str(p/"short.npz"), "--out", str(p/"uncertain.json")]), 2)
            write_json(p/"image.json", dict(confidence="high", shape="punch", tip_radius_m=30e-9))
            self.assertEqual(main(["estimate", "--curve", str(p/"short.npz"), "--image-result",
                                   str(p/"image.json"), "--out", str(p/"fallback.json")]), 0)
            self.assertEqual(read_json(p/"fallback.json")["shape"], "punch")


class FakeRun:
    id = "offline-fixture"

    def __init__(self, data, status="finished", tracking=.8):
        self.data, self.status, self.tracking = data, status, tracking

    def state(self):
        return {"status": self.status}

    def force_curve(self):
        return self.data

    def image(self, channel, direction):
        return np.full((96, 96), self.tracking*15e-9 if channel == "Amplitude" else 0.)


class FakeTwin:
    def __init__(self):
        self.cfg = dict(params=dict(probe="AC160", k=26., tip_shape="sphere", tip_radius=7e-9,
                        profile="flat", roughness_rms=1e-9, half_angle=25.),
                        scan={"gain": 23.}, force={"dwell": .01}, tune={"t_target": .5, "t_percent": -5.})
        self.busy = []
        self.changes = []
        self.curves = []
        self.fail_list = False
        self.tracking = .8

    def runs(self):
        if self.fail_list:
            raise OSError("offline")
        return self.busy

    def settings(self):
        return {g: dict(group) for g, group in self.cfg.items()}

    def set(self, **kwargs):
        self.changes.append(kwargs)
        for group, fields in kwargs.items():
            self.cfg[group].update(fields)
        self.cfg["params"]["k"] = PROBES[self.cfg["params"]["probe"]][0]

    def tune(self, auto):
        _, q, f0, _ = PROBES[self.cfg["params"]["probe"]]
        return {"q": q, "f0": f0, "drive_frequency": f0}

    def force_curve(self, **kwargs):
        self.curves.append(kwargs)
        p = self.cfg["params"]
        return FakeRun(example(p["tip_shape"], p["tip_radius"]*1e9, p["probe"])[0])

    def image(self, **kwargs):
        return FakeRun(None, tracking=self.tracking)


class Sessions(unittest.TestCase):
    def setUp(self):
        self.twin = FakeTwin()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.args = SimpleNamespace(out=str(self.root/"run"), plan="quick", live=True,
                                    dedicated_account=True, max_wait_min=0, images=False)

    def test_busy_or_unknown_never_writes(self):
        for status in ("running", "queued", "unrecognized", None):
            self.twin.busy = [{"status": status}]
            with self.assertRaises(RuntimeError):
                exp.Guard(self.twin).change(self.twin.set, params={"probe": "AC240"})
        self.twin.fail_list = True
        with self.assertRaises(RuntimeError):
            exp.Guard(self.twin).change(self.twin.set, params={"probe": "AC240"})
        self.assertEqual(self.twin.changes, [])

    def test_restore_deferred(self):
        for status in ("busy", "network", "different"):
            twin = FakeTwin()
            g = exp.Guard(twin)
            before = g.snapshot()
            g.expected = before
            g.change(twin.set, params={"probe": "AC240"})
            if status == "busy":
                twin.busy = [{"status": "running"}]
            elif status == "network":
                twin.fail_list = True
            else:
                twin.cfg["scan"]["gain"] = 50.
            with self.assertRaises(RuntimeError):
                g.restore(before)
            self.assertEqual(len(twin.changes), 1)

    def test_restore_ignored_setting_detected(self):
        g = exp.Guard(self.twin)
        before = g.snapshot()
        g.expected = before
        g.change(self.twin.set, scan={"gain": 45.})
        with patch.object(self.twin, "set", return_value={}):
            with self.assertRaises(RuntimeError):
                g.restore(before)

    def test_observe_with_no_settings_access(self):
        self.args.lever = str(self.root/"lever.json")
        write_json(self.args.lever, example()[1])
        with patch.object(self.twin, "settings", side_effect=AssertionError):
            exp.observe(self.twin, self.args)
        self.assertEqual(self.twin.changes, [])
        self.assertEqual(self.twin.curves, [{}])
        self.assertTrue((self.root/"run"/"raw.npz").exists())

    def test_failed_acquisition_not_used(self):
        with patch.object(self.twin, "force_curve", return_value=FakeRun(None, status="failed")):
            with self.assertRaisesRegex(RuntimeError, "failed"):
                exp.collect(exp.Guard(self.twin), self.root/"run", example()[1])

    def test_measured_amplitude(self):
        self.twin.tracking = .4
        answer = exp.measured_image(exp.Guard(self.twin), self.root, .275, 15.)
        self.assertIn("tracking", answer["reason"])

    def test_blind_counts_and_restore(self):
        before = self.twin.settings()
        with contextlib.redirect_stdout(io.StringIO()):
            rc = exp.run_validation(self.twin, self.args)
        self.assertIn(rc, [0, 2])
        self.assertTrue(exp.same(self.twin.settings(), before))
        summary = read_json(self.root/"run"/"summary.json")
        self.assertEqual(summary["status"], "verified")
        self.assertEqual(summary["planned"], 4)
        self.assertEqual(summary["estimated"]+summary["unavailable"], 4)
        self.assertGreaterEqual(summary["correct_shape"], 3)
        self.assertEqual(len(exp.FULL), 18)
        self.assertEqual({c.probe for c in exp.FULL}, set(PROBES))

    def test_reference_failure_stays_visible(self):
        with patch.object(self.twin, "force_curve", return_value=FakeRun(example(points=3)[0])):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(exp.run_validation(self.twin, self.args), 1)
        summary = read_json(self.root/"run"/"summary.json")
        self.assertEqual((summary["estimated"], summary["planned"]), (0, 4))
        self.assertIn("reference", summary["error"])
        self.assertTrue((self.root/"run"/"trial_00"/"curve.npz").exists())
        self.assertFalse((self.root/"run"/"reference.json").exists())

    def test_initial_failure_counted(self):
        self.twin.fail_list = True
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(exp.run_validation(self.twin, self.args), 1)
        summary = read_json(self.root/"run"/"summary.json")
        self.assertEqual(summary["unavailable"], 4)
        self.assertEqual(self.twin.changes, [])


if __name__ == "__main__":
    unittest.main()
