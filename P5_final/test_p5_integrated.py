"""End-to-end regressions for the integrated operator. No network, keys or server."""
import contextlib
import io
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from checks_data import grating, grains
from p5_solver import calibrate, combine, from_height, solve
from p5_force_spectroscopy import main
from p5_experiment import PLANS, scan_assigned
from p5_io import write_json, load_height
from synthetic import example


def infer(**kw):
    a,b,x,y = grating(**kw)
    return from_height(a*1e-9, x*1e-9, y*1e-9, b*1e-9)


class Frame:
    id = "local-image"
    def __init__(self, pair):
        self.pair = pair
    def state(self):
        return {"status":"finished"}
    def image(self, channel, direction):
        assert channel == "Height"
        return self.pair[direction=="Retrace"]*1e-9


class BlindInstrument:
    def __init__(self, pair):
        self.pair = pair
        self.calls = []
    def runs(self):
        return []
    def settings(self):
        return {"scan":{"points":256,"lines":32,"scan_size":1e-6,"aspect":"4:1","mode":"AC Mode"}}
    def image(self, **kwargs):
        assert kwargs == {"hold":False}
        self.calls.append("image")
        return Frame(self.pair)
    def force_curve(self, **kwargs):
        assert not kwargs
        self.calls.append("curve")
        return SimpleNamespace(id="local-curve", state=lambda:{"status":"finished"},
                               force_curve=lambda: example("punch",25.)[0])


class Integrated(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def test_sharp_tip_previously_wrong_punch(self):
        result = infer(width=2000, radius=10, angle=4)
        self.assertEqual(result["shape"],"sphere")
        self.assertLess(abs(result["radius_nm"]-10),1.5)

    def test_blunt_tip_previously_on_bound(self):
        result = infer(width=1000, radius=45, angle=4)
        self.assertLess(abs(result["radius_nm"]-45),6.75)

    def test_zero_slant(self):
        result = infer(width=2000, radius=25, angle=0)
        self.assertLess(abs(result["radius_nm"]-25),3.75)

    def test_punch_grating_never_invents_radius(self):
        result = infer(punch=True, radius=25)
        self.assertIsNone(result["radius_nm"])
        self.assertNotEqual(result["status"],"estimated")
        self.assertEqual(combine(result)["action"],"keep_current_settings")

    def test_physical_fallback(self):
        ref = calibrate(*example(),25)
        result = combine(infer(punch=True),solve(*example("punch",25),ref))
        self.assertEqual(result["decision"],"conditional_curve")
        self.assertEqual(result["shape"],"punch")
        self.assertAlmostEqual(result["radius_nm"],25.,places=4)

    def test_disagreement_is_not_averaged(self):
        r = combine(infer(),solve(*example("sphere",50),calibrate(*example(),25)))
        self.assertEqual(r["decision"],"withhold")
        self.assertIsNone(r["tip_radius_m"])

    def test_material_bound_can_veto_radius(self):
        changed=example("punch",25,H=.064*1.4)
        result=solve(*changed,calibrate(*example(),25,40.))
        self.assertEqual(result["status"],"shape_only")
        self.assertEqual(result["shape"],"punch")
        self.assertIsNone(result["radius_nm"])
        lo,hi=result["diagnostics"]["radius_range_from_H_nm"]
        self.assertLessEqual(lo,25.0001)
        self.assertGreater(hi,25.)
        self.assertEqual(solve(*example(),calibrate(*example(),25,10.))["status"],"estimated")

    def test_wrong_surface_and_excessive_direction_lag(self):
        for kw in [dict(kind="sine"),dict(kind="saw"),dict(lag=3.)]:
            self.assertIsNone(infer(**kw)["radius_nm"])

    def test_registered_orientation_and_plane(self):
        a,b,dx,dy=grating(tilt=3.,angle=-5.,lag=.25)
        result=from_height(a*1e-9,dx*1e-9,dy*1e-9,b[:,::-1]*1e-9)
        self.assertTrue(result["diagnostics"]["retrace_flipped"])
        self.assertLess(abs(result["radius_nm"]-25),1.5)

    def test_raw_fold_case_excludes_truth(self):
        a,b,dx,dy=grating()
        path=self.folder/"case.npz"
        np.savez(path, Htr=a, Hrt=b, x=np.arange(a.shape[1])*dx,y=np.arange(a.shape[0])*dy,
                 Truth=np.array([object()]), tip_shape="punch",tip_radius=100.)
        out=self.folder/"result.json"
        with contextlib.redirect_stdout(io.StringIO()):
            rc=main(["estimate","--height",str(path),"--out",str(out)])
        self.assertEqual(rc,0)
        r=json.loads(out.read_text())
        self.assertEqual(r["shape"],"sphere")
        self.assertAlmostEqual(r["radius_nm"],25.,delta=.5)

    def test_missing_coordinates(self):
        a,b,dx,dy=grating()
        path=self.folder/"missing.npz"
        np.savez(path,Htr=a,Hrt=b,x=np.arange(256)*dx,y=np.delete(np.arange(33),5)*dy)
        with self.assertRaisesRegex(ValueError,"nonuniform"):
            load_height(path)

    def test_irregular_features(self):
        h,b,dx,dy=grains(25.)
        r=combine(from_height(h*1e-9,dx*1e-9,dy*1e-9,b*1e-9))
        self.assertEqual(r["decision"],"morphology")
        self.assertLess(abs(r["radius_nm"]-25),3.75)

    def test_live_opt_in_required(self):
        with contextlib.redirect_stderr(io.StringIO()), patch("p5_experiment.connect") as connect:
            with self.assertRaises(SystemExit):
                main(["scan","--out",str(self.folder/"x")])
            connect.assert_not_called()

    def test_acquisition_budget_and_fallback(self):
        lever=self.folder/"lever.json"
        write_json(lever,example()[1])
        ref=calibrate(*example(),25)
        for i,(punch,allow) in enumerate(((False,True),(True,False),(True,True))):
            instrument=BlindInstrument(grating(punch=punch)[:2])
            args=SimpleNamespace(live=True,allow_curve=allow,lever=str(lever),
                                 max_wait_min=0.,out=str(self.folder/f"case{i}"))
            image,curve=scan_assigned(instrument,args,ref)
            self.assertEqual(instrument.calls,["image","curve"] if allow and punch else ["image"])
            self.assertEqual(combine(image,curve)["shape"], ("punch" if allow else None) if punch else "sphere")

    def test_incomplete_frame_does_not_trigger_another_run(self):
        lever=self.folder/"lever.json"
        write_json(lever,example()[1])
        pair=grating()[:2]
        pair[0][7,5]=np.nan
        inst=BlindInstrument(pair)
        args=SimpleNamespace(live=True,allow_curve=True,lever=str(lever),max_wait_min=0.,
                             out=str(self.folder/"bad"))
        im,cv=scan_assigned(inst,args,calibrate(*example(),25))
        self.assertEqual(inst.calls,["image"])
        self.assertIsNone(combine(im,cv)["radius_nm"])

    def test_balanced_trial_design(self):
        cases=PLANS["balanced"][1:]
        self.assertEqual(len(cases),24)
        group=lambda shape:{(c.width_nm,c.orientation,c.radius_nm) for c in cases if c.shape==shape}
        self.assertEqual(group("sphere"),group("punch"))

    def test_external_changes_block_restoration(self):
        from p5_experiment import Guard
        from test_p5 import FakeTwin
        twin=FakeTwin()
        guard=Guard(twin)
        before=guard.snapshot()
        guard.expected=before
        guard.change(twin.set,scan={"gain": 31})
        def changed():
            twin.cfg["scan"]["gain"]=59.
            return Frame(grating()[:2])
        with self.assertRaisesRegex(RuntimeError,"unexpected settings change"):
            guard.acquire(changed,self.folder)
        with self.assertRaises(RuntimeError):
            guard.restore(before)
        self.assertEqual(twin.cfg["scan"]["gain"],59.)


if __name__=="__main__":
    unittest.main()
