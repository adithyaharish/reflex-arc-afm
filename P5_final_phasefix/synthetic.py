"""Deterministic offline fixtures. No account access. These are not twin measurements."""
from pathlib import Path
import numpy as np
from scipy.optimize import brentq

PROBES = {"AC240": (3.43, 120., 60500., 15.),
          "AC160": (26., 450., 300000., 11.),
          "AC55": (85., 600., 1600000., 3.6)}


def example(shape="sphere", radius_nm=25, probe="AC240", H=.064, points=45, delta=0.,
            detune=False, phase_bias=3., perturb=0.):
    """Invert the analytic conservative oscillator at prescribed amplitude ratios."""
    k, q, f0, a0 = PROBES[probe]
    u = (1-.16/q) if detune else 1.
    lever = dict(k=k, Q=q, f0=f0, fd=u*f0)
    drive = k*a0*np.hypot(1-u**2, u/q)
    free_phase = np.arctan2(u/q, 1-u**2)
    a = a0*np.linspace(.979, .52, points)
    phi = np.pi - np.arcsin(k*u*a/q/drive)
    c = k*(1-u*u)*a - drive*np.cos(phi)
    if shape == "sphere":
        z = np.sqrt(a*a+(2*(H*radius_nm/6)*a/c)**(2/3))
    else:
        K = H*radius_nm**2/6
        z = np.array([brentq(lambda t: 3*K*t*b/(t*t-b*b)**2.5-y,
                             b+.001, b+100, xtol=1e-13) for b, y in zip(a, c)])
    phi = np.degrees(phi)
    phi[1] += perturb
    if delta:
        phi += delta*np.sin(np.arange(points)*1.7)
    n = 18
    z = np.r_[np.linspace(z[0]+8, z[0]+.1, n), z]
    a = np.r_[np.full(n, a0), a]
    phi = np.r_[np.full(n, np.degrees(free_phase)), phi]+phase_bias
    return dict(ZSensor=z*1e-9, Deflection=np.zeros(len(a)), Phase=phi,
                Amplitude=a*1e-9, Segment=np.zeros(len(a))), lever


def demo(out):
    from p5_io import save_curve
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    for name, shape, radius, count in [("reference", "sphere", 25, 45),
                                        ("unknown", "punch", 30, 45),
                                        ("short", "sphere", 25, 3)]:
        raw, lever = example(shape, radius, points=count, perturb=.1 if count == 3 else 0.)
        save_curve(out/(name+".npz"), raw, lever)


if __name__ == "__main__":
    import sys
    demo(sys.argv[1] if len(sys.argv) == 2 else "demo_inputs")
