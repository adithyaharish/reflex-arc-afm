"""Checks for simulator v4 (probes, samples, scan geometry, tip shape). 2026-12-15.
python check_v4.py   -> prints a table, writes samples_v4.png next to this file."""
import math, os, sys, time
import numpy as np
from dataclasses import replace
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from ac_mode_sim import (ACModeSim, SimConfig, Settings, Probe, probe_preset, PROBE_PRESETS, SAMPLE_KINDS,
                         random_config_v4, tip_shape, dilate_surface, make_sample)

ok_all = True
def check(name, cond, detail=""):
    global ok_all
    ok_all &= bool(cond)
    print(f"{'ok  ' if cond else 'FAIL'} {name} {detail}")

# 1. tip shapes: cone = analytic sphere-capped cone; a 36-sided pyramid (numerical
#    Minkowski sum of a sharp pyramid and the apex ball) must come close to the cone
R, th = 10e-9, math.radians(20)
pr = replace(Probe(), R=R, half_angle=th, tip_sides=0)
dx = 1e-9
di, dj, z = tip_shape(pr, dx, dx, 40e-9)
r = np.hypot(di * dx, dj * dx)
rt = R * math.cos(th)
za = np.where(r <= rt, R - np.sqrt(np.maximum(R * R - r * r, 0)), R * (1 - math.sin(th)) + (r - rt) / math.tan(th))
check("cone tip = analytic sphere-capped cone", np.max(np.abs(z - za)) < 1e-15)
di2, dj2, z2 = tip_shape(replace(pr, tip_sides=36), dx, dx, 40e-9)
zc = {(a, b): c for a, b, c in zip(di, dj, z)}
d36 = max(abs(c - zc[(a, b)]) for a, b, c in zip(di2, dj2, z2) if (a, b) in zc and c < 30e-9)
check("36-sided pyramid ~ cone (checks the Minkowski sum)", d36 < 0.3e-9, f"(max diff {d36*1e9:.3f} nm)")

# 2. a lone sharp spike images as the inverted tip
for sides in (0, 3):
    pr2 = replace(pr, tip_sides=sides)
    h = np.zeros((81, 81)); h[40, 40] = 30e-9
    d = dilate_surface(h, pr2, dx, dx)
    di, dj, z = tip_shape(pr2, dx, dx, 30e-9)
    e = max(abs(d[40 - a, 40 - b] - (30e-9 - c)) for a, b, c in zip(di, dj, z))   # image = reflected tip
    check(f"spike images as inverted tip ({'cone' if sides == 0 else '3-sided pyramid'})", e < 1e-15,
          f"(width at half height {np.sum(d[40] > 15e-9)*dx*1e9:.0f} nm)")
# pyramid: along an edge the tip is lower (blunter) than across a face
pr3 = replace(pr, tip_sides=3)
di, dj, z = tip_shape(pr3, dx, dx, 80e-9)
zz = {(a, b): c for a, b, c in zip(di, dj, z)}
check("pyramid: edge direction lower than face direction at 10 nm", zz[(-10, 0)] < zz[(10, 0)],
      f"({zz[(-10,0)]*1e9:.1f} vs {zz[(10,0)]*1e9:.1f} nm; cone {zc[(10,0)]*1e9:.1f} nm)")

# 3. every sample kind renders; dilation never lowers the surface
rng = np.random.default_rng(0)
figs = []
for i, kind in enumerate(SAMPLE_KINDS):
    cfg = random_config_v4(np.random.default_rng(10 + i), probe="AC240", sample=kind)
    cfg = replace(cfg, n_px=256, n_lines=256, size_slow=cfg.size)
    sim = ACModeSim(cfg, seed=1)
    hs = sim.scan_surface()
    check(f"sample {kind:10s}", np.all(np.isfinite(sim.h)) and np.all(hs >= sim.h - 1e-18),
          f"(size {cfg.size*1e9:.0f} nm, relief {np.ptp(sim.h)*1e9:.1f} nm, dilation adds "
          f"{np.mean(hs - sim.h)*1e9:.2f} nm mean, soft share {sim.mat.mean():.2f})")
    figs.append((kind, cfg, sim.h, hs, sim.mat))

# 4. each probe engages and scans a grating
print("\nprobe   f0      k     Q    A0   sp   rate | max F   track  tr-rt  rep   lines/s")
for name in PROBE_PRESETS:
    cfg = SimConfig(probe=probe_preset(name), sample="sinusoidal", feature_height=10e-9,
                    feature_period=250e-9, size=1e-6, size_slow=250e-9, n_px=256, n_lines=64,
                    tip_dilation=True)
    sim = ACModeSim(cfg, seed=2)
    s = Settings(A0=20e-9, setpoint=0.8, Ki=1000, Kp=0.1, line_rate=1.0)
    t = time.time(); img = sim.scan_image(s, n_lines=8); dt = time.time() - t
    m = img["metrics"][-4:]
    mf = max(x["max_force_nN"] for x in m); tr = np.mean([x["tracking_rms_nm"] for x in m])
    trr = np.mean([x["trace_retrace_rms_nm"] for x in m]); rep = np.mean([x["frac_repulsive"] for x in m])
    p = cfg.probe
    print(f"{name:6s} {p.f0/1e3:7.1f} {p.k:5.1f} {p.Q:5.0f} {s.A0*1e9:4.0f} {s.setpoint:4.2f} {s.line_rate:4.1f} |"
          f" {mf:6.1f} {tr:6.2f} {trr:6.2f} {rep:5.2f} {8/dt:7.1f}")
    check(f"probe {name} scans", np.isfinite(mf) and tr < 20)

# 5. random v4 worlds: finite output, speed
t = time.time(); n_ok = 0; nl = 0
for sd in range(24):
    cfg = random_config_v4(np.random.default_rng(100 + sd))
    sim = ACModeSim(cfg, seed=sd)
    img = sim.scan_image(Settings(A0=20e-9, setpoint=0.8, Ki=800, Kp=0.1, line_rate=1.0), n_lines=3)
    nl += 3
    n_ok += all(np.isfinite(x["max_force_nN"]) and np.isfinite(x["tracking_rms_nm"]) for x in img["metrics"])
dt = time.time() - t
check("24 random v4 worlds scan with finite output", n_ok == 24, f"({nl/dt:.1f} lines/s incl. tables and dilation)")

try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, len(figs), figsize=(2.6 * len(figs), 7.4))
    for c, (kind, cfg, h, hs, mat) in enumerate(figs):
        ext = [0, cfg.size * 1e9, 0, cfg.size * 1e9]
        ax[0, c].imshow(h * 1e9, cmap="gray", extent=ext, origin="lower"); ax[0, c].set_title(f"{kind}\nTruth (nm)", fontsize=9)
        ax[1, c].imshow(hs * 1e9, cmap="gray", extent=ext, origin="lower"); ax[1, c].set_title("tip follows (dilated)", fontsize=9)
        ax[2, c].plot(np.linspace(0, cfg.size * 1e9, h.shape[1]), h[h.shape[0] // 2] * 1e9, "k", lw=1, label="Truth")
        ax[2, c].plot(np.linspace(0, cfg.size * 1e9, h.shape[1]), hs[h.shape[0] // 2] * 1e9, "r", lw=1, label="dilated")
        ax[2, c].set_xlabel("x (nm)", fontsize=8)
        for a in ax[:, c]: a.tick_params(labelsize=7)
    ax[2, 0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "samples_v4.png"), dpi=90)
    print("figure: samples_v4.png")
except ImportError:
    pass
print("\nALL OK" if ok_all else "\nSOME CHECKS FAILED")
