#!/usr/bin/env python3
"""Direct comparison: simulated vs archived SmartAFM approach curves.

No physics is modified. The model in scripts/p5_forward.py is run at the
archived operating point and the permitted channels (ZSensor, Amplitude,
Phase) are compared against the archived NPZ files over the full amplitude
sweep 0.95 -> 0.30, together with the implied S and C.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from p5_forward import Lever, Material, Tip, force_curve  # noqa: E402

RES = Path("/home/ragul/P5_arc_experiments/results")
FIG = Path("/home/ragul/P5_arc_experiments/figures")
ARCHIVE = Path("/home/ragul/ac_mode_3.1_code/P5_final_phasefix/balanced_live_patched")

LEV = Lever(k=3.43, f0=60.5e3, Q=120.0, fd=60.5e3)
RATIOS = [0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.50, 0.40, 0.30]
TRUTH = {
    "trial_00": ("sphere", 25), "trial_01": ("sphere", 10), "trial_02": ("punch", 10),
    "trial_03": ("sphere", 25), "trial_04": ("punch", 25), "trial_05": ("sphere", 45),
    "trial_06": ("punch", 45), "trial_07": ("sphere", 10), "trial_08": ("punch", 10),
    "trial_09": ("sphere", 25), "trial_10": ("punch", 25),
}


def profile(z_m, a_m, ph_deg, k, Q, f0, fd):
    """Permitted-channel -> (ratio grid, phi_rel, S/C). Approach segment only."""
    z = np.asarray(z_m, float) * 1e9
    a = np.asarray(a_m, float) * 1e9
    ph = np.asarray(ph_deg, float)
    i_min, i_max = int(np.argmin(z)), int(np.argmax(z))
    turn = i_min if abs(z[i_min] - z[0]) > abs(z[i_max] - z[0]) else i_max
    s = slice(0, turn + 1)
    z, a, ph = z[s], a[s], ph[s]
    nb = max(8, a.size // 20)
    a0 = float(np.median(a[:nb]))
    phi = np.unwrap(np.deg2rad(ph))
    phi0 = float(np.median(phi[:nb]))
    u = fd / f0
    pr = np.rad2deg(phi - phi0)
    ratio = a / a0
    # S and C from the resonance identity (exact at u=1, used only for diagnosis)
    F0 = k * a0 * 1e-9 * math.hypot(1 - u * u, u / Q)
    prr = np.deg2rad(pr)
    C = F0 * np.sin(prr)
    S = (np.cos(prr) - ratio) * k * a0 * 1e-9 / Q
    out = {"a0_nm": a0}
    for q in RATIOS:
        idx = np.flatnonzero(ratio <= q)
        if idx.size:
            i = int(idx[0])
            out[f"phi_{int(q*100)}"] = float(pr[i])
            out[f"SC_{int(q*100)}"] = float(S[i] / C[i]) if C[i] != 0 else float("nan")
        else:
            out[f"phi_{int(q*100)}"] = float("nan")
            out[f"SC_{int(q*100)}"] = float("nan")
    return out


def main():
    rows = []
    # --- archived real twin -------------------------------------------------
    for t, (shape, R) in sorted(TRUTH.items()):
        f = ARCHIVE / t / "curve.npz"
        if not f.exists():
            continue
        d = np.load(f)
        lv = json.loads((ARCHIVE / t / "lever.json").read_text())
        p = profile(d["ZSensor"], d["Amplitude"], d["Phase"],
                    float(lv["k"]), float(lv["Q"]), float(lv["f0"]), float(lv["fd"]))
        p.update(src="archive", trial=t, shape=shape, R_nm=R)
        rows.append(p)

    # --- current forward model ---------------------------------------------
    for mname, mat in (("model_eta0", Material(H=6.4e-20, Estar=1.0e9, eta=0.0)),
                       ("model_eta200", Material(H=6.4e-20, Estar=1.0e9, eta=200.0)),
                       ("model_soft", Material(H=1.0e-19, Estar=2.0e8, eta=400.0))):
        for shape in ("sphere", "punch"):
            for R in (10, 25, 45):
                tip = Tip(shape, R * 1e-9, math.radians(20.0))
                cur = force_curve(tip, mat, LEV, A0=15e-9, travel=30e-9, npts=301,
                                  trig_ratio=0.30, retract=False)
                if cur is None:
                    rows.append(dict(src=mname, trial="-", shape=shape, R_nm=R,
                                     error="no solution"))
                    continue
                p = profile(cur["ZSensor"], cur["Amplitude"], cur["Phase"],
                            cur["k"], cur["Q"], cur["f0"], cur["fd"])
                p.update(src=mname, trial="-", shape=shape, R_nm=R)
                rows.append(p)

    # --- report -------------------------------------------------------------
    hdr = "  {:<13}{:<8}{:>4}".format("source", "shape", "R") + \
          "".join(f"{int(q*100):>8}" for q in RATIOS)
    print("\nPHASE RELATIVE TO FREE [deg] vs amplitude ratio")
    print(hdr)
    print("  " + "-" * (25 + 8 * len(RATIOS)))
    for r in rows:
        if "error" in r:
            print(f"  {r['src']:<13}{r['shape']:<8}{r['R_nm']:>4}  {r['error']}")
            continue
        vals = "".join(f"{r[f'phi_{int(q*100)}']:>8.2f}" for q in RATIOS)
        print(f"  {r['src']:<13}{r['shape']:<8}{r['R_nm']:>4}{vals}")
    kin = "".join(f"{math.degrees(math.acos(q)):>8.2f}" for q in RATIOS)
    print(f"  {'acos(A/A0)':<13}{'[S=0]':<8}{'-':>4}{kin}")

    print("\nS/C RATIO vs amplitude ratio")
    print(hdr)
    print("  " + "-" * (25 + 8 * len(RATIOS)))
    for r in rows:
        if "error" in r:
            continue
        vals = "".join(f"{r[f'SC_{int(q*100)}']:>8.3f}" for q in RATIOS)
        print(f"  {r['src']:<13}{r['shape']:<8}{r['R_nm']:>4}{vals}")

    # --- summary gates ------------------------------------------------------
    print("\nSHAPE SEPARATION AT 80% (sphere minus punch, deg)")
    for src in ("archive", "model_eta0", "model_eta200", "model_soft"):
        g = [r for r in rows if r.get("src") == src and "phi_80" in r]
        sp = [r["phi_80"] for r in g if r["shape"] == "sphere"]
        pu = [r["phi_80"] for r in g if r["shape"] == "punch"]
        if sp and pu:
            print(f"  {src:<14} sphere [{min(sp):6.2f},{max(sp):6.2f}]  "
                  f"punch [{min(pu):6.2f},{max(pu):6.2f}]  "
                  f"gap {min(sp)-max(pu):+7.2f}")

    RES.mkdir(parents=True, exist_ok=True)
    (RES / "curve_comparison.json").write_text(json.dumps(rows, indent=2, default=float))
    print(f"\nwrote {RES/'curve_comparison.json'}")

    # --- plots --------------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        FIG.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        col = {"sphere": "tab:blue", "punch": "tab:red"}
        for ax, key, lab in ((axes[0], "phi", "phase rel. to free [deg]"),
                             (axes[1], "SC", "S / C")):
            for r in rows:
                if "error" in r:
                    continue
                y = [r[f"{key}_{int(q*100)}"] for q in RATIOS]
                if r["src"] == "archive":
                    ax.plot(RATIOS, y, "-o", ms=3, color=col[r["shape"]], alpha=.75,
                            lw=1.3)
                elif r["src"] == "model_eta200":
                    ax.plot(RATIOS, y, "--s", ms=4, color=col[r["shape"]], alpha=.9,
                            lw=1.8, mfc="none")
            if key == "phi":
                ax.plot(RATIOS, [math.degrees(math.acos(q)) for q in RATIOS],
                        "k:", lw=2.5, label="acos(A/A0)  [S=0 limit]")
            ax.set_xlabel("amplitude ratio A/A0")
            ax.set_ylabel(lab)
            ax.invert_xaxis()
            ax.grid(alpha=.3)
        from matplotlib.lines import Line2D
        axes[0].legend(handles=[
            Line2D([], [], color="tab:blue", lw=1.3, marker="o", ms=3, label="archive sphere"),
            Line2D([], [], color="tab:red", lw=1.3, marker="o", ms=3, label="archive punch"),
            Line2D([], [], color="tab:blue", ls="--", marker="s", ms=4, mfc="none", label="model sphere"),
            Line2D([], [], color="tab:red", ls="--", marker="s", ms=4, mfc="none", label="model punch"),
            Line2D([], [], color="k", ls=":", lw=2.5, label="acos(A/A0), S=0"),
        ], fontsize=8, loc="upper left")
        fig.suptitle("Forward model vs archived SmartAFM (AC240, 15 nm free, on resonance)")
        fig.tight_layout()
        fig.savefig(FIG / "forward_vs_archive.png", dpi=140)
        print("wrote", FIG / "forward_vs_archive.png")
    except Exception as e:  # noqa: BLE001
        print("plotting skipped:", e)


if __name__ == "__main__":
    main()
