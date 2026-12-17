#!/usr/bin/env python3
"""Publication-quality figures for the identification report."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path("/home/ragul/P5_arc_experiments")
RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
COL = {"sphere": "#1f77b4", "punch": "#d62728"}
MRK = {10.0: "o", 25.0: "s", 45.0: "^"}


def long_rows():
    return list(csv.DictReader((RES / "effective_damping.csv").open()))


# ---------------------------------------------------------------- figure 1
def fig_observables():
    rows = long_rows()
    panels = [("phi_rel_deg", "relative phase [deg]"),
              ("S_over_C", "S / C"),
              ("b_eff_uNs_per_m", r"$b_{\rm eff}=S/(A\omega)$  [$\mu$N s/m]"),
              ("C_nN", "conservative C [nN]"),
              ("S_nN", "dissipative S [nN]"),
              ("E_dis_zJ", "energy / cycle [zJ]")]
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7))
    for ax, (col, lab) in zip(axes.ravel(), panels):
        for t in sorted({r["trial"] for r in rows}):
            sub = [r for r in rows if r["trial"] == t and r["direction"] == "approach"]
            if not sub:
                continue
            sub.sort(key=lambda r: -float(r["ratio"]))
            x = [float(r["ratio"]) for r in sub]
            y = [float(r[col]) for r in sub]
            sh, R = sub[0]["shape"], float(sub[0]["R_nm"])
            ax.plot(x, y, "-", color=COL[sh], alpha=.75, lw=1.2,
                    marker=MRK[R], ms=3.5, mfc="none")
        if col == "phi_rel_deg":
            q = np.linspace(0.40, 0.96, 80)
            ax.plot(q, np.degrees(np.arccos(q)), "k:", lw=2,
                    label=r"$\arccos(A/A_0)$, $S=0$")
            ax.legend(fontsize=7, loc="upper right")
        ax.set_xlabel("amplitude ratio $A/A_0$")
        ax.set_ylabel(lab)
        ax.invert_xaxis()
    h = [plt.Line2D([], [], color=COL[s], lw=1.5, label=s) for s in COL]
    h += [plt.Line2D([], [], color="k", marker=MRK[r], ls="none", mfc="none",
                     label=f"R={int(r)} nm") for r in MRK]
    fig.legend(handles=h, ncol=6, loc="lower center", frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Permitted-channel observables, 11 archived SmartAFM curves "
                 "(approach)", y=1.0)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_observables.png")
    plt.close(fig)


# ---------------------------------------------------------------- figure 2
def fig_shape_sep():
    rows = long_rows()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    aud = json.loads((RES / "shape_audit.json").read_text())
    qs = sorted(float(k) for k in aud["gaps_by_ratio"])
    ax.plot(qs, [aud["gaps_by_ratio"][str(q)] for q in qs], "ko-", ms=4)
    ax.axhline(0, color="r", ls="--", lw=1)
    ax.fill_between(qs, 0, [aud["gaps_by_ratio"][str(q)] for q in qs],
                    alpha=.2, color="g")
    ax.set_xlabel("amplitude ratio $A/A_0$")
    ax.set_ylabel("S/C gap  (min punch $-$ max sphere)")
    ax.set_title("Shape separation: no overlap at any ratio")
    ax.invert_xaxis()

    ax = axes[1]
    for t in sorted({r["trial"] for r in rows}):
        sub = [r for r in rows if r["trial"] == t and r["direction"] == "approach"
               and float(r["ratio"]) == 0.80]
        if not sub:
            continue
        r = sub[0]
        ax.scatter(float(r["S_over_C"]), float(r["R_nm"]),
                   c=COL[r["shape"]], marker=MRK[float(r["R_nm"])], s=70,
                   edgecolors="k", linewidths=.5, zorder=3)
    ax.axvspan(0.5192, 0.9553, color="grey", alpha=.25,
               label="empty margin 0.44")
    ax.set_xlabel("S/C at $A/A_0=0.80$")
    ax.set_ylabel("true radius [nm]")
    ax.set_title("Shape is linearly separable; radius ordered within shape")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_shape_separation.png")
    plt.close(fig)


# ---------------------------------------------------------------- figure 3
def fig_holdout():
    rows = list(csv.DictReader((RES / "radius_holdout_results.csv").open()))
    methods = sorted({r["method"] for r in rows})
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))

    ax = axes[0]
    for i, m in enumerate(methods):
        for reg, off, c in (("interpolation", -0.18, "#2ca02c"),
                            ("extrapolation", 0.18, "#ff7f0e")):
            v = [float(r["abs_pct"]) for r in rows
                 if r["method"] == m and r["regime"] == reg]
            if v:
                ax.scatter([i + off] * len(v), v, c=c, s=28, alpha=.8,
                           edgecolors="k", linewidths=.4,
                           label=reg if i == 0 else None)
                ax.plot([i + off - .08, i + off + .08], [np.median(v)] * 2,
                        "k-", lw=2)
    ax.axhline(11.163, color="b", ls="--", lw=1.2,
               label="repo curve baseline 11.16 % (in-sample)")
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([m.split("_", 1)[0] for m in methods], rotation=0)
    ax.set_yscale("log")
    ax.set_ylabel("absolute radius error [%]")
    ax.set_title("Leave-one-radius-out error by method")
    ax.legend(fontsize=7)

    ax = axes[1]
    best = "M6_joint"
    sel = [r for r in rows if r["method"] == best]
    for r in sel:
        c = "#2ca02c" if r["regime"] == "interpolation" else "#ff7f0e"
        ax.scatter(float(r["true_R_nm"]), float(r["pred_R_nm"]), c=c, s=60,
                   marker=MRK[float(r["true_R_nm"])], edgecolors="k",
                   linewidths=.5, zorder=3)
    lim = [0, 60]
    ax.plot(lim, lim, "k--", lw=1)
    ax.fill_between(lim, [l * .8 for l in lim], [l * 1.2 for l in lim],
                    color="grey", alpha=.18, label="+/- 20 %")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("true radius [nm]"); ax.set_ylabel("predicted radius [nm]")
    ax.set_title(f"{best}: prediction vs truth (LORO)")
    ax.legend(fontsize=8)

    ax = axes[2]
    cm = np.zeros((2, 2), int)
    lab = ["sphere", "punch"]
    for r in rows:
        if r["method"] != best:
            continue
        cm[lab.index(r["true_shape"]), lab.index(r["pred_shape"])] += 1
    ax.imshow(cm, cmap="Blues", vmin=0)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=18,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], lab); ax.set_yticks([0, 1], lab)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(f"Shape confusion, LORO ({cm.trace()}/{cm.sum()})")
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_holdout.png")
    plt.close(fig)


# ---------------------------------------------------------------- figure 4
def fig_models():
    data = json.loads((RES / "damping_models.json").read_text())
    npd = json.loads((RES / "damping_nonparametric.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    names = [d["model"] for d in data]
    vals = [d["loro_rel_pct"] for d in data]
    worst = [d["worst_rel_pct"] for d in data]
    y = np.arange(len(names))
    ax.barh(y, vals, color="#4c72b0", label="LORO mean")
    ax.barh(y, worst, color="none", edgecolor="k", lw=1, label="worst fold")
    f1 = min(v["rel_pct"] for k, v in npd.items() if k.startswith("F1"))
    f2 = min(v["rel_pct"] for k, v in npd.items() if k.startswith("F2"))
    ax.axvline(f1, color="r", ls="--", lw=1.5,
               label=f"F1 free b(d), in-sample {f1:.0f} %")
    ax.axvline(f2, color="g", ls="--", lw=1.5,
               label=f"F2 per-shape b(d), in-sample {f2:.0f} %")
    ax.set_yticks(y, names)
    ax.set_xlabel("relative residual in S [%]")
    ax.set_title("No velocity-damping law reproduces the measured S")
    ax.legend(fontsize=7)

    ax = axes[1]
    rows = long_rows()
    for t in sorted({r["trial"] for r in rows}):
        sub = [r for r in rows if r["trial"] == t and r["direction"] == "approach"]
        sub = [r for r in sub if 0.60 <= float(r["ratio"]) <= 0.95]
        sub.sort(key=lambda r: -float(r["ratio"]))
        if not sub:
            continue
        ax.plot([float(r["amp_nm"]) for r in sub],
                [float(r["b_eff_uNs_per_m"]) for r in sub],
                "-", color=COL[sub[0]["shape"]], alpha=.75,
                marker=MRK[float(sub[0]["R_nm"])], ms=3.5, mfc="none")
    ax.set_xlabel("oscillation amplitude A [nm]")
    ax.set_ylabel(r"$b_{\rm eff}$ [$\mu$N s/m]")
    ax.set_title(r"$b_{\rm eff}$ is an orbit average, not $b(d)$")
    fig.tight_layout()
    fig.savefig(FIG / "fig4_damping_models.png")
    plt.close(fig)


# ---------------------------------------------------------------- figure 5
def fig_halfangle():
    d = json.loads((RES / "track_c_flank_test.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    s = d["theta_sensitivity"]
    th = [r["theta"] for r in s]
    ap = [r["apparent"] for r in s]
    ax.plot(th, ap, "ko-", ms=5, label="simulated apparent slope")
    ax.plot(th, [90 - t for t in th], "r--", lw=1.5, label=r"ideal $90-\theta$")
    ax.axvspan(5, 16, color="grey", alpha=.25,
               label="unresolvable at 3.91 nm px")
    ax.set_xlabel(r"true half-angle $\theta$ [deg]")
    ax.set_ylabel("apparent wall slope [deg]")
    ax.set_title(r"Imaging route to $\theta$: 1:1 above ~16 deg, saturates below")
    ax.legend(fontsize=8)

    ax = axes[1]
    m = d["measured"]
    for r in m:
        ax.scatter(r["R_nm"], r["deg99"], c=COL[r["shape"]],
                   marker=MRK[float(r["R_nm"])], s=70, edgecolors="k",
                   linewidths=.5, zorder=3)
    ax.axhline(70, color="k", ls="--", lw=1.5, label=r"$90-\theta$ = 70 deg")
    ax.set_xlabel("true radius [nm]")
    ax.set_ylabel("measured apparent slope [deg]")
    ax.set_title("Archived frames are tip-flank-limited (agree to 0.03 deg)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig5_halfangle.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_observables(); print("fig1_observables.png")
    fig_shape_sep();   print("fig2_shape_separation.png")
    fig_holdout();     print("fig3_holdout.png")
    fig_models();      print("fig4_damping_models.png")
    fig_halfangle();   print("fig5_halfangle.png")
