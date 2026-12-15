"""
sensors.py -- learned sensors for the four reflexes (Kiru approved 2026-12-14:
"learned local controllers" = the same reflexes, each with a learned sensor).

Each sensor reads the last line's summary (observables only) and the settings
planned for the next line, and predicts the next line:
  force     next line's max force / limit, as mean and sigma (Gaussian NLL), learned as a
            CORRECTION to the rule prediction (residual; a direct fit was worse than the rule:
            robust sigma 0.27 vs 0.16 on held-out worlds, v1 2026-12-15)
  bistable  P(next line has >= 3 regime flips in a 10-px window)
  ringing   P(next line oscillates): label = simulator sub-pixel ripple > 0.1 nm
            (CHOICE; the threshold used in reflex_rules_2026-12-14/reflex_ev.py)
  detach    P(next line has >= 3 parachuting pixels): label from the simulator's
            true height: (z - true) - median > 1 nm while the amplitude is above
            the setpoint (CHOICE)
Labels for ringing and detachment need simulator truth; inputs are observables only,
so the trained sensors run on the twin unchanged.

  python -m acrl.sensors gen   --lines 30000 --seed 1 --out sensors/data_s1.npz
  python -m acrl.sensors train --data sensors/data_s1.npz [more.npz] --out sensors/
  python -m acrl.sensors compare --data sensors/data_test.npz --model sensors/
LearnedSensors(model_dir) has the RuleSensors interface (controller.arbitrate).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

from . import config as C
from .controller import DETACH_PX, REGIME_FLIPS, RuleSensors

RIPPLE_LABEL_NM = 0.1
PARACHUTE_NM = 1.0

FEATURE_NAMES = [
    "max_f/lim", "p95_f/lim", "median_f/lim", "share_over", "amp_err_rms", "tr_rms", "phase_m90/90",
    "share_rep", "flips/100", "max_flips_10/10", "steepest", "rough", "ringing", "detached_share",
    "last_sp", "last_A0/30", "last_rate/4", "last_gpp/50", "last_kp/0.3",
    "next_sp", "next_A0/30", "next_rate/4", "next_gpp/50", "next_kp/0.3",
    "log_rate_ratio", "d_sp", "d_A0/30", "log_ki_ratio", "limit/50",
]


def features(last: dict, nxt) -> np.ndarray:
    """nxt: anything with setpoint, A0_sent_nm, rate, ki, kp (a Knobs)."""
    lim = last["limit"]
    ring = last["ringing"] if np.isfinite(last["ringing"]) else 0.0
    gl = C.gain_per_pixel(last["ki_eff"], last["rate_eff"])
    gn = C.gain_per_pixel(nxt.ki, nxt.rate)
    cap = C.OBS_FORCE_CAP
    return np.array([
        min(last["max_f"] / lim, cap), min(last["p95_f"] / lim, cap), min(last["median_f"] / lim, cap),
        last["share_over"],
        last["amp_err_rms"], last["tr_rms"], (last["mean_phase"] - 90) / 90, last["share_rep"],
        last["flips"] / 100, last["max_flips_10"] / 10, last["steepest"], last["rough"], ring,
        last["detached_px"] / C.N_PX,
        last["sp_eff"], last["A0_eff"] / 30, last["rate_eff"] / 4, gl / 50, last["kp_eff"] / 0.3,
        nxt.setpoint, nxt.A0_sent_nm / 30, nxt.rate / 4, gn / 50, nxt.kp / 0.3,
        math.log(nxt.rate / last["rate_eff"]), nxt.setpoint - last["sp_eff"],
        (nxt.A0_sent_nm - last["A0_eff"]) / 30, math.log(nxt.ki / last["ki_eff"]), lim / 50,
    ], np.float32)


def parachute_px(out: dict) -> int:
    d = np.asarray(out["height_trace_nm"]) - np.asarray(out["true_height_nm"])
    d = d - np.median(d)
    return int(np.count_nonzero((d > PARACHUTE_NM) & (np.asarray(out["amp_error_nm"]) > 0)))


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def gen_data(n_lines: int, seed: int, ep_lines: int = 128, log=print) -> dict:
    """Smooth random tuner actions (AR(1), noise scale drawn per episode), random start
    settings, random task, reflexes on (rule sensors), on fresh worlds."""
    from .env import ACRLEnv
    from .controller import Knobs
    rng = np.random.default_rng(seed)
    envs = {t: ACRLEnv(task=t, seed=seed * 10 + t, lines=ep_lines, n_worlds=4, refresh=4) for t in (1, 2, 3)}
    rule = RuleSensors()
    X, Yf, Yb, Yr, Yd, R, W = [], [], [], [], [], [], []
    n, ep, t0 = 0, 0, time.time()
    while n < n_lines:
        task = int(rng.integers(1, 4))
        env = envs[task]
        env.start = {"setpoint": rng.uniform(0.55, 0.95), "A0_nm": rng.uniform(5, 25),
                     "rate": float(np.exp(rng.uniform(np.log(0.4), np.log(2.5))))}
        env.reset()
        wid = id(env.world)
        scale, a = rng.uniform(0.1, 0.8), np.zeros(len(C.ACTION_NAMES))
        prev_last = None
        for _ in range(ep_lines):
            a = np.clip(0.8 * a + scale * rng.standard_normal(a.size), -1, 1)
            fg = env.force_gain * (1.0 + 0.03 * env.rng.standard_normal())
            loop = env.loop
            prev_last = loop.last
            obs, r, rec, out, last = loop.step(env.sim, a, force_gain=fg)
            if prev_last is not None:
                eff = Knobs(last["sp_eff"], last["A0_eff"], last["rate_eff"], last["ki_eff"], last["kp_eff"], 0.8)
                X.append(features(prev_last, eff))
                Yf.append(last["max_f"] / last["limit"])
                Yb.append(last["max_flips_10"] >= REGIME_FLIPS)
                Yr.append(out["metrics"]["sub_pixel_ripple_nm"] > RIPPLE_LABEL_NM)
                Yd.append(parachute_px(out) >= DETACH_PX)
                fp = rule.force_pred(prev_last, eff) / last["limit"]
                R.append([fp, rule.bistable(prev_last, eff), rule.ringing(prev_last, eff, env.inst),
                          rule.detaching(prev_last, eff)])
                W.append(wid)
                n += 1
        ep += 1
        if ep % 10 == 0:
            log(f"  {n} line pairs, {ep} episodes, {time.time() - t0:.0f} s")
    _, wi = np.unique(np.array(W), return_inverse=True)
    return {"X": np.array(X), "y_force": np.array(Yf, np.float32), "y_bist": np.array(Yb, np.float32),
            "y_ring": np.array(Yr, np.float32), "y_det": np.array(Yd, np.float32),
            "rule": np.array(R, np.float32), "world": wi + seed * 100000}


# ----------------------------------------------------------------------------
# Models: small MLPs, exported as plain weights (numpy inference)
# ----------------------------------------------------------------------------
HEADS = {"force": 2, "bist": 1, "ring": 1, "det": 1}


def _mlp_np(layers, x):
    for W, b in layers[:-1]:
        x = np.tanh(x @ W.T + b)
    W, b = layers[-1]
    return x @ W.T + b


def train(data: dict, out_dir: str, epochs: int = 60, seed: int = 0, log=print) -> dict:
    import torch
    torch.manual_seed(seed)
    X = data["X"].astype(np.float32).copy()
    X[:, :3] = np.minimum(X[:, :3], C.OBS_FORCE_CAP)              # same cap as features()
    data = dict(data, X=X, y_force=np.minimum(data["y_force"], C.OBS_FORCE_CAP))
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = np.clip((X - mu) / sd, -10, 10)
    worlds = np.unique(data["world"])
    rng = np.random.default_rng(seed)
    test_w = set(rng.choice(worlds, max(1, len(worlds) // 5), replace=False).tolist())
    te = np.array([w in test_w for w in data["world"]])
    report = {"n_train": int((~te).sum()), "n_test": int(te.sum()), "test_worlds": len(test_w)}
    os.makedirs(out_dir, exist_ok=True)
    rule_f = np.minimum(data["rule"][:, 0], C.OBS_FORCE_CAP)
    targets = {"force": data["y_force"] - rule_f, "bist": data["y_bist"], "ring": data["y_ring"], "det": data["y_det"]}
    models = {}
    for name, nout in HEADS.items():
        y = targets[name].astype(np.float32)
        net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 64), torch.nn.Tanh(), torch.nn.Linear(64, 64),
                                  torch.nn.Tanh(), torch.nn.Linear(64, nout))
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
        xt, yt = torch.tensor(Xn[~te]), torch.tensor(y[~te])
        pos_w = None
        if nout == 1:
            p = float(yt.mean())
            pos_w = torch.tensor(min(20.0, (1 - p) / max(p, 1e-3)))   # CHOICE: balance rare positives
        for e in range(epochs):
            perm = torch.randperm(len(xt))
            for i in range(0, len(xt), 256):
                idx = perm[i:i + 256]
                o = net(xt[idx])
                if name == "force":
                    m, ls = o[:, 0], o[:, 1].clamp(-6, 3)
                    loss = (0.5 * ((yt[idx] - m) / ls.exp()) ** 2 + ls).mean()
                else:
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(o[:, 0], yt[idx], pos_weight=pos_w)
                opt.zero_grad(); loss.backward(); opt.step()
        layers = [(l.weight.detach().numpy().astype(float), l.bias.detach().numpy().astype(float))
                  for l in net if isinstance(l, torch.nn.Linear)]
        models[name] = layers
    js = {"feature_names": FEATURE_NAMES, "mu": mu.tolist(), "sd": sd.tolist(), "force_residual": True,
          "models": {k: [{"W": W.tolist(), "b": b.tolist()} for W, b in v] for k, v in models.items()},
          "labels": {"ripple_nm": RIPPLE_LABEL_NM, "parachute_nm": PARACHUTE_NM}, "report": report}
    json.dump(js, open(os.path.join(out_dir, "sensors.json"), "w"))
    report.update(compare(data, LearnedSensors(out_dir), mask=te))
    json.dump(report, open(os.path.join(out_dir, "report.json"), "w"), indent=1)
    log(json.dumps(report, indent=1))
    return report


class LearnedSensors(RuleSensors):
    """Drop-in for RuleSensors. Thresholds: p > 0.5; force band = mean + 2 sigma."""

    def __init__(self, model_dir: str, use=("force", "bist", "ring", "det")):
        d = json.load(open(os.path.join(model_dir, "sensors.json")))
        assert d["feature_names"] == FEATURE_NAMES
        self.mu, self.sd = np.array(d["mu"]), np.array(d["sd"])
        self.m = {k: [(np.array(l["W"]), np.array(l["b"])) for l in v] for k, v in d["models"].items()}
        self.use = set(use)
        self._cache = (None, None, None)

    def _out(self, name, last, k):
        key = (id(last), k.setpoint, k.A0_sent_nm, k.rate, k.ki, k.kp)
        if self._cache[0] != key:
            x = np.clip((features(last, k) - self.mu) / self.sd, -10, 10)
            self._cache = (key, x, {})
        _, x, outs = self._cache
        if name not in outs:
            outs[name] = _mlp_np(self.m[name], x)
        return outs[name]

    def force_pred(self, last, k):
        rule = super().force_pred(last, k)
        if "force" not in self.use:
            return rule
        rule = min(rule, C.OBS_FORCE_CAP * last["limit"])
        return rule + float(self._out("force", last, k)[0]) * last["limit"]

    def force_sigma(self, last, k):
        return float(np.exp(np.clip(self._out("force", last, k)[1], -6, 3))) * last["limit"]

    def force_upper(self, last, k):
        if "force" not in self.use:
            return -np.inf
        return self.force_pred(last, k) + 2.0 * self.force_sigma(last, k)

    def _p(self, name, last, k):
        return 1.0 / (1.0 + math.exp(-float(self._out(name, last, k)[0])))

    def bistable(self, last, k):
        return self._p("bist", last, k) > 0.5 if "bist" in self.use else super().bistable(last, k)

    def ringing(self, last, k, inst):
        return self._p("ring", last, k) > 0.5 if "ring" in self.use else super().ringing(last, k, inst)

    def detaching(self, last, k):
        return self._p("det", last, k) > 0.5 if "det" in self.use else super().detaching(last, k)

    # batch prediction for evaluation
    def predict(self, X, rule_force):
        Xn = np.clip((X - self.mu) / self.sd, -10, 10)
        o = {k: _mlp_np(v, Xn) for k, v in self.m.items()}
        sig = lambda z: 1 / (1 + np.exp(-z))
        mean = np.minimum(rule_force, C.OBS_FORCE_CAP) + o["force"][:, 0]
        return {"force_mean": mean, "force_sigma": np.exp(np.clip(o["force"][:, 1], -6, 3)),
                "p_bist": sig(o["bist"][:, 0]), "p_ring": sig(o["ring"][:, 0]), "p_det": sig(o["det"][:, 0])}


def _cls(pred, y):
    pred, y = pred.astype(bool), y.astype(bool)
    tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
    fn, tn = int((~pred & y).sum()), int((~pred & ~y).sum())
    return {"positives": int(y.sum()), "n": int(y.size), "hit_rate": tp / max(tp + fn, 1),
            "false_alarm_rate": fp / max(fp + tn, 1), "accuracy": (tp + tn) / max(y.size, 1)}


def compare(data: dict, ls: LearnedSensors, mask=None) -> dict:
    """Rule vs learned on the same line pairs (mask = test worlds)."""
    m = np.ones(len(data["X"]), bool) if mask is None else mask
    X, R = data["X"][m], data["rule"][m]
    p = ls.predict(X, R[:, 0])
    yf = np.minimum(data["y_force"][m], C.OBS_FORCE_CAP)
    sel = (yf > 0.05) & (R[:, 0] > 0.05)       # lines with real contact force
    rule_err = np.log(yf[sel] / R[sel, 0])
    learned_err = np.log(np.maximum(yf[sel], 1e-3) / np.maximum(p["force_mean"][sel], 1e-3))
    rob = lambda e: float(1.4826 * np.median(np.abs(e - np.median(e))))
    z = (yf - p["force_mean"]) / p["force_sigma"]
    res = {"force": {"n": int(sel.sum()),
                     "rule_sigma_rel_robust": rob(rule_err), "rule_sigma_rel_std": float(rule_err.std()),
                     "learned_sigma_rel_robust": rob(learned_err), "learned_sigma_rel_std": float(learned_err.std()),
                     "learned_band_coverage_2sigma": float(np.mean(np.abs(z) < 2)),
                     "rule_abs_err_over_limit_median": float(np.median(np.abs(yf - R[:, 0]))),
                     "learned_abs_err_over_limit_median": float(np.median(np.abs(yf - p["force_mean"])))}}
    for name, yk, col, pk in (("bistable", "y_bist", 1, "p_bist"), ("ringing", "y_ring", 2, "p_ring"),
                              ("detach", "y_det", 3, "p_det")):
        y = data[yk][m]
        res[name] = {"rule": _cls(R[:, col] > 0.5, y), "learned": _cls(p[pk] > 0.5, y)}
    return res


def _load(paths):
    ds = [dict(np.load(p)) for p in paths]
    return {k: np.concatenate([d[k] for d in ds]) for k in ds[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "train", "compare"])
    ap.add_argument("--lines", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--data", nargs="*")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", required=False)
    a = ap.parse_args()
    if a.cmd == "gen":
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        d = gen_data(a.lines, a.seed)
        np.savez_compressed(a.out, **d)
        print("saved", a.out, {k: v.shape for k, v in d.items()},
              {k: float(d[k].mean()) for k in ("y_bist", "y_ring", "y_det")})
    elif a.cmd == "train":
        train(_load(a.data), a.out)
    else:
        print(json.dumps(compare(_load(a.data), LearnedSensors(a.model)), indent=1))


if __name__ == "__main__":
    main()
