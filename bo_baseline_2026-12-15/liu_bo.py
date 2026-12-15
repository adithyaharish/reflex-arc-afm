"""
liu_bo.py -- the organisers' published tuning method as a BASELINE row (2026-12-15):
reward-driven Bayesian optimisation of free amplitude and setpoint, after
  Y. Liu, R. Proksch, J. Bemis, ..., S. V. Kalinin, "Machine learning-based reward-driven
  tuning of scanning probe microscopy: toward fully automated microscopy",
  ACS Nano 19, 19659 (2025), doi 10.1021/acsnano.4c18760; preprint arXiv 2408.04055.

What follows the paper (as far as we could read it, see "Not read exactly" below)
  - tunes only the FREE AMPLITUDE and the SETPOINT; scan rate and gains stay fixed;
    NO force term (the method does not see the tip-sample force);
  - reward from a trace/retrace pair of height and phase lines with four parts:
    height alignment (trace vs retrace, after 2nd-order background removal and a shift
    that best aligns them), phase (share of pixels on the wanted side of the free-air
    phase), distance (favours a low probe position: the line's height range relative to
    its height above the lowest probe position seen so far), contrast (standard deviation
    of the height lines); each part in percent, arguments of the logs floored at e;
  - Bayesian optimisation on a 100 x 100 grid of the two parameters scaled to (0, 1), a
    Gaussian-process surrogate, Expected Improvement multiplied by a mask that favours small
    free amplitude and large setpoint (their "human prior"), 10 random seed points, then
    30 BO steps; settings change between lines within one scan (no new image per try).
Our choices (the paper does not give them, or we could not read them exactly)
  - Not read exactly: the printed form of their Eq. 1 (the text extractions we could reach
    were garbled; the journal version is paywalled). We combine the four log terms as a
    PRODUCT, as the raw equation text suggests ("-log(...) x log(...)"), with the alignment
    term written as -log(m) for the normalised mismatch m <= 1/e, so every factor is >= 1
    and the reward rises with every part. If the team has the paper, check Eq. 1 here.
  - Phase part counts pixels in the problem's WANTED regime: repulsive (phase < 90 deg)
    for problems 1 and 2, attractive (phase > 90 deg) for problem 3 (the twin's convention:
    attractive = phase > 90 deg). The paper aimed at repulsive imaging.
  - Contrast part: standard deviation of the background-removed height lines in nm x 100.
  - GP: Matern-5/2 kernel with one length scale per parameter (the BoTorch SingleTaskGP
    default kernel family), written in numpy; hyper-parameters by the largest marginal
    likelihood over a small grid. Mask: (1 - 0.5 a) (0.5 + 0.5 s) for scaled free amplitude
    a and setpoint s.
  - One try = 2 lines: 1 line to settle after the change, 1 line scored. 40 tries = 80 lines;
    the rest of the image is scanned at the best setting found.
  - Ranges: free amplitude 5-30 nm (our instrument range), setpoint 0.40-0.90 of it (the
    paper used 10-90 %; our controller clips below 0.40).
"""
from __future__ import annotations

import math

import numpy as np

E = math.e


# ----------------------------------------------------------------------------
# reward (reconstruction, see the module docstring)
# ----------------------------------------------------------------------------
def _detrend2(h: np.ndarray) -> np.ndarray:
    x = np.linspace(-1.0, 1.0, h.size)
    return h - np.polyval(np.polyfit(x, h, 2), x)


def _best_shift(a: np.ndarray, b: np.ndarray, max_shift: int) -> tuple[np.ndarray, np.ndarray]:
    """Shift b against a by whole pixels (|s| <= max_shift) to the smallest mean |a - b|;
    returns the overlapping parts."""
    best = None
    n = a.size
    for s in range(-max_shift, max_shift + 1):
        if s >= 0:
            aa, bb = a[s:], b[:n - s]
        else:
            aa, bb = a[:n + s], b[-s:]
        d = float(np.mean(np.abs(aa - bb)))
        if best is None or d < best[0]:
            best = (d, aa, bb)
    return best[1], best[2]


def liu_reward(ht_nm, hr_nm, phase_deg, h_global_min_nm: float, wanted: str = "repulsive",
               theta_free: float = 90.0, max_shift: int = 5) -> tuple[float, dict]:
    ht, hr = np.asarray(ht_nm, float), np.asarray(hr_nm, float)
    ph = np.asarray(phase_deg, float)
    a, b = _best_shift(_detrend2(ht), _detrend2(hr), max_shift)
    span = max(float(max(a.max(), b.max()) - min(a.min(), b.min())), 1e-9)
    m = float(np.mean(np.abs(a - b))) / span                       # normalised mismatch
    t_align = -math.log(min(max(m, 1e-6), 1.0 / E))                 # >= 1, larger = better aligned
    share = float(np.mean(ph < theta_free)) if wanted == "repulsive" else float(np.mean(ph > theta_free))
    t_phase = math.log(max(E, 100.0 * share))
    raw = np.r_[ht, hr]
    hmax, hmin = float(raw.max()), float(raw.min())
    gmin = min(h_global_min_nm, hmin)
    t_dist = math.log(max(E, 100.0 * (hmax - hmin) / max(hmax - gmin, 1e-9)))
    sig = 0.5 * (float(np.std(_detrend2(ht))) + float(np.std(_detrend2(hr))))
    t_contrast = math.log(max(E, 100.0 * sig))
    r = t_align * t_phase * t_dist * t_contrast
    return r, {"align": t_align, "phase": t_phase, "dist": t_dist, "contrast": t_contrast,
               "mismatch": m, "share_wanted": share, "h_min_nm": hmin}


# ----------------------------------------------------------------------------
# Gaussian process (Matern 5/2, one length scale per input) + Expected Improvement
# ----------------------------------------------------------------------------
def _matern52(X1, X2, ls):
    d = np.sqrt(np.sum(((X1[:, None, :] - X2[None, :, :]) / ls) ** 2, axis=-1))
    s5 = math.sqrt(5.0) * d
    return (1.0 + s5 + 5.0 / 3.0 * d * d) * np.exp(-s5)


class GP:
    LS = (0.05, 0.1, 0.2, 0.4, 0.8)
    NOISE = (1e-4, 1e-3, 1e-2, 1e-1)

    def fit(self, X, y):
        self.X = np.asarray(X, float)
        y = np.asarray(y, float)
        self.mu, self.sd = float(y.mean()), float(y.std()) or 1.0
        yn = (y - self.mu) / self.sd
        best = None
        for l1 in self.LS:
            for l2 in self.LS:
                ls = np.array([l1, l2])
                K0 = _matern52(self.X, self.X, ls)
                for nz in self.NOISE:
                    K = K0 + nz * np.eye(len(yn))
                    try:
                        L = np.linalg.cholesky(K)
                    except np.linalg.LinAlgError:
                        continue
                    al = np.linalg.solve(L.T, np.linalg.solve(L, yn))
                    lml = -0.5 * yn @ al - np.log(np.diag(L)).sum()
                    if best is None or lml > best[0]:
                        best = (lml, ls, L, al)
        _, self.ls, self.L, self.alpha = best
        return self

    def predict(self, Xs):
        Ks = _matern52(np.asarray(Xs, float), self.X, self.ls)
        m = Ks @ self.alpha
        v = np.linalg.solve(self.L, Ks.T)
        var = np.clip(1.0 - np.sum(v * v, axis=0), 1e-12, None)
        return m * self.sd + self.mu, np.sqrt(var) * self.sd


def _norm_cdf(z):
    return 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))


def expected_improvement(mu, sd, best, xi=0.01):
    z = (mu - best - xi) / sd
    pdf = np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    return (mu - best - xi) * _norm_cdf(z) + sd * pdf


# ----------------------------------------------------------------------------
# the optimiser
# ----------------------------------------------------------------------------
class LiuBO:
    def __init__(self, seed: int = 0, n_init: int = 10, n_bo: int = 30, grid: int = 100,
                 A0_nm=(5.0, 30.0), setpoint=(0.40, 0.90)):
        self.rng = np.random.default_rng(seed)
        self.n_init, self.n_bo, self.grid = n_init, n_bo, grid
        self.A0_nm, self.sp = A0_nm, setpoint
        g = (np.arange(grid) + 0.5) / grid
        A, S = np.meshgrid(g, g, indexing="ij")
        self.cand = np.c_[A.ravel(), S.ravel()]
        self.mask = (1.0 - 0.5 * self.cand[:, 0]) * (0.5 + 0.5 * self.cand[:, 1])
        self.X, self.y = [], []

    @property
    def budget(self) -> int:
        return self.n_init + self.n_bo

    def done(self) -> bool:
        return len(self.y) >= self.budget

    def to_settings(self, x) -> tuple[float, float]:
        return (self.A0_nm[0] + x[0] * (self.A0_nm[1] - self.A0_nm[0]),
                self.sp[0] + x[1] * (self.sp[1] - self.sp[0]))

    def ask(self) -> np.ndarray:
        if len(self.X) < self.n_init:
            return self.cand[self.rng.integers(len(self.cand))]
        gp = GP().fit(self.X, self.y)
        mu, sd = gp.predict(self.cand)
        ei = expected_improvement(mu, sd, max(self.y)) * self.mask
        return self.cand[int(np.argmax(ei))]

    def tell(self, x, r: float):
        self.X.append(np.asarray(x, float))
        self.y.append(float(r))

    def best(self) -> np.ndarray:
        return self.X[int(np.argmax(self.y))]


# ----------------------------------------------------------------------------
# one image with BO, on any backend through our LineLoop (reflexes and emergency stop OFF)
# ----------------------------------------------------------------------------
def run_bo_image(loop, be, n_lines: int, task: int, seed: int = 0, lines_per_try: int = 2,
                 n_init: int = 10, n_bo: int = 30, force_gain: float = 1.0, hold_action=None):
    """loop: acrl LineLoop built with reflexes=False, emergency_stop=False and the problem's
    fixed start (scan rate, gains); be: backend with scan_line(). Returns (records, log)."""
    wanted = "attractive" if task == 3 else "repulsive"
    bo = LiuBO(seed=seed, n_init=n_init, n_bo=n_bo)
    hold = np.zeros(13) if hold_action is None else hold_action
    gmin = float("inf")
    recs, tries = [], []
    x = None
    for t in range(n_lines):
        tuning = not bo.done()
        if tuning and (t % lines_per_try == 0):
            x = bo.ask()
            A0, sp = bo.to_settings(x)
            loop.knobs.A0_nm, loop.knobs.setpoint = float(A0), float(sp)
        elif not tuning and x is not None and not np.array_equal(x, bo.best()):
            x = bo.best()
            A0, sp = bo.to_settings(x)
            loop.knobs.A0_nm, loop.knobs.setpoint = float(A0), float(sp)
        obs, r, rec, out, last = loop.step(be, hold, force_gain=force_gain)
        rec["bo_tuning"] = float(tuning)
        recs.append(rec)
        ht, hr = out["height_trace_nm"], out["height_retrace_nm"]
        gmin = min(gmin, float(np.min(ht)), float(np.min(hr)))
        if tuning and (t % lines_per_try == lines_per_try - 1):
            rew, parts = liu_reward(ht, hr, out["phase_deg"], gmin, wanted)
            bo.tell(x, rew)
            tries.append({"line": t, "A0_nm": float(A0), "setpoint": float(sp), "reward": rew, **parts})
    A0b, spb = bo.to_settings(bo.best())
    log = {"tries": len(tries), "tuning_lines": len(tries) * lines_per_try, "best_A0_nm": float(A0b),
           "best_setpoint": float(spb), "best_reward": float(max(bo.y)) if bo.y else None, "history": tries}
    return recs, log
