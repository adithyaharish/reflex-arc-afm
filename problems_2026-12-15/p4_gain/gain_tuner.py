"""
gain_tuner.py -- Problem 4 (self-tuning feedback): choose the integral gain line by line.
numpy only, so it runs in the submission next to afm_client.py. 2026-12-15.

Rule: a line search on log(gain) over what the rubric scores, stopped BEFORE the loop
rings. score = feedback error + trace-retrace difference of a line, each divided by
its value on the first line (so their units do not matter).
  1. PROBE: line 0 at the start gain, line 1 one step higher.
  2. CLIMB while the score keeps improving: step x`up_fast` when the last step
     improved the score more than `fast_gain` x (loop far too slow), else x`up`.
  3. If the first step up made things worse (the start gain was already near or
     above the ringing limit), SEARCH DOWN by /`up` while the score improves.
  4. STOP at the first sign of the top (score improves by less than `min_gain` x
     against the last line at the previous gain, trace-retrace grows by 20 %, or the
     ringing measure = pixel-to-pixel scatter of the amplitude error rises above
     `ring_rise` x its quietest value). Each line is a new row of the sample, so a
     first sign is CONFIRMED by one more line at the same gain, unless the loop
     clearly rings. Then HOLD at the gain with the best mean score.
  5. HOLD: if ringing and trace-retrace later rise well above their level on the
     first hold lines (steeper part of the sample), cut the gain by `cut`, at most
     `max_cuts` times.
Evidence (simulator v4, eval_p4.py, 24 random instruments and samples, 32-line images):
see README.md in this folder.
"""
from __future__ import annotations

import math

import numpy as np


def ringing(amp_error) -> float:
    """Robust pixel-to-pixel scatter of the amplitude error (same units as input)."""
    d = np.diff(np.asarray(amp_error, float))
    if d.size < 3:
        return float("nan")
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / math.sqrt(2))


class GainTuner:
    def __init__(self, g0: float, g_min: float = 0.0, g_max: float = float("inf"),
                 up: float = 1.6, up_fast: float = 2.5, fast_gain: float = 1.8, min_gain: float = 1.1,
                 ring_rise: float = 2.0, jump: float = 3.0, cut: float = 0.7, max_cuts: int = 3,
                 use_slope: bool = False):
        self.g = float(g0)
        self.g_min, self.g_max = g_min, g_max
        self.up, self.up_fast, self.fast_gain, self.min_gain = up, up_fast, fast_gain, min_gain
        self.ring_rise, self.jump, self.cut, self.max_cuts = ring_rise, jump, cut, max_cuts
        self.use_slope = use_slope
        self.state, self.dir = "climb", +1
        self.hist = []                 # (g, err, trr, ring) per line
        self.quiet = float("inf")
        self.settled_at = None
        self.hold_hist, self.cuts = [], 0
        self.log = []

    def _best_gain(self):
        by_g = {}
        for h in self.hist:
            by_g.setdefault(h[0], []).append(h[1] + h[2])
        return min(by_g, key=lambda k: float(np.mean(by_g[k])))

    def _settle(self, n):
        self.state, self.settled_at = "hold", n
        return self._best_gain()

    def update(self, err: float, trr: float, ring: float, slope: float | None = None) -> float:
        """Feed the line just scanned at gain self.g; returns the gain for the next line.
        slope (optional): mean |height step| between pixels on this line. A slow loop's
        error and trace-retrace both grow with the sample's slope, so dividing by it
        removes most of the row-to-row change of the sample (TipCheck spikes, gratings)."""
        g = self.g
        if slope is not None and slope > 0 and self.use_slope:
            err, trr = err / slope, trr / slope
        if not self.hist:                       # units differ on the twin (V vs m): scale by line 0
            self.e0, self.t0 = max(err, 1e-30), max(trr, 1e-30)
        err, trr = err / self.e0, trr / self.t0
        self.hist.append((g, err, trr, ring))
        n = len(self.hist)
        if math.isfinite(ring):
            self.quiet = min(self.quiet, ring)
        self.log.append({"line": n - 1, "gain": g, "err": err, "trr": trr, "ring": ring,
                         "state": self.state, "dir": self.dir})
        if self.state == "hold":
            nxt = g
            self.hold_hist.append((ring, trr))
            if len(self.hold_hist) > 2:
                r0 = float(np.median([h[0] for h in self.hold_hist[:3]]))
                t0 = float(np.median([h[1] for h in self.hold_hist[:3]]))
                if (math.isfinite(ring) and ring > self.jump * r0 and trr > 1.5 * t0
                        and self.cuts < self.max_cuts):
                    nxt, self.settled_at = g * self.cut, n
                    self.cuts += 1
                    self.hold_hist = []
        elif n == 1:
            nxt = g * self.up
        else:
            # reference: the last line at the previous gain on the side we came from
            prev = [h for h in self.hist[:-1] if (h[0] < g * 0.99 if self.dir > 0 else h[0] > g * 1.01)]
            gp, ep, tp, rp = prev[-1] if prev else self.hist[-2]
            imp = (ep + tp) / max(err + trr, 1e-30)            # > 1: this gain is better
            worse = (imp < self.min_gain or trr > 1.2 * tp or
                     (math.isfinite(ring) and ring > self.ring_rise * self.quiet and ring > rp))
            hard = math.isfinite(ring) and ring > self.jump * self.quiet and trr > 1.5 * tp
            if not worse:
                self.state = "climb"
                step = self.up_fast if imp > self.fast_gain else self.up
                nxt = g * step if self.dir > 0 else g / self.up
            elif self.state == "climb" and not hard:
                self.state, nxt = "confirm", g                  # one more line at this gain
            elif self.dir > 0 and len({h[0] for h in self.hist}) == 2:
                # the first step up was worse: the start gain was too high -> search down
                self.dir, self.state = -1, "climb"
                nxt = min(h[0] for h in self.hist) / (self.up_fast if hard else self.up)
            else:
                nxt = self._settle(n)
        if self.state != "hold" and (nxt >= self.g_max or nxt <= self.g_min):
            nxt = min(max(nxt, self.g_min), self.g_max)
            self.state, self.settled_at = "hold", n
        self.g = float(min(max(nxt, self.g_min), self.g_max))
        return self.g
