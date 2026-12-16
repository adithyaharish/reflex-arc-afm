"""
config.py -- the fixed design of the 3.1 RL controller, in one place.

Everything here was agreed with Kiru on 2026-12-14 (thread "Plan the team's 3.1
hackathon entry"): knob ranges and steps, observation list, reflex rules and the
learned-strength bounds, per-sub-task reward weights. Change only with Kiru's OK.
Values marked CHOICE are implementation details not discussed with Kiru.
"""
from __future__ import annotations

import math

N_PX = 256

# ----------------------------------------------------------------------------
# Knobs (the tuner's 6) -- fixed ranges and per-line steps
# ----------------------------------------------------------------------------
SETPOINT = (0.40, 0.95)          # A_sp / A0
A0_NM = (5.0, 30.0)              # free amplitude
RATE = (0.25, 3.7)               # lines/s; upper = 1 / (2 N tau) for the default lever (sim ~3.68)
KI_MIN = 100.0                   # 1/s, our units; upper = Ki_crit / 2 (measured on the twin)
KP = (0.02, 0.30)                # our units, set directly
TRIGGER_LO = 0.60                # force-reflex trigger, fraction of the limit; upper = 1 - 2 sigma/limit

STEP_SETPOINT = 0.02
STEP_A0_NM = 1.0
STEP_RATE = 1.25                 # x 0.8 - 1.25 per line
STEP_KI = 1.5                    # x 0.67 - 1.5 per line (Kiru OK 2026-12-14 9:06 PM)
A0_QUANT_NM = 0.5                # CHOICE: A0 on a 0.5 nm grid so simulator tables can be cached

# ----------------------------------------------------------------------------
# Reflex strengths set by the tuner each line: (low, start, high)
# start = the fixed rule values Kiru approved; action 0 maps to start.
# ----------------------------------------------------------------------------
STRENGTHS = {
    "s": (0.25, 0.50, 0.70),     # force reflex: speed x s
    "d": (0.02, 0.05, 0.10),     # force reflex: setpoint + d
    "m": (0.00, 0.50, 1.00),     # regime reflex: mix A0 (m) vs setpoint (1 - m)
    "k": (0.50, 1.00, 1.50),     # regime reflex: size
    "c": (0.40, 0.50, 0.70),     # ringing reflex: I gain x c
    "b": (0.00, 1.00, 3.00),     # detachment reflex: strength
    "u": (0.50, 0.60, 0.80),     # detachment reflex: threshold, fraction of the gap A0 - A_sp
}

# Action vector (13, each in [-1, 1])
ACTION_NAMES = ["d_setpoint", "d_A0", "rate_mult", "ki_mult", "kp_set", "trigger_set",
                "s", "d", "m", "k", "c", "b", "u"]

# ----------------------------------------------------------------------------
# Observations (24), all from data the twin also gives (3.1 card: min/max force per pixel)
# ----------------------------------------------------------------------------
OBS_NAMES = [
    "force_limit_over_50nN",                                   # goal
    "max_force_over_limit", "p95_force_over_limit", "share_over_limit",   # force
    "amp_error_rms_nm", "trace_retrace_rms_nm",               # image
    "mean_phase_minus90_over90", "share_repulsive", "flips_over_100",     # regime
    "steepest_step_nm_per_px", "roughness_nm",                # terrain (from measured height)
    "ringing_nm",                                              # stability
    "fired_force", "fired_regime", "fired_ringing", "fired_detach",       # reflex firings (last line)
    "detached_share",
    "setpoint", "A0_over_30nm", "rate_over_4", "gain_per_pixel_over_50", "kp_over_0.3", "trigger_fraction",  # knobs
    "progress",
]

# ----------------------------------------------------------------------------
# Rewards (Kiru finalised 2026-12-14 10:22 PM)
#   r_t = -[45 Over + 5 Crash + 0.5 Reflex] - [w_E E + w_P P + w_T T + w_F Fmed + w_W W]
# ----------------------------------------------------------------------------
SAFETY = {"over": 45.0, "crash": 5.0, "reflex": 0.5}
OVER_EXCESS_CAP = 10.0           # SAFEGUARD 2026-12-15 (approved by Kiru): per-pixel F/limit - 1 capped at 10
# Reward v2 (Kiru approved 2026-12-15 evening, after the 10-seed review): two extra safety terms,
# borrowed from the insect reflex-arc reward. Reason: the v1 Over term averages over 256 pixels,
# so a short 1.6x spike cost ~0.3 per line, about what scanning twice as fast saves; PPO learned
# that trade, while the rubric discards any image with one pixel over 10 nN.
#   barrier = w * (max(0, worst/limit - start) / width)^2      worst = largest force on the line
#   streak  = w_streak * min(n - 1, cap)                       n = consecutive lines over the limit
# reward="v1" in ACRLEnv / LineLoop gives the old reward (to re-score old runs).
REWARD_VERSION = "v2"
BARRIER = {"w": 2.5, "start": 0.75, "width": 0.25,
           "ratio_cap": 3.0}     # CHOICE: worst/limit capped at 3 (max 202.5 per line) so crash lines with
                                 # unphysical sim forces do not wreck the reward scale; the v1 Over term
                                 # keeps growing above that
STREAK = {"w": 1.0, "cap": 20}   # CHOICE (sim-checked 2026-12-15): line n of an over-limit run costs n - 1 more
# More v2 items from the insect reward (Kiru approved 2026-12-15, insect values):
CRISIS = {"w": 3.5, "level": 2.0}  # flat cost for a line whose worst force is above 2 x the limit
SHAPING = {"w": 0.25}              # potential-based shaping, Phi = -0.25 * image error E (nm);
                                   # F = gamma Phi(s') - Phi(s) (Ng et al. 1999: same best policy).
                                   # Training signal only: evaluation returns leave it out (rec "r_task").
REWARD_SCALE = 0.1                 # env returns 0.1 x reward to PPO (then VecNormalize by the running
                                   # return std, as before); evaluation returns stay unscaled
# Policy start and exploration (insect code; Kiru approved 2026-12-15)
LOG_STD_RANGE = (math.log(0.08), 0.0)   # PPO exploration std clamped to [0.08, 1]
ACTION_SQUASH = "logistic"         # a = 2 sigmoid(u) - 1: logistic-normal, bounded in (-1, 1) without
                                   # clipping; "clip" = the old clipped Gaussian. Action 0 = hold the
                                   # knobs at the grid's best fixed setting with the approved reflex
                                   # strengths, so the action head starts with bias 0 and tiny weights
OBS_FORCE_CAP = 20.0             # CHOICE: force ratios in the observation clipped at 20 x the limit
SAFE_GPP_FLOOR = 10.0            # CHOICE: emergency safe settings keep at least this gain per pixel
TASKS = {
    1: {"name": "best image under max force", "w_E": 1.1, "w_P": 0.005, "w_T": 0.2, "w_F": 0.0, "w_W": 0.0,
        "wrong": None, "limit_nN": (5.0, 50.0)},
    2: {"name": "stable repulsive at lowest force", "w_E": 0.3, "w_P": 0.001, "w_T": 0.05, "w_F": 0.045, "w_W": 6.0,
        "wrong": "attractive", "limit_nN": (40.0, 40.0)},
    3: {"name": "fastest attractive scan", "w_E": 0.4, "w_P": 0.001, "w_T": 0.45, "w_F": 0.0, "w_W": 6.0,
        "wrong": "repulsive", "limit_nN": (40.0, 40.0)},
}
GAMMA = 0.99
LINES_PER_IMAGE = 256

# Emergency stop (not learned)
EMERGENCY_FORCE_FACTOR = 1.5

# Start settings (an operator's typical first try; CHOICE). Used by the "reflex" baseline
# and by the first training round.
START = {"setpoint": 0.80, "A0_nm": 15.0, "rate": 1.0, "gain_per_pixel": 20.0, "kp": 0.10, "trigger": 0.80}
# Round 2 (CHOICE 2026-12-15): the tuner starts from the best fixed settings of the grid search
# (evaluate.py grid, simulator, 3 worlds, 64-line images; task 1 at a 15 nN limit), so it learns
# to adapt from a good operator setting instead of first walking there (A0 moves 1 nm per line).
# Kiru 2026-12-15: SAFE-FIRST = best score among settings with no pixel over the limit ("best_safe").
# Task 1 changed from the plain best (0.85, 5, 1.0) to best_safe; tasks 2 and 3 were already safe.
TASK_START = {
    1: {"setpoint": 0.95, "A0_nm": 5.0, "rate": 1.0},
    2: {"setpoint": 0.75, "A0_nm": 20.0, "rate": 0.5},
    3: {"setpoint": 0.85, "A0_nm": 5.0, "rate": 2.0},
}


def strength_from_action(name: str, a: float) -> float:
    """Piecewise-linear: a = -1 -> low, 0 -> start, +1 -> high."""
    lo, st, hi = STRENGTHS[name]
    a = max(-1.0, min(1.0, float(a)))
    return st + a * (hi - st) if a >= 0 else st + a * (st - lo)


def gain_per_pixel(ki: float, rate: float, n_px: int = N_PX) -> float:
    return ki / (rate * 2 * n_px)


def ki_from_gpp(gpp: float, rate: float, n_px: int = N_PX) -> float:
    return gpp * rate * 2 * n_px


# ----------------------------------------------------------------------------
# Twin-fit rules (2026-12-15, thread "Fit the simulator to the AFM twin")
# ----------------------------------------------------------------------------
# Drive at resonance (twin Target Percent 0). The twin reports the lever's own phase and
# scores "attractive" as phase > 90 deg; at Target Percent -5 the free phase is 71.6 deg, so
# an attractive scan read as 2 % attractive (Kiru's twin test); at 0 it read 100 %, same tracking.
DRIVE_T_PERCENT = 0.0            # twin tune setting
DRIVE_DROP = 0.0                 # the same in the simulator (Settings.drive_drop)
# Hard tip-speed cap (not learned): tip speed = 2 x scan size x line rate. Kiru's twin test:
# seed 6's fast end state reached 0/10 trench floors at 2 um, 9/10 with 0.62 nm median error
# after halving the line rate to keep 6.2 um/s (the speed that worked at 1 um).
TIP_SPEED_MAX = 6.2e-6           # m/s


def rate_for_tip_speed(scan_size_m: float | None, v_max: float = TIP_SPEED_MAX) -> float:
    """Highest line rate (lines/s) that keeps the tip at or below v_max."""
    if not scan_size_m or scan_size_m <= 0:
        return float("inf")
    return v_max / (2.0 * scan_size_m)


def rate_max(f0: float, Q: float, n_px: int = N_PX) -> float:
    tau = 2 * Q / (2 * math.pi * f0)
    return 1.0 / (2 * n_px * tau)
