"""
tip_estimate.py -- Problem 5 (blind tip estimation): tip shape, radius and half-angle
from an AC-mode height image. numpy only. 2026-12-15 (v2).

Convention: z(o) = height of the tip surface above its apex at lateral offset o
(z(0) = 0, z >= 0). The image is the sample dilated by the tip:
    I(p) = max_o [ h(p + o) - z(o) ]                 (Villarrubia 1997, J Res NIST 102:425)

1. SHAPE (blind estimate). At a strict local maximum s of the image the tip touches the
   sample with its apex, so for every offset o:
       z(o) >= I(s) - I(s - o).
   Every such maximum gives a LOWER bound on z (the real tip is at least this sharp); the
   sharper and taller the sample feature, the closer the bound. Three safeguards:
   - apex snap: noise can make a pixel next to the apex the highest one, which shifts the
     bound and makes it overshoot; a paraboloid fit on the 5 x 5 pixels around each maximum
     gives the apex pixel instead.
   - convexity cut: model tips (sphere-capped cone, pyramid) are convex, so along every ray
     from the apex their profile gets steeper. Where a maximum's profile suddenly flattens,
     the image has reached the foot of that feature (or a neighbour), and the bound there
     says nothing about the tip: the profile is cut from that point outward.
   - per offset we keep the 2nd largest bound over the maxima (the largest alone could be
     one noisy line).
   This is Villarrubia's blind refinement restricted to image maxima, where the contact
   point is known. It is tight on samples with features sharper than the tip (TipCheck),
   and only an outer bound elsewhere (see also Wan et al. 2014, Sensors 14:23159).
2. RADIUS, HALF-ANGLE. Fit of a sphere-capped cone, and of 3- and 4-sided pyramids (any
   orientation) blunted by the apex sphere. Because the estimate is a lower bound, the fit
   is one-sided: a model BELOW the estimate is penalised quadratically (it contradicts the
   image), a model ABOVE it only with a saturating (Cauchy) loss, because the estimate is
   often loose far from the apex (features not tall or not sharp enough).
3. If the estimate does not reach past the rounded apex, the half-angle cannot be measured:
   the result then says so (theta_measured False) and the angle is only a rough value.
"""
from __future__ import annotations

import math

import numpy as np


# ----------------------------------------------------------------------------
# Tip models: the twin's two shapes, axially symmetric (see profile_model below)
# ----------------------------------------------------------------------------
def tip_model(X, Y, R, theta, shape="sphere"):
    """Tip height z(X, Y) (same units as X, Y, R); theta = cone half-angle (rad)."""
    return profile_model(np.hypot(X, Y), R, theta, shape)


# ----------------------------------------------------------------------------
# 1. blind shape estimate from image maxima
# ----------------------------------------------------------------------------
def noise_sigma(I):
    """Pixel noise from the fast-scan differences (robust: median absolute deviation)."""
    d = np.diff(I, axis=1)
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / math.sqrt(2))


def despike(I, n_sigma=6.0, min_jump=2e-9, passes=2, half=2):
    """Remove scan glitches: short bursts on single lines where the height jumps by many nm
    (seen on the twin when a punch tip snaps onto a grain). A pixel that differs from the
    median of itself and the same pixel on the `half` lines above and below by more than
    max(n_sigma * noise, min_jump) is replaced by that median. Real features are smooth
    over several lines at these pixel sizes, so they are left alone (a sphere apex of
    R >= 7 nm drops < 0.7 nm over two 1.6 nm lines). Returns (I, n_fixed)."""
    I = np.array(I, float)
    n_fixed = 0
    ny = I.shape[0]
    for _ in range(passes):
        P = np.pad(I, ((half, half), (0, 0)), mode="edge")
        med = np.median(np.stack([P[k:k + ny] for k in range(2 * half + 1)]), axis=0)
        bad = np.abs(I - med) > max(n_sigma * noise_sigma(I), min_jump)
        if not bad.any():
            break
        I[bad] = med[bad]
        n_fixed += int(bad.sum())
    return I, n_fixed


def remove_point_spikes(I, n_sigma=6.0, min_jump=1.5e-9, passes=2):
    """Remove one-pixel spikes on locally flat ground (twin, punch tip: the apex pixel of a
    grain under the flat end jumps up in both scan directions). A pixel counts as a spike if
    it stands above the mean of its 8 neighbours by more than max(n_sigma * noise, min_jump)
    while the ring of 16 pixels two steps out is at nearly the same height as the 8
    neighbours (less than 30 % of the jump). A real sharp apex keeps falling from the first
    ring to the second, so it is left alone. Returns (I, n_fixed)."""
    I = np.array(I, float)
    ny, nx = I.shape
    n_fixed = 0
    sig = noise_sigma(I)
    for _ in range(passes):
        P = np.pad(I, 2, mode="edge")
        r1 = np.zeros_like(I); r2 = np.zeros_like(I)
        for a in range(-2, 3):
            for b in range(-2, 3):
                if a == 0 and b == 0:
                    continue
                sh = P[2 + a:2 + a + ny, 2 + b:2 + b + nx]
                if max(abs(a), abs(b)) == 1:
                    r1 += sh
                else:
                    r2 += sh
        r1 /= 8.0; r2 /= 16.0
        jump = I - r1
        bad = (jump > max(n_sigma * sig, min_jump)) & (np.abs(r1 - r2) < 0.3 * jump)
        if not bad.any():
            break
        I[bad] = r1[bad]
        n_fixed += int(bad.sum())
    return I, n_fixed


def merge_trace_retrace(Ht, Hr, n_sigma=8.0, min_jump=3e-9):
    """Average trace and retrace, except at scan glitches. On the twin a punch tip landing on
    a grain apex makes upward bursts of 20-55 nm, 3-4 px wide and ~3 lines tall, in ONE scan
    direction only; real features agree in both. Where the two directions differ by more than
    max(n_sigma * robust spread, min_jump) (mask grown by 1 px), the lower one is used.
    Returns (image, n_pixels_replaced)."""
    Ht = np.asarray(Ht, float)
    Hr = np.asarray(Hr, float)
    d = Ht - Hr
    off = float(np.nanmedian(d))
    d = d - off
    s = 1.4826 * float(np.nanmedian(np.abs(d)))
    bad = np.abs(d) > max(n_sigma * s, min_jump)
    grown = bad.copy()
    grown[1:, :] |= bad[:-1, :]; grown[:-1, :] |= bad[1:, :]
    grown[:, 1:] |= bad[:, :-1]; grown[:, :-1] |= bad[:, 1:]
    Hr2 = Hr + off
    out = 0.5 * (Ht + Hr2)
    out[grown] = np.minimum(Ht, Hr2)[grown]
    return out, int(grown.sum())


def find_peaks(I, half=3, min_prom=None, border=0):
    """Strict local maxima of I over a (2*half+1)^2 neighbourhood that stand above it by at
    least min_prom (default: 3 x the pixel noise), away from the border."""
    ny, nx = I.shape
    pad = np.pad(I, half, mode="edge")
    mx = np.full(I.shape, -np.inf)
    mn = np.full(I.shape, np.inf)
    for a in range(-half, half + 1):
        for b in range(-half, half + 1):
            if a == 0 and b == 0:
                continue
            sh = pad[half + a: half + a + ny, half + b: half + b + nx]
            np.maximum(mx, sh, out=mx)
            np.minimum(mn, sh, out=mn)
    if min_prom is None:
        min_prom = 3 * noise_sigma(I)
    ok = (I > mx) & (I - mn > min_prom)
    if border:
        ok[:border, :] = ok[-border:, :] = False
        ok[:, :border] = ok[:, -border:] = False
    return np.argwhere(ok)


def snap_peak(I, i, j, w=2, tol=None, reach=40):
    """Apex pixel of the maximum at (i, j).
    - Flat top (a punch tip on a sharp grain images it as a plateau as wide as its flat
      end): the centre of the plateau, i.e. the centroid of the connected pixels within
      `tol` of the maximum. Only the centre is an apex contact; any other plateau pixel
      would make the bound too sharp on one side.
    - Rounded top: the pixel nearest the vertex of a paraboloid fitted to the (2w+1)^2
      pixels around it (noise can make a neighbour of the apex the highest pixel)."""
    ny, nx = I.shape
    if tol is not None and tol > 0:
        i0, i1 = max(0, i - reach), min(ny, i + reach + 1)
        j0, j1 = max(0, j - reach), min(nx, j + reach + 1)
        near = I[i0:i1, j0:j1] >= I[i, j] - tol
        # connected component of `near` that contains (i, j) (4-neighbour flood fill)
        comp = np.zeros_like(near)
        comp[i - i0, j - j0] = True
        for _ in range(2 * reach):
            grown = comp.copy()
            grown[1:, :] |= comp[:-1, :]; grown[:-1, :] |= comp[1:, :]
            grown[:, 1:] |= comp[:, :-1]; grown[:, :-1] |= comp[:, 1:]
            grown &= near
            if np.array_equal(grown, comp):
                break
            comp = grown
        if comp.sum() >= 13:                    # wider than a rounded apex at this tol: plateau
            yy, xx = np.nonzero(comp)
            return i0 + int(np.rint(yy.mean())), j0 + int(np.rint(xx.mean()))
    if i - w < 0 or j - w < 0 or i + w >= ny or j + w >= nx:
        return i, j
    win = I[i - w:i + w + 1, j - w:j + w + 1]
    y, x = np.mgrid[-w:w + 1, -w:w + 1]
    A = np.stack([np.ones(x.size), x.ravel(), y.ravel(), x.ravel() ** 2, y.ravel() ** 2, (x * y).ravel()], 1)
    c = np.linalg.lstsq(A, win.ravel(), rcond=None)[0]
    H = np.array([[2 * c[3], c[5]], [c[5], 2 * c[4]]])
    g = np.array([c[1], c[2]])
    try:
        if not np.all(np.linalg.eigvalsh(H) < 0):
            return i, j
        sx, sy = -np.linalg.solve(H, g)
    except np.linalg.LinAlgError:
        return i, j
    if abs(sx) > 1.5 or abs(sy) > 1.5:
        return i, j
    return i + int(np.rint(sy)), j + int(np.rint(sx))


def _ray_parents(K):
    """For each offset of the (2K+1)^2 grid: the offset one step closer to the apex along
    the same ray, the step length (px), and the order of offsets by distance."""
    DI, DJ = np.mgrid[-K:K + 1, -K:K + 1]
    rho = np.hypot(DI, DJ)
    f = np.where(rho > 0, np.maximum(rho - 1, 0) / np.where(rho > 0, rho, 1), 0)
    PI = np.rint(DI * f).astype(int) + K
    PJ = np.rint(DJ * f).astype(int) + K
    step = np.hypot(DI + K - PI, DJ + K - PJ)
    order = np.argsort(rho.ravel(), kind="stable")
    return DI, DJ, PI, PJ, step, order


def _convex_cut(r, K, par, tol):
    """Keep r(o) along each ray from the apex while the profile stays convex (the slope
    does not drop below half the previous slope, within the noise tol). NaN elsewhere."""
    _, _, PI, PJ, step, order = par
    n = 2 * K + 1
    ok = np.zeros((n, n), bool)
    sl = np.zeros((n, n))
    ok[K, K] = True
    for idx in order[1:]:
        a, b = divmod(int(idx), n)
        pa, pb = PI[a, b], PJ[a, b]
        if not ok[pa, pb] or not np.isfinite(r[a, b]):
            continue
        s = (r[a, b] - r[pa, pb]) / step[a, b]
        if s >= 0.5 * sl[pa, pb] - tol / step[a, b]:
            ok[a, b] = True
            sl[a, b] = max(s, 0.0)
    return np.where(ok, r, np.nan)


def blind_shape(I, K, peaks=None, max_peaks=400, rank=2, snap=True, convex=True, half=None):
    """Estimated z on the (2K+1)^2 offset grid (pixels; offset o = (di, dj)) from image
    maxima. Returns (z, n_peaks); z[K, K] = 0, NaN where nothing is known."""
    sig = noise_sigma(I)
    if peaks is None:
        # maxima that stand high in the image: TipCheck grain apexes, grating ridges and
        # the rims of grating lines (roughness maxima on their tops). On a flat image all
        # maxima count (roughness grains sharper than the tip still show its apex).
        lo = float(np.percentile(I, 5))
        relief = float(np.percentile(I, 99.5)) - lo
        half = max(3, K // 2) if half is None else half
        peaks = find_peaks(I, half=half, border=half + 2)
        if len(peaks) and relief > 20 * noise_sigma(I):
            hgt = I[peaks[:, 0], peaks[:, 1]] - lo
            peaks = peaks[hgt > 0.5 * relief]
    if len(peaks) == 0:
        return None, 0
    if len(peaks) > max_peaks:   # the highest are most likely apex contacts on sharp features
        peaks = peaks[np.argsort(-I[peaks[:, 0], peaks[:, 1]])[:max_peaks]]
    par = _ray_parents(K)
    DI, DJ = par[0], par[1]
    ny, nx = I.shape
    P = np.pad(np.asarray(I, float), K, mode="constant", constant_values=np.nan)   # outside: unknown
    reps = []
    for i, j in peaks:
        a, b = snap_peak(I, int(i), int(j), tol=3 * sig) if snap else (int(i), int(j))
        if a < 2 or b < 2 or a >= ny - 2 or b >= nx - 2:
            continue
        r = I[a, b] - P[a + K - DI, b + K - DJ]      # z(o) >= I(s) - I(s - o)
        if convex:
            r = _convex_cut(r, K, par, 3 * sig * math.sqrt(2))
        reps.append(r)
    if not reps:
        return None, 0
    reps = np.array(reps)
    cnt = np.sum(np.isfinite(reps), axis=0)
    srt = np.sort(np.where(np.isfinite(reps), reps, -np.inf), axis=0)
    k = min(rank, len(reps))
    z = srt[-k]
    z = np.where((cnt >= k) & np.isfinite(z), z, np.nan)
    z[K, K] = 0.0
    return z, len(reps)


# ----------------------------------------------------------------------------
# 2. fit radius and half-angle (one-sided: the estimate is a lower bound)
# ----------------------------------------------------------------------------
SHAPES = ("sphere", "punch")       # the twin's tip shapes (Parameters/Lever & tip/tip_shape)


def profile_model(r, R, th, shape="sphere"):
    """Height of an axially symmetric tip at distance r from its axis (m).
    sphere: apex sphere of radius R joined tangentially to a cone of half-angle th.
    punch : flat end of radius R, then a cone of half-angle th."""
    if shape == "punch":
        return np.maximum(r - R, 0.0) / math.tan(th)
    rt = R * math.cos(th)
    return np.where(r <= rt, R - np.sqrt(np.maximum(R * R - r * r, 0.0)),
                    R * (1 - math.sin(th)) + (r - rt) / math.tan(th))


def radial_envelope(z, dx, dy):
    """Upper envelope of the estimate against the distance from the apex: per 1-pixel-wide
    ring, the offset with the largest bound (its exact radius and value). The twin's tips
    are axially symmetric, so the tightest bound in any direction holds in all directions;
    this lets a grating (edges in one direction only) or a few sharp grains still give the
    whole profile, and keeps loose bounds in other directions out of the fit."""
    K = z.shape[0] // 2
    DI, DJ = np.mgrid[-K:K + 1, -K:K + 1]
    r = np.hypot(DJ * dx, DI * dy)
    w = min(dx, dy)
    ring = np.rint(r / w).astype(int)
    out_r, out_z = [], []
    for b in range(1, K + 1):
        m = (ring == b) & np.isfinite(z)
        if not m.any():
            continue
        k = np.argmax(np.where(m, z, -np.inf))
        out_r.append(r.ravel()[k]); out_z.append(z.ravel()[k])
    return np.array(out_r), np.array(out_z)


def fit_tip(z, dx, dy, sigma=0.1e-9, loose=0.5e-9, floor=None, R_range=(1e-9, 100e-9),
            th_range_deg=(3.0, 45.0)):
    """Radius, half-angle and shape from the radial envelope of the estimate z (m).

    The envelope is a LOWER bound on the tip profile (the tip is at least this sharp), tight
    only where the sample was sharper than the tip. So:
    1. RADIUS from the apex rings alone (r <= 0.7 R: inside the apex sphere for any half-angle
       up to 45 deg): one-sided loss per ring, d = bound - model, (d / sigma)^2 if d > 0 (model
       below a lower bound: impossible) and log(1 + (d / loose)^2) if d < 0 (the bound may be
       loose). Rings far out on the flank do not pull the radius (on blunt samples such as the
       twin's TipCheck, whose facets are ~30 deg from vertical, they show the sample, not the tip).
    2. HALF-ANGLE = the bluntest cone that stays above every ring of the envelope (within
       2 sigma), given that radius: the standard outer bound of blind reconstruction. It is the
       true half-angle where the sample has steeper flanks than the tip, otherwise the sample's.
    3. SHAPE: sphere (sphere-capped cone) or punch (flat end of radius R, then the cone): the
       punch is chosen only if it explains the apex rings clearly better.
    Returns the best fit as a dict and the fits of both shapes."""
    re, ze = radial_envelope(z, dx, dy)
    if floor is None:
        floor = 2 * sigma
    known = ze > floor
    tol = 2 * sigma

    def theta_max(R, shape):
        """Bluntest half-angle (rad) whose profile stays above all rings (within tol)."""
        lo, hi = math.radians(th_range_deg[0]), math.radians(th_range_deg[1])
        if np.all(ze - profile_model(re, R, hi, shape) <= tol):
            return hi
        if np.any(ze - profile_model(re, R, lo, shape) > tol):
            return lo
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if np.all(ze - profile_model(re, R, mid, shape) <= tol):
                lo = mid
            else:
                hi = mid
        return lo

    def apex_loss(R, shape, r_apex):
        m = re <= r_apex
        if m.sum() < 2:
            return float("inf")
        th = theta_max(R, shape)
        d = ze[m] - profile_model(re[m], R, th, shape)
        pen = np.where(d > 0, (d / sigma) ** 2, np.log1p((d / loose) ** 2))
        # rings outside the apex: only the hard side (model below a bound) counts
        dout = ze[~m] - profile_model(re[~m], R, th, shape)
        pen_out = np.where(dout > tol, ((dout - tol) / sigma) ** 2, 0.0)
        return float((np.sum(pen) + np.sum(pen_out)) / m.sum())

    fits = []
    Rg = np.exp(np.linspace(math.log(R_range[0]), math.log(R_range[1]), 60))
    for shape in SHAPES:
        # the apex region depends on R itself: iterate from a wide guess
        r_apex = re[min(len(re) - 1, 3)] if len(re) else 0.0
        R = None
        for _ in range(4):
            losses = [apex_loss(Rk, shape, r_apex) for Rk in Rg]
            k = int(np.argmin(losses))
            # refine on a fine log grid around the best
            fine = np.exp(np.linspace(math.log(Rg[max(k - 1, 0)]), math.log(Rg[min(k + 1, len(Rg) - 1)]), 41))
            fl = [apex_loss(Rk, shape, r_apex) for Rk in fine]
            R = float(fine[int(np.argmin(fl))])
            new_r = max(0.7 * R, re[1] if len(re) > 1 else 0.0) if shape == "sphere" else max(1.2 * R, re[1])
            if abs(new_r - r_apex) < 0.5 * min(dx, dy):
                r_apex = new_r
                break
            r_apex = new_r
        th = theta_max(R, shape)
        e = apex_loss(R, shape, r_apex)
        d = ze - profile_model(re, R, th, shape)
        tight = known & (np.abs(d) < 2 * loose + tol)
        rb = R * math.cos(th) if shape == "sphere" else R
        fits.append({"shape": shape, "R_m": R, "half_angle_deg": float(np.degrees(th)), "loss": e,
                     "r_apex_m": float(r_apex), "n_apex_rings": int(np.sum(re <= r_apex)),
                     "rms_tight_m": float(np.sqrt(np.mean(d[tight] ** 2))) if tight.any() else float("nan"),
                     "n_flank_tight": int(np.sum(tight & (re > 1.15 * rb))),
                     "max_height_known_m": float(ze[known].max()) if known.any() else 0.0})
    best = dict(fits[0])
    if fits[1]["loss"] < 0.7 * fits[0]["loss"]:
        best = dict(fits[1])
    best["theta_measured"] = bool(best["n_flank_tight"] >= 4 and best["half_angle_deg"] < th_range_deg[1] - 0.5)
    best["sides"] = 0                      # kept for older readers: the twin has no pyramids
    best["envelope_r_m"] = re.tolist()
    best["envelope_z_m"] = ze.tolist()
    return best, fits


def estimate_tip(I, dx, dy, K=None, h_max=60e-9, half=None, retrace=None, despike_lines=False):
    """Whole pipeline on a height image I (m) with pixel sizes dx, dy (m). Give the retrace
    image too (retrace=...) so scan glitches can be removed (merge_trace_retrace).
    despike_lines: extra line-to-line glitch filter for a single image (may clip the apex
    image of very sharp tips, so off by default)."""
    n_spikes = 0
    if retrace is not None:
        I, n_spikes = merge_trace_retrace(I, retrace)
    I, n3 = remove_point_spikes(np.asarray(I, float))
    n_spikes += n3
    if despike_lines:
        I, n2 = despike(np.asarray(I, float))
        n_spikes += n2
    I = I - np.median(I)
    if K is None:
        K = int(min(40, max(6, math.ceil(h_max * math.tan(math.radians(40)) / min(dx, dy)))))
    z, n = blind_shape(I, K, half=half)
    if z is None:
        return {"ok": False, "reason": "no image maxima found"}
    sig = noise_sigma(I)
    best, fits = fit_tip(z, dx, dy, sigma=max(0.1e-9, 2 * sig))
    return {"ok": True, "n_peaks": n, "K_px": K, "fit": best, "all_fits": fits, "shape_m": z,
            "noise_m": sig, "dx_m": dx, "dy_m": dy, "n_spikes_fixed": n_spikes}
