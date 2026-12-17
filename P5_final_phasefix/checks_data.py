"""Independent offline image generator, using sampled max-plus dilation.
No imports from a solver. Distances here are nm except for the exported height NPZ."""
from functools import lru_cache
import numpy as np


@lru_cache(maxsize=64)
def period(radius, punch, pitch, depth, beta, duty, theta, kind):
    n = 6144
    grid = np.arange(n)*pitch/n
    d = np.minimum(grid, pitch-grid)
    base = np.clip((pitch*duty/2-d)*np.tan(np.deg2rad(beta))+depth/2, 0, depth)
    if kind == "sine":
        base = depth/2*(1+np.cos(grid*2*np.pi/pitch))
    if kind == "saw":
        base = grid*depth/pitch
    phi = np.deg2rad(theta)
    result = np.zeros_like(grid)
    for i in range(-n//2, n//2+1):
        x = abs(i)*pitch/n
        if punch:
            z = max(0., (x-radius)/np.tan(phi))
        elif x < radius*np.cos(phi):
            z = radius-np.sqrt(max(0., radius*radius-x*x))
        else:
            z = radius*(1-np.sin(phi))+(x-radius*np.cos(phi))/np.tan(phi)
        if z < depth:
            result = np.maximum(result, np.roll(base, i)-z)
    return grid, result


def grating(width=1000., radius=25., angle=4., punch=False, pitch=183.5, depth=40.,
            beta=85., duty=.43, theta=20., noise=.06, seed=74, kind="grating",
            ny=32, nx=256, tilt=0., lag=0., offset=51.):
    grid, h = period(radius, punch, pitch, depth, beta, duty, theta, kind)
    x, y = (np.arange(nx)+.5)/nx, (np.arange(ny)+.5)/ny
    axis = width*(x[None, :]*np.cos(np.deg2rad(angle)) + y[:, None]*np.sin(np.deg2rad(angle))/4)-offset
    rng = np.random.default_rng(seed)
    def scan(delta):
        return (np.interp(axis+delta, grid, h, period=pitch)+tilt*(x[None, :]-y[:, None])
                +rng.normal(0., noise, axis.shape))
    return scan(lag), scan(-lag), width/nx, width/(ny*4)


def development():
    for r in (10., 25., 45.):
        for w in (1000., 2000.):
            for a in (0., 4.):
                yield dict(width=w, radius=r, angle=a)


def fresh():
    # Prespecified additional stress cases. Keep separate from the 12 development images.
    rng = np.random.default_rng(39164)
    for punch in (False, True):
        for i, r in enumerate((7., 19., 38., 60.)*3):
            w = (800., 1300., 1800.)[i//4]
            yield dict(radius=r, punch=punch, width=w, seed=904+i, noise=(.13, .28, .45)[i//4],
                       tilt=float(rng.uniform(-3, 3)), angle=float(rng.uniform(-8., 8.)),
                       pitch=float(rng.uniform(170, 300)), depth=float(rng.uniform(22, 62)),
                       duty=float(rng.uniform(.33, .56)), theta=float(rng.uniform(12, 34)),
                       beta=float(rng.uniform(73, 89)), offset=float(rng.uniform(0, 160)))


def save_example(path):
    a, b, dx, dy = grating(2000., 10., 4.)
    np.savez_compressed(path, height_m=a*1e-9, retrace_m=b*1e-9, dx_m=dx*1e-9, dy_m=dy*1e-9)


def grains(radius=25.,punch=False,seed=81,spacing=2.0,n=96,noise=.08):
    # Irregular point-like peaks. Independently convolve discrete heights with radial tip.
    rng=np.random.default_rng(seed)
    y,x=np.mgrid[:n,:n]*spacing
    h=np.zeros_like(x,dtype=float)
    th=np.radians(20)
    for i,j,z in zip(rng.integers(0,n,18),rng.integers(0,n,18),rng.uniform(10.,50.,18)):
        d=np.hypot(y-i*spacing,x-j*spacing)
        if punch:
            dz=np.maximum(d-radius,0.)/np.tan(th)
        else:
            dz=np.where(d<radius*np.cos(th),radius-np.sqrt(np.maximum(0.,radius*radius-d*d)),
                        radius*(1-np.sin(th))+(d-radius*np.cos(th))/np.tan(th))
        h=np.maximum(h,z-dz)
    return h+rng.normal(0,noise,h.shape),h+rng.normal(0,noise,h.shape),spacing,spacing


def stress():
    # Separate evaluation. Blur and line displacement are deliberately absent
    # from the forward model used by the estimator.
    from scipy.ndimage import gaussian_filter1d
    rng = np.random.default_rng(729384)
    for i in range(12):
        width = float(rng.uniform(850.,1950.))
        args = dict(radius=float(rng.uniform(7.,55.)), width=width, angle=float(rng.uniform(-12.,12.)),
                    pitch=float(rng.uniform(156.,296.)), duty=float(rng.uniform(.3,.6)),
                    depth=float(rng.uniform(26.,60.)), theta=float(rng.uniform(10.,35.)),
                    beta=float(rng.uniform(68.,89.)), lag=float(rng.uniform(.03,.42)),
                    noise=0., seed=700+i, offset=float(rng.uniform(0.,120.)))
        for punch in (False,True):
            h,b,dx,dy = grating(punch=punch, **args)
            def distort(data):
                v=gaussian_filter1d(data, .36 if i%2 else .18, axis=1)
                return (v+rng.normal(0,.16,v.shape)+rng.normal(0,.10,(len(v),1)))
            yield args["radius"], punch, (distort(h),distort(b),dx,dy), args
