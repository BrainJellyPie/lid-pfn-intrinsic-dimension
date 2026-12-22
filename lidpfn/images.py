"""Image manifolds rendered from real images under a known number of free parameters."""
import gzip
import os
import numpy as np
from scipy import ndimage
from PIL import Image

PARAMS = ["rot", "tx", "ty", "scale", "shear", "aspect", "gain", "bias", "gamma", "blur", "rampx", "rampy"]
RANGE = dict(rot=(-20, 20), tx=(-6, 6), ty=(-6, 6), scale=(-0.12, 0.12), shear=(-0.15, 0.15), aspect=(-0.12, 0.12),
             gain=(-0.25, 0.25), bias=(-0.10, 0.10), gamma=(-0.3, 0.3), blur=(0.5, 1.8), rampx=(-0.3, 0.3), rampy=(-0.3, 0.3))
REFERENCE = dict(rot=0.0, tx=0.0, ty=0.0, scale=0.0, shear=0.0, aspect=0.0, gain=0.0, bias=0.0, gamma=0.0, blur=1.0,
                 rampx=0.0, rampy=0.0)
FREQ = [(1, 0), (0, 1), (1, 1), (1, -1), (2, 0), (0, 2), (2, 1), (1, 2), (2, -1), (1, -2), (3, 0), (0, 3), (2, 2), (2, -2),
        (3, 1), (1, 3)]
_yy, _xx = np.mgrid[0:96, 0:96].astype(float) - 47.5


def load_base(kind, key, data_dir):
    """Return a 160 x 160 grayscale base image in [0, 1] and the boundary mode.

    kind "photo": a scikit-image sample image named key; "coil": COIL-100 object key (view 0) from
    data_dir/coil-100/obj{key}__0.png; "mnist": test digit with index key from data_dir/t10k-images-idx3-ubyte.gz.
    """
    if kind == "photo":
        from skimage import data, color, transform
        im = data.stereo_motorcycle()[0] if key == "motorcycle" else getattr(data, key)()
        im = color.rgb2gray(im) if im.ndim == 3 else im.astype(float) / (255.0 if im.max() > 1 else 1.0)
        im = transform.rescale(im, 256.0 / min(im.shape), anti_aliasing=True)
        cy, cx = im.shape[0] // 2, im.shape[1] // 2
        return np.clip(im[cy - 80:cy + 80, cx - 80:cx + 80], 0, 1), "mirror"
    if kind == "coil":
        path = os.path.join(data_dir, "coil-100", "obj%s__0.png" % key)
        im = np.asarray(Image.open(path).convert("L"), float) / 255
        im = np.asarray(Image.fromarray((im * 255).astype(np.uint8)).resize((96, 96), Image.LANCZOS), float) / 255
        return np.pad(im, 32), "constant"
    if kind == "mnist":
        raw = gzip.open(os.path.join(data_dir, "t10k-images-idx3-ubyte.gz")).read()
        digits = np.frombuffer(raw, np.uint8, offset=16).reshape(-1, 28, 28)
        im = np.clip(ndimage.zoom(digits[int(key)].astype(float) / 255, 3.0, order=3), 0, 1)
        return np.pad(im, (160 - 84) // 2), "constant"
    raise ValueError(kind)


class Renderer:
    def __init__(self, base, mode):
        self.coef = ndimage.spline_filter(base, order=3)
        self.mode = mode

    def render(self, p, modes=None, amp=3.0):
        th = np.deg2rad(p["rot"])
        s, a, h = p["scale"], p["aspect"], p["shear"]
        rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        inv = np.linalg.inv(rot @ np.array([[np.exp(s + a / 2), h], [0.0, np.exp(s - a / 2)]]))
        oy, ox = _yy - p["ty"], _xx - p["tx"]
        iy = inv[0, 0] * oy + inv[0, 1] * ox
        ix = inv[1, 0] * oy + inv[1, 1] * ox
        if modes is not None:
            xn, yn = _xx / 96.0, _yy / 96.0
            for (comp, fp, fq, ph), aj in zip(modes["basis"], modes["coef"]):
                f = aj * amp * np.sin(np.pi * (fp * xn + fq * yn) * 2 + ph)
                if comp == 0:
                    ix = ix + f
                else:
                    iy = iy + f
        v = ndimage.map_coordinates(self.coef, [iy + 79.5, ix + 79.5], order=3, prefilter=False, mode=self.mode, cval=0.0)
        v = ndimage.gaussian_filter(v, p["blur"])
        v = np.clip(v, 0, None) ** np.exp(p["gamma"])
        v = v * (1 + p["rampx"] * _xx / 96.0 + p["rampy"] * _yy / 96.0)
        v = v * np.exp(p["gain"]) + p["bias"]
        return v.reshape(32, 3, 32, 3).mean(axis=(1, 3)).ravel()


def deformation_basis(k, rng):
    return [(j % 2, *FREQ[(j // 2) % len(FREQ)], rng.uniform(0, 2 * np.pi)) for j in range(k)]


def _jacobian(f, u0, k, h=0.02):
    return np.stack([(f(np.clip(u0 + h * e, 0, 1)) - f(np.clip(u0 - h * e, 0, 1))) / (2 * h) for e in np.eye(k)], axis=1)


def _condition(f, k, rng):
    conds = []
    for u0 in rng.uniform(0.2, 0.8, (3, k)):
        sv = np.linalg.svd(_jacobian(f, u0, k), compute_uv=False)
        conds.append(sv[0] / sv[-1])
    return float(np.median(conds))


def make_manifold(rend, family, k, n, rng, pool=PARAMS, balanced=False, clip=3.0):
    """Render n images that vary k parameters ("param") or k deformation modes ("deform").

    With balanced=True, each range (or mode amplitude) is rescaled by a factor within [1/clip, clip] so that its
    image change per unit parameter at the center of the range moves toward the geometric mean over the active
    parameters. Returns the images (n x 1024) and a dict with the active parameters and the condition number.
    """
    if family == "param":
        active = list(rng.choice(pool, size=k, replace=False))

        def make(fac):
            ranges = []
            for g, fi in zip(active, fac):
                lo, hi = RANGE[g]
                c, hw = 0.5 * (lo + hi), 0.5 * (hi - lo) * fi
                lo2, hi2 = c - hw, c + hw
                if balanced and g == "blur":
                    lo2 = max(lo2, 0.3)
                ranges.append((lo2, hi2))

            def f(u):
                p = dict(REFERENCE)
                for g, (lo, hi), ui in zip(active, ranges, u):
                    p[g] = lo + ui * (hi - lo)
                return rend.render(p)
            return f
        info = dict(active=active)
    else:
        basis = deformation_basis(k, rng)

        def make(fac):
            def f(u):
                return rend.render(dict(REFERENCE), modes=dict(basis=basis, coef=(2 * u - 1) * fac))
            return f
        info = dict(basis=basis)
    fac = np.ones(k)
    if balanced:
        n0 = np.linalg.norm(_jacobian(make(fac), np.full(k, 0.5), k), axis=0)
        fac = np.clip(np.exp(np.mean(np.log(n0 + 1e-12))) / (n0 + 1e-12), 1 / clip, clip)
    f = make(fac)
    x = np.array([f(u) for u in rng.random((n, k))])
    info.update(condition_number=_condition(f, k, rng), factors=fac.tolist())
    return x, info
