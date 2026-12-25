"""Bake the painted court side of the F1 wall from the later frames. Output: map/textures/qa16_mural_F1.jpg.

The wall is unrolled from its corner near the canopy (s = 0) to the east end (s = 58.2 m) and cut into six overlapping
strips stacked in one 4096 px atlas, 3.4 mm per texel. wall_uv() is shared with the scene builder."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

CORE, MARG, N = 11.0, 1.5, 6                 # metres of wall per strip, overlap on each side, strips
W, ROW, GUT = 4096, 672, 7                   # atlas width, strip height, gutter in px
LEN = CORE + 2 * MARG
PX = W / LEN
Z1 = (ROW - 2 * GUT) / PX                    # height covered, 2.25 m
H = ROW * N


def line():
    import terrain16 as t16
    f = np.array(t16.M["F1"], float)[1:]      # from the corner on
    return f, np.r_[0, np.cumsum(np.linalg.norm(np.diff(f[:, :2], axis=0), axis=1))]


def wall_uv(s, z):
    """UV of wall points (one face at a time) and whether the face fits its strip."""
    s, z = np.asarray(s, float), np.asarray(z, float)
    k = int(np.clip(s.mean() // CORE, 0, N - 1))
    x = s - (k * CORE - MARG)
    fits = (x >= -1e-6).all() and (x <= LEN + 1e-6).all()
    y = k * ROW + ROW - GUT - np.clip(z, 0, Z1) * PX
    return np.column_stack([x / LEN, 1 - y / H]), fits


SRC = [  # frame, s range of full weight, excluded polygons
    ("thumb", (-2, 14.6), [[[892, 0], [955, 0], [955, 480], [880, 480]]]),
    ("v2_000", (23.6, 33.6), [[[267, 0], [289, 0], [294, 502], [271, 502]]]),
    ("v2_144", (14.6, 32), [[[502, 0], [536, 0], [522, 258], [506, 258]], [[118, 215], [148, 215], [152, 350], [126, 352]],
                            [[22, 372], [60, 362], [102, 366], [106, 392], [96, 384], [60, 372], [32, 384], [30, 404], [22, 398]]]),
    ("v2_015", (39.0, 46.7), []),
    ("t009", (32.5, 38.4), []),
    ("t012", (37.3, 46.0), []),
]


# behind the lamp post of v2_000 the wall is taken from v2_144, laid onto the neighbouring paint: ds, dz = a + b (s - s0) + c (z - 1.1)
BEHIND_MAST = {"frame": "v2_144", "s": (26.7, 28.0), "s0": 27.4, "ds": (0.0572, -0.0137, -0.0316), "dz": (-0.0703, 0.0091, 0.0074)}


def main(dbg=None):
    import murals16 as mu
    import views16 as v16
    f, S = line()
    step = 1 / PX
    n = int(np.ceil((S[-1] + 0.3) * PX))
    s = (np.arange(n) + 0.5) * step
    z = Z1 - (np.arange(ROW - 2 * GUT) + 0.5) * step
    XY = np.column_stack([np.interp(s, S, f[:, 0]), np.interp(s, S, f[:, 1])])
    X = np.dstack([np.tile(XY[:, 0], (len(z), 1)), np.tile(XY[:, 1], (len(z), 1)), np.tile(z[:, None], (1, n))])
    acc, wa = np.zeros((len(z), n, 3), np.float32), np.zeros((len(z), n), np.float32)
    for name, (a, b), ban in SRC:
        m = (s > a - 0.5) & (s < b + 0.5)
        fr = v16.FRAMES[name]
        cam = v16.load(name)
        im = cv2.imread(str(mu.ROOT / "foto_parka" / fr["file"]))
        if name == "thumb":                    # the contact line under the stencil is personal data: painted over
            k = np.zeros(im.shape[:2], np.uint8)
            cv2.fillPoly(k, [np.array([[98, 678], [246, 622], [252, 642], [104, 706]], np.int32)], 255)
            im = cv2.inpaint(im, k, 7, cv2.INPAINT_TELEA)
        im = cv2.fastNlMeansDenoisingColored(im, None, 3, 5, 5, 15)
        up = 3
        big = cv2.resize(im, None, fx=up, fy=up, interpolation=cv2.INTER_LANCZOS4)
        x0, y0, x1, y1 = fr.get("clip", [2, 2, im.shape[1] - 2, im.shape[0] - 2])
        k = np.zeros(im.shape[:2], np.uint8)
        cv2.rectangle(k, (x0, y0), (x1, y1), 255, -1)
        for p in ban:
            cv2.fillPoly(k, [np.array(p, np.int32)], 0)
        Xm = X[:, m]
        fix = (s[m] > BEHIND_MAST["s"][0]) & (s[m] < BEHIND_MAST["s"][1]) & (name == BEHIND_MAST["frame"])
        if fix.any():
            g = BEHIND_MAST
            ss, zz = np.meshgrid(s[m][fix], z)
            u, h = ss - g["s0"], zz - 1.1
            ds, dz = [k[0] + k[1] * u + k[2] * h for k in (g["ds"], g["dz"])]
            Xm = Xm.copy()
            Xm[:, fix] = np.dstack([np.interp(ss + ds, S, f[:, 0]), np.interp(ss + ds, S, f[:, 1]), zz + dz])
        q, w = v16.proj(cam, Xm.reshape(-1, 3))
        q = np.where((np.isfinite(q).all(axis=1) & (w > 0.2))[:, None], q, -99).reshape(len(z), -1, 2).astype(np.float32)
        c = cv2.remap(big, (q[..., 0] + 0.5) * up - 0.5, (q[..., 1] + 0.5) * up - 0.5, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        al = cv2.remap(cv2.GaussianBlur(k, (0, 0), 1.2), q[..., 0], q[..., 1], cv2.INTER_LINEAR, borderValue=0).astype(np.float32) / 255
        al = np.clip(al * 2 - 1, 0, 1) * np.clip(np.minimum(s[m] - a, b - s[m]) / 0.5 + 1, 0, 1)
        if fix.any():                          # colours of this frame -> colours of the sharp frame around the post
            both = (wa[:, m] > 0.95) & fix[None, :]
            c = c.astype(np.float32)
            for j in range(3):
                x, y = c[..., j][both], (acc[:, m][..., j] / np.maximum(wa[:, m], 1e-3))[both]
                c[:, fix, j] = (c[:, fix, j] - x.mean()) * y.std() / max(x.std(), 1) + y.mean()
            c = np.clip(c, 0, 255)
        t = al * (1 - wa[:, m])
        acc[:, m] += c.astype(np.float32) * t[..., None]
        wa[:, m] += t
        print(name, "adds", round(float(t.sum() * step * step), 1), "m2", flush=True)
    img = np.clip(acc / np.maximum(wa, 1e-3)[..., None], 0, 255).astype(np.uint8)
    hole = (wa < 0.5).astype(np.uint8)
    print("holes", round(float(hole.sum() * step * step), 2), "m2")
    sm = cv2.inpaint(cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA),
                     cv2.dilate(cv2.resize(hole, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_NEAREST), np.ones((3, 3))), 9, cv2.INPAINT_TELEA)
    sm = cv2.resize(sm, (n, len(z)), interpolation=cv2.INTER_CUBIC)
    k = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 4)[..., None]
    k = np.maximum(k, hole[..., None])
    img = img * (1 - k) + sm * k
    # the east end of the wall is on no photo of the painted wall: bare concrete with an uneven transition
    T = mu.tile()
    e = np.clip((s - 46.6) / 0.5, 0, 1)[None, :, None]
    base = np.tile(T, (1, n // T.shape[1] + 1, 1))[:len(z), :n]
    img = img * (1 - e) + base * e
    sh = np.hstack([mu.shock(img[:, i:i + 4096], n=4) for i in range(0, n, 4096)])
    k = np.clip((s - 2.0) / 3.0, 0, 1)[None, :, None]          # the near part of the first frame is sharp enough
    img = img * (1 - k) + sh * k
    # concrete relief under the paint, so that enlarged frames do not look like a flat print
    T = mu.tile()
    gr = T.mean(axis=2) / cv2.GaussianBlur(T, (0, 0), 6).mean(axis=2)
    gr = np.tile(gr, (1, n // gr.shape[1] + 1))[:len(z), :n]
    img = np.clip(img * (0.25 + 0.75 * np.clip(gr, 0.8, 1.2))[..., None], 0, 255).astype(np.uint8)
    at = np.zeros((H, W, 3), np.uint8)
    pad = int(MARG * PX) + 2
    big = cv2.copyMakeBorder(img, GUT, GUT, pad, int(CORE * N * PX) - n + pad + W, cv2.BORDER_REPLICATE)
    for i in range(N):
        o = int(round((i * CORE - MARG) * PX)) + pad
        at[i * ROW:(i + 1) * ROW] = big[:, o:o + W]
    cv2.imwrite(str(mu.TEX / "qa16_mural_F1.jpg"), at, [1, 90])
    if dbg:
        r = [img[:, i:i + int(15 * PX)] for i in range(0, n, int(15 * PX))]
        r = [cv2.copyMakeBorder(x, 0, 12, 0, int(15 * PX) - x.shape[1], cv2.BORDER_CONSTANT) for x in r]
        cv2.imwrite(dbg, cv2.resize(np.vstack(r), None, fx=0.42, fy=0.42, interpolation=cv2.INTER_AREA), [1, 88])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
