"""Graffiti in the pocket of the bowl, state of August 2026: the long piece on the wall of A and Q2 and the teal piece on the west side of
the spine (S1). Both were seen on the park's video of 25.08.2026 (t.me/park_mytishchi/11604); their upper edge also on a frame of 30.08.2026.

The wall was unrolled with solved cameras and the outlines of the colour fields were read off in wall coordinates: a = metres along the pipe
from the start of Q2 (negative on A, 16 .. 23 on S1), w = metres down the concrete from the pipe. pocket26.json holds these outlines with
paints chosen for the map; no pixel of the video is used. The middle of the S1 piece is a caricature that is not copied: a plain letter in the
same orange and coral colours stands in its place."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import shapely
from shapely.geometry import MultiPoint, Polygon

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paint26 import rgb

RANGE = (-3.8, 23.4)
PXM = 230                                         # px per metre of the texture
# strip: a from, a to, w from, w to; first row in the texture
STRIPS = {"Q2": (-3.3, 10.5, -.04, 3.34, 0), "S1": (15.9, 23.1, -.04, 2.84, 778)}
W, H = 3174, 778 + 663
DATA = json.loads((HERE / "pocket26.json").read_text(encoding="utf-8"))


class Chart:
    """The wall under the pipes of A, Q2 and S1 unrolled: (a, w) <-> plan. Needs the result of terrain16.build()."""

    def __init__(self, res, T):
        A, Q2, S1 = (np.array(T[k], float)[:, :3] for k in ("A", "Q2", "S1"))
        L = np.vstack([A[-60:], Q2[1:], S1[1:]])
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L[:, :2], axis=0), axis=1))]
        d -= d[len(A[-60:]) - 1]
        self.a = np.arange(RANGE[0] - .3, RANGE[1] + .3, .02)
        C = np.column_stack([np.interp(self.a, d, L[:, j]) for j in range(3)])
        t = np.gradient(cv2.GaussianBlur(C[:, :2], (1, 0), 0, sigmaY=6), axis=0)
        t /= np.linalg.norm(t, axis=1)[:, None]
        self.C, self.n = C, np.column_stack([-t[:, 1], t[:, 0]])
        self.t = t
        self.e = np.arange(0, 3.0, .02)
        regs = [k for k in ("bowl", "bowlS", "bowlE", "hump") if k in res["polys"]]
        G = (C[:, None, :2] + self.n[:, None] * (self.e[None, :, None] + 1e-3)).reshape(-1, 2)
        near = np.argmin([shapely.distance(res["polys"][k], shapely.points(G)) for k in regs], axis=0)
        z = np.choose(near, [res["fn"][k](G) for k in regs]).reshape(len(self.a), -1)
        self.zone = {k: shapely.union_all([Polygon(np.array(v["outline"]) / 1000).buffer(.06)] + [Polygon(np.array(q) / 1000).buffer(.04) for q in v["cracks"]]) for k, v in DATA.items()}
        self.w = np.cumsum(np.hypot(np.diff(z, axis=1, prepend=C[:, 2:3]), np.r_[0, np.diff(self.e)]), axis=1)

    def aw(self, P):
        """Plan points -> (a, w); w < 0 above the pipe."""
        P = np.atleast_2d(np.asarray(P, float))[:, :2]
        out = np.zeros((len(P), 2))
        for i, p in enumerate(P):
            v = p - self.C[:, :2]
            k = int(np.argmin((v ** 2).sum(axis=1)))
            e = float(v[k] @ self.n[k])
            out[i] = self.a[k] + float(v[k] @ self.t[k]), np.interp(e, self.e, self.w[k]) if e >= 0 else e
        return out

    def face(self, q):
        """Texture coordinates of a triangle given in (a, w) if there is paint on it, else None."""
        if np.ptp(q[:, 0]) > 1.2:
            return None
        for name, (a0, a1, w0, w1, r0) in STRIPS.items():
            if (q[:, 0] > a0 + .01).all() and (q[:, 0] < a1 - .01).all() and (q[:, 1] > w0).all() and (q[:, 1] < w1 - .01).all() and self.zone[name].intersects(MultiPoint(q).convex_hull):
                return np.column_stack([(q[:, 0] - a0) * PXM / W, 1 - (r0 + (np.maximum(q[:, 1], 0) - w0) * PXM) / H])
        return None

    def plan(self, a, w):
        i = np.clip(((a - self.a[0]) / .02), 0, len(self.a) - 1.001)
        k = i.astype(int)
        f = (i - k)[..., None]
        W = self.w[k]
        j = np.clip((W < w[..., None]).sum(axis=-1), 1, len(self.e) - 1)
        w0, w1 = np.take_along_axis(W, (j - 1)[..., None], -1)[..., 0], np.take_along_axis(W, j[..., None], -1)[..., 0]
        e = self.e[j - 1] + np.clip((w - w0) / np.maximum(w1 - w0, 1e-6), 0, 1) * .02
        k1 = np.minimum(k + 1, len(self.a) - 1)
        return self.C[k, :2] * (1 - f) + self.C[k1, :2] * f + e[..., None] * (self.n[k] * (1 - f) + self.n[k1] * f)


def strip(name, ch, T):
    import murals16 as mu
    from mural26_bowl import noise
    a0, a1, w0, w1, _ = STRIPS[name]
    h, w = int((w1 - w0) * PXM), int(round((a1 - a0) * PXM))
    a, d = np.meshgrid(a0 + (np.arange(w) + .5) / PXM, w0 + (np.arange(h) + .5) / PXM)
    small = [cv2.resize(v, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA) for v in (a, d)]
    XY = cv2.resize(ch.plan(small[0], np.maximum(small[1], 0)), (w, h), interpolation=cv2.INTER_LINEAR)
    base = T[(T.shape[0] - 1 - np.floor(XY[..., 1] / mu.MM).astype(int)) % T.shape[0], np.floor(XY[..., 0] / mu.MM).astype(int) % T.shape[1]].astype(np.float32)

    def mask(L):
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.round(((np.array(q) / 1000 - [a0, w0]) * PXM - .5) * 16).astype(np.int32) for q in L], 255, cv2.LINE_AA, 4)
        return m.astype(np.float32) / 255
    v = DATA[name]
    col, cov = np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32)
    for f in v["fields"]:
        m = mask(f["shapes"])
        col = col * (1 - m[..., None]) + rgb(f["rgb"]) * m[..., None]
        cov = np.maximum(cov, m)
    # the fields were cut out of soft spray: melt them into each other a little, keep the outer edge
    k = cv2.GaussianBlur(cov, (0, 0), 1.9)
    col = cv2.GaussianBlur(col * cov[..., None], (0, 0), 1.9) / np.maximum(k, 1e-3)[..., None]
    k = np.clip((k - .15) / .7, 0, 1)
    out = cv2.GaussianBlur(mask([v["outline"]]), (0, 0), 14) + .16 * noise((h, w), 30, 26) + .07 * noise((h, w), 7, 27)      # hand-sprayed outer edge
    k *= np.where(d < .25, 1, np.clip((out - .44) / .10, 0, 1))
    for L, c in ((v["lines"], {"Q2": "#2b2a2b", "S1": "#23302f"}[name]), (v["cracks"], "#3d3a35")):
        if L:
            m = cv2.GaussianBlur(mask(L), (0, 0), .9)[..., None] * .9
            col = col * (1 - m) + rgb(c) * m
            k = np.maximum(k, m[..., 0])
    if name == "S1":                              # the builder's name stencilled under the pipe
        m = np.zeros((h, w), np.uint8)
        x0, x1 = (int((v_ - a0) * PXM) for v_ in (21.95, 22.66))
        t = np.zeros((40, 420), np.uint8)
        cv2.putText(t, "FK-RAMPS.RU", (6, 31), cv2.FONT_HERSHEY_DUPLEX, 1.1, 255, 3, cv2.LINE_AA)
        t = cv2.resize(t[:, :int(np.nonzero(t.max(axis=0))[0].max()) + 6], (x1 - x0, 13), interpolation=cv2.INTER_AREA)
        y = int((.075 - w0) * PXM)
        m[y:y + 13, x0:x1] = t[:, ::-1]           # the strip is seen from behind
        m = m[..., None].astype(np.float32) / 255 * .85
        col, k = col * (1 - m) + 34 * m, np.maximum(k, m[..., 0])
    n = noise((h, w), 2.6, 21) * .55 + noise((h, w), 8, 22) * .5 + noise((h, w), 34, 23) * .45
    bare = np.clip((n - 1.75 + .45 * np.clip((d - 1.7) / 1.0, 0, 1)) / .35, 0, 1) * .5       # a year of wheels: crumbs rubbed off, mostly low down
    k = k * (1 - bare)
    grain = np.clip(base.mean(axis=2) / cv2.GaussianBlur(base, (0, 0), 6).mean(axis=2), .85, 1.15)
    col = col * (.45 + .55 * grain)[..., None] * (1 + .03 * noise((h, w), 48, 24) + .02 * noise((h, w), 5, 25))[..., None]
    return col * k[..., None] + base * (1 - k[..., None])


def main():
    import murals16 as mu
    import terrain16 as t16
    ch = Chart(t16.build(verbose=False), t16.M["top"])
    T = mu.tile()                                 # the paint sits on the concrete of the map: same grain, same stains around it
    im = np.zeros((H, W, 3), np.float32) + T.reshape(-1, 3).mean(axis=0)
    for name, s in STRIPS.items():
        g = strip(name, ch, T)
        g = g[:H - s[4], :W]
        im[s[4]:s[4] + g.shape[0], :g.shape[1]] = g
    out = mu.TEX / "qa17_mural_Q2.jpg"
    cv2.imwrite(str(out), np.clip(im, 0, 255).astype(np.uint8), [1, 88])
    print(out.name, im.shape, round(out.stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
