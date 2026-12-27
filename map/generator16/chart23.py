"""Slopes under the pipes unrolled into straight strips: u = metres along the pipe from left to right for a person standing in the
bowl, w = metres down the concrete from the pipe. Used by the paintings of QA23 (mural23.py) and by build_scene16.py."""
from __future__ import annotations

import cv2
import numpy as np
import shapely

# pipe lines joined, first corner of the strip on the left; range of u and depth in metres, pixels per metre of the texture, softness of the turns (2 cm)
STRIPS = {
    "L": {"keys": ("L",), "flip": False, "u": (1.6, 17.2), "w": 3.00, "px": 240, "turn": 9},
    "S2": {"keys": ("S2", "B"), "flip": True, "u": (10.4, 19.6), "w": 3.30, "px": 240, "turn": 9, "on": 1.3},
    "Q3W": {"keys": ("S2", "B", "Q3"), "flip": True, "u": (20.2, 38.6), "w": 3.25, "px": 240, "turn": 32},
}
REGS = ("bowl", "bowlS", "bowlE", "hump")
D = 0.02


class Chart:
    """Plan <-> (u, w). Needs the result of terrain16.build() and the pipe lines M["top"]."""

    def __init__(self, res, T, name):
        v = STRIPS[name]
        self.name, (self.u0, self.u1), self.w1, self.px, self.flip = name, v["u"], v["w"], v["px"], v["flip"]
        q = np.vstack([np.array(T[k], float) for k in v["keys"]])
        q = q[np.r_[True, np.linalg.norm(np.diff(q[:, :2], axis=0), axis=1) > 1e-6]]
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q[:, :2], axis=0), axis=1))]
        self.len = d[-1]
        self.S = np.arange(0, d[-1], D)
        self.C = np.column_stack([np.interp(self.S, d, q[:, k]) for k in range(3)])
        if v.get("on"):                                        # the painting goes on past the first end of the pipe, over the mound of the spine
            k = np.arange(-int(v["on"] / D), 0)
            u = (q[0, :2] - q[1, :2]) / np.linalg.norm(q[0, :2] - q[1, :2])
            self.C = np.vstack([np.column_stack([q[0, :2] - (k * D)[:, None] * u, np.full(len(k), q[0, 2])]), self.C])
            self.S = np.r_[k * D, self.S]
        t = np.gradient(self.C[:, :2], axis=0)
        k = 160
        pad = np.vstack([np.repeat(t[:1], k, 0), t, np.repeat(t[-1:], k, 0)])
        t = cv2.GaussianBlur(pad, (1, 0), 0, sigmaY=v["turn"])[k:-k]
        self.t = t / np.linalg.norm(t, axis=1)[:, None]
        n = np.column_stack([-self.t[:, 1], self.t[:, 0]])
        regs = [k for k in REGS if k in res["polys"]]
        bowl = shapely.union_all([res["polys"][k] for k in regs])
        side = [shapely.contains_xy(bowl, *(self.C[:, :2] + s * n * 0.4).T).mean() for s in (1, -1)]
        self.n = n if side[0] > side[1] else -n
        self.e = np.arange(0, 3.8, D)
        G = (self.C[:, None, :2] + self.n[:, None] * (self.e[None, :, None] + 1e-3)).reshape(-1, 2)
        near = np.argmin(np.nan_to_num([shapely.distance(res["polys"][k], shapely.points(G)) for k in regs], nan=9), axis=0)
        self.z = np.choose(near, [np.nan_to_num(res["fn"][k](G)) for k in regs]).reshape(len(self.S), -1)
        self.w = np.cumsum(np.hypot(np.diff(self.z, axis=1, prepend=self.C[:, 2:3]), np.r_[0, np.diff(self.e)]), axis=1)

    def u_of(self, s):
        return self.len - s if self.flip else s

    def uw(self, P):
        """Plan points -> (u, w); w < 0 above the pipe, nan far away."""
        P = np.atleast_2d(np.asarray(P, float))[:, :2]
        out = np.full((len(P), 2), np.nan)
        for i, p in enumerate(P):
            v = p - self.C[:, :2]
            d = np.linalg.norm(v, axis=1)
            along = np.abs((v * self.t).sum(axis=1))           # the section that runs through the point; in the bends it is not the nearest one
            k = int(np.argmin(np.where(d < d.min() + 0.5, along, 99)))
            e = float(v[k] @ self.n[k])
            if abs(e) < 3.7 and along[k] < 0.05:
                out[i] = self.u_of(self.S[k] + float(v[k] @ self.t[k])), np.interp(e, self.e, self.w[k]) if e >= 0 else e
        return out

    def face(self, P):
        """Texture coordinates of a triangle of the slope, None when it lies outside the strip."""
        q = self.uw(P)
        if (not np.isfinite(q).all() or np.ptp(q[:, 0]) > 1.2 or (q[:, 0] < self.u0 + 0.01).any() or (q[:, 0] > self.u1 - 0.01).any()
                or (q[:, 1] < -0.06).any() or (q[:, 1] > self.w1 - 0.02).any()):
            return None
        return np.column_stack([(q[:, 0] - self.u0) / (self.u1 - self.u0), 1 - np.maximum(q[:, 1], 0.002) / self.w1])

    def grid(self, px=None):
        """Plan position and height of every pixel of the strip."""
        px = px or self.px
        u, w = np.meshgrid(self.u0 + (np.arange(int(round((self.u1 - self.u0) * px))) + 0.5) / px, (np.arange(int(round(self.w1 * px))) + 0.5) / px)
        s = self.len - u[0] if self.flip else u[0]
        i = np.clip((s - self.S[0]) / D, 0, len(self.S) - 1.001)
        k, f = i.astype(int), i - i.astype(int)
        e = np.column_stack([np.interp(w[:, 0], self.w[a] * (1 - g) + self.w[a + 1] * g, self.e) for a, g in zip(k, f)])
        C = np.column_stack([np.interp(s, self.S, self.C[:, j]) for j in range(3)])
        n = np.column_stack([np.interp(s, self.S, self.n[:, j]) for j in range(2)])
        n /= np.linalg.norm(n, axis=1)[:, None]
        z = cv2.remap(self.z.astype(np.float32), (e / D).astype(np.float32), np.broadcast_to(i, w.shape).astype(np.float32), cv2.INTER_LINEAR)
        return np.dstack([C[None, :, :2] + n[None] * e[..., None], z])
