"""Small drawing kit for painted walls: smooth closed shapes and tapered lines with sharp edges, drawn at 3x size and reduced."""
from __future__ import annotations

import cv2
import numpy as np

SS = 3


def curve(P, closed=True, n=10, sharp=52):
    """Smooth line through the points (Catmull-Rom); corners sharper than `sharp` degrees stay corners."""
    P = np.array(P, float)
    m = len(P)
    if m < 3:
        return P
    g = lambda i: P[i % m] if closed else P[min(max(i, 0), m - 1)]
    corner = np.zeros(m, bool)
    for i in range(m):
        if not closed and i in (0, m - 1):
            corner[i] = True
            continue
        a, b = g(i) - g(i - 1), g(i + 1) - g(i)
        c = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
        corner[i] = np.degrees(np.arccos(np.clip(c, -1, 1))) > sharp
    out = []
    for i in range(m if closed else m - 1):
        a, b = g(i), g(i + 1)
        L = np.linalg.norm(b - a)

        def tangent(j, q):
            if corner[j % m]:
                return b - a
            u, v = g(j) - g(j - 1), g(j + 1) - g(j)
            lu, lv = np.linalg.norm(u) + 1e-9, np.linalg.norm(v) + 1e-9
            t = u / lu * lv + v / lv * lu
            return t / (np.linalg.norm(t) + 1e-9) * L
        ta, tb = tangent(i, 0), tangent(i + 1, 1)
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        out.append((2 * t ** 3 - 3 * t ** 2 + 1) * a + (t ** 3 - 2 * t ** 2 + t) * ta + (-2 * t ** 3 + 3 * t ** 2) * b + (t ** 3 - t ** 2) * tb)
    if not closed:
        out.append(P[-1:])
    return np.vstack(out)


class Wall:
    def __init__(self, img, seed=21):
        self.h, self.w = img.shape[:2]
        self.c = cv2.resize(img.astype(np.float32), None, fx=SS, fy=SS, interpolation=cv2.INTER_CUBIC)
        self.rng = np.random.default_rng(seed)
        self.yy, self.xx = np.mgrid[0:self.h * SS, 0:self.w * SS].astype(np.float32) / SS

    def mask(self, P, smooth=True):
        Q = curve(P) if smooth else np.array(P, float)
        m = np.zeros((self.h * SS, self.w * SS), np.uint8)
        cv2.fillPoly(m, [np.round(Q * SS * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
        return m

    def line_mask(self, P, w0, w1=None, smooth=True, mid=None):
        """Line whose width goes from w0 over mid to w1."""
        Q = curve(P, False) if smooth else np.array(P, float)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
        t = np.linspace(0, s[-1], max(int(s[-1] / 2), 2))
        Q = np.column_stack([np.interp(t, s, Q[:, k]) for k in (0, 1)])
        w1 = w0 if w1 is None else w1
        w = np.interp(t / s[-1], [0, .5, 1], [w0, (w0 + w1) / 2 if mid is None else mid, w1]) / 2
        d = np.gradient(Q, axis=0)
        d /= np.linalg.norm(d, axis=1)[:, None] + 1e-9
        n = np.column_stack([-d[:, 1], d[:, 0]]) * w[:, None]
        m = np.zeros((self.h * SS, self.w * SS), np.uint8)
        cv2.fillPoly(m, [np.round(np.vstack([Q + n, (Q - n)[::-1]]) * SS * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
        for q, r in ((Q[0], w[0]), (Q[-1], w[-1])):
            if r > .8:
                cv2.circle(m, tuple(np.round(q * SS * 16).astype(int)), int(r * SS * 16), 255, -1, cv2.LINE_AA, 4)
        return m

    def put(self, m, col, a=1.0):
        """col: BGR or a picture of the full size. Works only on the part that the mask covers."""
        x, y, w, h = cv2.boundingRect(m)
        if not w:
            return
        s = np.s_[y:y + h, x:x + w]
        k = (m[s].astype(np.float32) / 255 * a)[..., None]
        col = np.asarray(col, np.float32)
        self.c[s] = self.c[s] * (1 - k) + (col[s] if col.ndim == 3 else col) * k

    def fill(self, P, col, a=1.0, smooth=True):
        self.put(self.mask(P, smooth), col, a)

    def line(self, P, col, w0, w1=None, mid=None, smooth=True, a=1.0):
        self.put(self.line_mask(P, w0, w1, smooth, mid), col, a)

    def soft(self, P, col, blur, a=1.0, inside=None):
        """Airbrushed spot, kept inside a mask."""
        m = cv2.GaussianBlur(self.mask(P), (0, 0), blur * SS)
        if inside is not None:
            m = cv2.multiply(m, inside, scale=1 / 255)
        self.put(m, col, a)

    def ramp(self, stops, axis="y"):
        """Picture of a colour ramp: [(position, BGR), ...]."""
        t = self.yy if axis == "y" else self.xx
        p = [s[0] for s in stops]
        return np.stack([np.interp(t, p, [s[1][k] for s in stops]) for k in range(3)], axis=2).astype(np.float32)

    def rim(self, m, width):
        """1 at the edge of the mask, 0 deeper than width."""
        d = cv2.distanceTransform((m > 127).astype(np.uint8), cv2.DIST_L2, 5) / SS
        k = np.clip(1 - d / width, 0, 1)
        return k * k * (3 - 2 * k)

    def done(self, grain=1.7):
        r = cv2.resize(self.c, (self.w, self.h), interpolation=cv2.INTER_AREA)
        n = cv2.GaussianBlur(self.rng.normal(0, 1, (self.h, self.w)).astype(np.float32), (0, 0), .9)
        b = cv2.GaussianBlur(self.rng.normal(0, 1, (self.h, self.w)).astype(np.float32), (0, 0), 14)
        return np.clip(r + (n / n.std() * grain + b / b.std() * grain * .8)[..., None], 0, 255)
