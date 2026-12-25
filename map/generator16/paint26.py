"""Small drawing kit for the murals of 2026. Everything is drawn from shapes given in metres on the wall: s along it, z above the
ground. No photograph goes into the result, the photos of 2026 (list in map/REFERENCES.md) were only looked at and measured."""
import cv2
import numpy as np
from shapely.geometry import LineString

PX = 4096 / 14.0                 # px per metre, the scale of the wall atlas (wall16.PX)
Z1 = (672 - 14) / PX             # top of the canvas


COOL = (np.array([.99, .985, .955], np.float32), np.array([8, 3, 0], np.float32))
WARM = (np.array([.955, .985, .995], np.float32), np.array([0, 1, 2], np.float32))
GREY = [*COOL]                   # how a plain number becomes a grey: bluish or warm paint


def rgb(c):
    """'#rrggbb' or a grey level 0..255 (cool grey, like the monochrome portraits) -> BGR"""
    if isinstance(c, str):
        return np.array([int(c[i:i + 2], 16) for i in (5, 3, 1)], np.float32)
    if np.isscalar(c):
        return GREY[0] * c + GREY[1]
    return np.asarray(c, np.float32)


def curve(P, closed=False, n=14):
    """Catmull-Rom curve through the points."""
    P = np.asarray(P, float)
    if len(P) < 3:
        return P
    Q = np.vstack([P[-1:], P, P[:2]]) if closed else np.vstack([2 * P[:1] - P[1:2], P, 2 * P[-1:] - P[-2:-1]])
    u = (np.arange(n) / n)[:, None]
    R = [0.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u ** 2 + (3 * b - a - 3 * c + d) * u ** 3)
         for a, b, c, d in zip(Q, Q[1:], Q[2:], Q[3:])]
    return np.vstack(R + ([] if closed else [P[-1:]]))


def ell(c, rx, ry=None, rot=0.0, n=40, a0=0.0, a1=360.0):
    ry = rx if ry is None else ry
    t = np.radians(np.linspace(a0, a1, n, endpoint=abs(a1 - a0) < 359.9))
    r = np.radians(rot)
    x, y = rx * np.cos(t), ry * np.sin(t)
    return np.column_stack([c[0] + x * np.cos(r) - y * np.sin(r), c[1] + x * np.sin(r) + y * np.cos(r)])


class Canvas:
    def __init__(self, s0, s1, bg=60, seed=1):
        self.s0, self.w, self.h = s0, int(round((s1 - s0) * PX)), 658
        self.im = np.zeros((self.h, self.w, 3), np.float32) + rgb(bg)
        self.rng = np.random.default_rng(seed)
        self.clip = None                                     # polygon list that limits all drawing

    def px(self, P):
        P = np.atleast_2d(np.asarray(P, float))
        return np.column_stack([(P[:, 0] - self.s0) * PX, (Z1 - P[:, 1]) * PX])

    def _box(self, Q, pad):
        x0, y0 = np.floor(Q.min(axis=0) - pad).astype(int)
        x1, y1 = np.ceil(Q.max(axis=0) + pad).astype(int) + 1
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, self.w), min(y1, self.h)
        return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None

    def _mask(self, polys, b, soft, stroke=None):
        x0, y0, x1, y1 = b
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        L = [np.round((q - [x0 + 0.5, y0 + 0.5]) * 16).astype(np.int32) for q in polys]
        if stroke is None:
            cv2.fillPoly(m, L, 255, cv2.LINE_AA, 4)
        else:
            for q, w in zip(L, stroke):
                cv2.polylines(m, [q], False, 255, max(1, int(round(w))), cv2.LINE_AA, 4)
        m = m.astype(np.float32) / 255
        if soft > 0:
            m = cv2.GaussianBlur(m, (0, 0), soft * PX, borderType=cv2.BORDER_CONSTANT)
        if self.clip is not None:
            k = np.zeros(m.shape, np.uint8)
            cv2.fillPoly(k, [np.round((self.px(q) - [x0 + 0.5, y0 + 0.5]) * 16).astype(np.int32) for q in self.clip], 255, cv2.LINE_AA, 4)
            m = m * (k.astype(np.float32) / 255)
        return m

    def _put(self, m, b, col, a):
        x0, y0, x1, y1 = b
        r = self.im[y0:y1, x0:x1]
        m = (m * a)[..., None]
        r[:] = r * (1 - m) + col * m

    def fill(self, P, col, soft=0.0015, a=1.0):
        """Flat field. soft = blur of the edge in metres."""
        Q = self.px(P)
        b = self._box(Q, 3 * soft * PX + 2)
        if b:
            self._put(self._mask([Q], b, soft), b, rgb(col), a)

    def grad(self, P, c0, p0, c1, p1, soft=0.0015, a=1.0, mid=None):
        """Field with a colour passing from c0 at p0 to c1 at p1 (mid in between)."""
        Q = self.px(P)
        b = self._box(Q, 3 * soft * PX + 2)
        if not b:
            return
        q0, q1 = self.px(p0)[0], self.px(p1)[0]
        d = q1 - q0
        X, Y = np.meshgrid(np.arange(b[0], b[2]), np.arange(b[1], b[3]))
        t = np.clip(((X - q0[0]) * d[0] + (Y - q0[1]) * d[1]) / (d @ d), 0, 1)[..., None].astype(np.float32)
        c0, c1 = rgb(c0), rgb(c1)
        col = c0 * (1 - t) + c1 * t if mid is None else np.where(t < 0.5, c0 * (1 - 2 * t) + rgb(mid) * 2 * t, rgb(mid) * (2 - 2 * t) + c1 * (2 * t - 1))
        self._put(self._mask([Q], b, soft), b, col, a)

    def line(self, P, w, col, soft=0.0012, a=1.0, taper=None):
        """Stroke, w in metres. taper = (w0, w1): variable width from the start to the end (0 = pointed), widest w in the middle."""
        P = np.asarray(P, float)
        if taper is None:
            Q = self.px(P)
            b = self._box(Q, w * PX / 2 + 3 * soft * PX + 3)
            if b:
                self._put(self._mask([Q], b, soft, [w * PX]), b, rgb(col), a)
            return
        d = np.gradient(P, axis=0)
        d /= np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
        n = np.column_stack([-d[:, 1], d[:, 0]])
        t = np.linspace(0, 1, len(P))
        r = np.where(t < 0.5, taper[0] + (w - taper[0]) * np.sin(np.pi * t), taper[1] + (w - taper[1]) * np.sin(np.pi * t)) / 2
        self.fill(np.vstack([P + n * r[:, None], (P - n * r[:, None])[::-1]]), col, soft, a)

    def glow(self, c, rx, ry, col, a=1.0, rot=0.0):
        """Airbrush spot: a gaussian of the given half axes."""
        q = self.px([c])[0]
        r = 2.6 * max(rx, ry) * PX
        b = self._box(np.array([q - r, q + r]), 0)
        if not b:
            return
        X, Y = np.meshgrid(np.arange(b[0], b[2]) - q[0], q[1] - np.arange(b[1], b[3]))
        t = np.radians(rot)
        u, v = (X * np.cos(t) + Y * np.sin(t)) / (rx * PX), (-X * np.sin(t) + Y * np.cos(t)) / (ry * PX)
        m = np.exp(-0.5 * (u * u + v * v) * 1.6).astype(np.float32)
        if self.clip is not None:
            k = np.zeros(m.shape, np.uint8)
            cv2.fillPoly(k, [np.round((self.px(p) - [b[0] + 0.5, b[1] + 0.5]) * 16).astype(np.int32) for p in self.clip], 255, cv2.LINE_AA, 4)
            m = m * (k.astype(np.float32) / 255)
        self._put(m, b, rgb(col), a)

    def band_mask(self, L, w, d=(0, 0), soft=.001):
        """Straight bands with cut ends and sharp corners along the polylines L, all together as one mask of the canvas."""
        m = np.zeros((self.h, self.w), np.uint8)
        for q in L:
            g = LineString(np.asarray(q) + np.asarray(d)).buffer(w / 2, cap_style="flat", join_style="mitre", mitre_limit=3)
            for r in getattr(g, "geoms", [g]):
                t = np.zeros_like(m)
                cv2.fillPoly(t, [np.round((self.px(np.array(k.coords)) - .5) * 16).astype(np.int32) for k in [r.exterior, *r.interiors]], 255, cv2.LINE_AA, 4)
                m = np.maximum(m, t)
        return cv2.GaussianBlur(m, (0, 0), soft * PX).astype(np.float32)[..., None] / 255

    def tones(self, T, s0, z0, step, a=1.0, soft=0.03):
        """Soft shading through tones noted at the points of a coarse grid (rows from the top, first point s0, z0)."""
        T = np.array([[float(v) for v in r.split()] for r in T], np.float32)
        s, z = self.grid()
        G = cv2.remap(T, ((s - s0) / step).astype(np.float32), ((z0 - z) / step).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        G = cv2.GaussianBlur(G, (0, 0), soft * PX)[..., None]
        k = np.zeros((self.h, self.w), np.uint8)
        cv2.fillPoly(k, [np.round(self.px(q) * 16).astype(np.int32) for q in self.clip], 255, cv2.LINE_AA, 4)
        k = k.astype(np.float32)[..., None] / 255 * a
        self.im = self.im * (1 - k) + (G * GREY[0] + GREY[1]) * k

    def grid(self):
        return np.meshgrid(self.s0 + (np.arange(self.w) + .5) / PX, Z1 - (np.arange(self.h) + .5) / PX)

    def ball(self, c, r, hi=215, lo=70, ry=None, rot=0.0, rim=None):
        """Painted bead: light from the upper left."""
        P = ell(c, r, ry, rot)
        ry = r if ry is None else ry
        self.fill(P, lo)
        old = self.clip
        self.clip = [P] if old is None else old
        self.glow((c[0] - 0.12 * r, c[1] + 0.15 * ry), r * 0.75, ry * 0.75, hi, 0.95, rot)
        self.glow((c[0] - 0.3 * r, c[1] + 0.35 * ry), r * 0.3, ry * 0.3, min(255, hi + 30), 0.7, rot)
        self.clip = old
        if rim is not None:
            self.line(np.vstack([P, P[:1]]), 0.006, rim, 0.001)


def ball_row(c, B, hi, lo):
    for x, z, r in B:
        c.line(ell((x, z), r * 1.04), .010, 24, .003, .7)
        c.ball((x, z), r, hi, lo)


def trunk(c, s0, s1, marks, base=196, dark=50, lean=0.0, z0=-0.02, z1=1.75, side=0.0, fine=26, w=0.045):
    """Birch: light middle, dark airbrushed edges, black marks [(s, z, half width)], thin horizontal scratches."""
    m = (s0 + s1) / 2
    W = s1 - s0
    e = lambda z: lean * (z - 0.85)
    P = [(s0 + e(z0), z0), (s0 + e(z1), z1), (s1 + e(z1), z1), (s1 + e(z0), z0)]
    c.fill(P, dark, 0.002)
    old, c.clip = c.clip, [np.array(P)]
    for z in np.arange(z0, z1 + 0.1, 0.12):
        k = 1 + 0.06 * c.rng.normal()
        c.glow((m + (side + .06) * W + e(z), z), W * 0.33, 0.16, min(base * k + 14, 236), 0.66)
    for _ in range(int(fine * W / 0.3)):
        z, x = c.rng.uniform(z0, z1), c.rng.uniform(s0, s1)
        l = c.rng.uniform(0.02, 0.10)
        y = z + c.rng.normal(0, 0.004)
        c.line([(x + e(z), z), (x + l + e(z), y)], 0.0035, dark * 0.75 if c.rng.random() < 0.7 else 225, 0.0012, 0.45)
    for x, z, r in marks:
        birch_mark(c, x, z, r)
    c.clip = old


def birch_mark(c, x, z, r, col=22):
    """Black scar: a drop with frayed ends."""
    g = c.rng
    n = 9
    t = np.linspace(-1, 1, n)
    up = np.sqrt(np.maximum(1 - np.abs(t) ** 1.7, 0)) * r * 0.36 * (1 + 0.16 * g.normal(size=n))
    dn = -np.sqrt(np.maximum(1 - np.abs(t) ** 1.3, 0)) * r * 0.26 * (1 + 0.3 * g.normal(size=n))
    tl = g.normal(0, 0.10) * r
    P = np.vstack([np.column_stack([x + t * r, z + up + t * tl]), np.column_stack([x + t[::-1] * r, z + dn[::-1] + t[::-1] * tl])])
    c.glow((x, z), r * 0.9, r * 0.5, 70, 0.5)
    c.fill(curve(P, True, 5), col, 0.0022, 0.96)
    for _ in range(3):
        a = g.uniform(-1, 1)
        c.line([(x + a * r * 0.6, z + g.normal(0, 0.1) * r), (x + a * r * 0.6 + np.sign(a) * r * g.uniform(0.5, 1.0), z + g.normal(0, 0.16) * r)],
               0.006, col, 0.0016, 0.7, taper=(0.004, 0.0))
