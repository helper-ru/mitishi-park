"""QA23: what stands round the park, modelled after the photographs.

North-east: black park fence, hedge, street with parked cars, the nine-storey brick house of two sections and the
five-storey houses (fk_sajt_18, 20, 26, ya_pano_03). South: the rides of the park of culture (ya_pano_02, v2_153, v2_123, v2_198): Ferris wheel
with round cabins, stalls with pointed roofs, striped tent, mast, the caterpillar round the red apple, green rail along the asphalt.
North-west: three black pylons at the fork of the paths and low path lights (fk_sajt_28, 29).
Directions are measured in the photographs, distances in the aerial view (+-5 m). The pictures of the houses are drawn here, no pixel is taken
from a photograph.

    python surround23.py        draws the textures again"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TEX = HERE.parent / "textures"
PAL = dict(white=(232, 232, 228), grey=(150, 152, 152), dark=(62, 64, 68), black=(24, 25, 27), blue=(38, 92, 178), red=(196, 34, 36), orange=(236, 122, 32),
           yellow=(246, 196, 44), green=(44, 138, 74), teal=(38, 150, 150), brown=(112, 74, 50), wood=(168, 122, 80), concrete=(168, 166, 160), sky=(104, 178, 222),
           purple=(118, 66, 150), pink=(226, 92, 142), glass=(46, 58, 70), chrome=(190, 194, 198), beige=(206, 190, 160), cream=(238, 226, 196), tyre=(30, 30, 31),
           lamp=(250, 246, 226), carred=(140, 24, 28), carblue=(38, 58, 98), carsilver=(176, 180, 184), carwhite=(236, 238, 240), carblack=(30, 32, 36), brick=(184, 128, 96),
           lime=(120, 190, 60), navy=(30, 50, 100), roof=(104, 108, 112), curb=(186, 184, 178))
NAMES = list(PAL)


# ---- textures ----------------------------------------------------------------------------------------------------------------

def _save(name, im, q=88):
    from PIL import Image
    Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).save(TEX / name, quality=q, optimize=True)
    print(name, (TEX / name).stat().st_size // 1024, "KB")


def _noise(rng, h, w, s, a):
    import cv2
    n = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), s)
    return n / max(n.std(), 1e-6) * a


def palette():
    """8 x 4 fields of 64 pixels, a little dirt, darker to the foot of each field."""
    rng = np.random.default_rng(3)
    im = np.zeros((256, 512, 3), np.float32)
    for i, n in enumerate(NAMES):
        r, c = divmod(i, 8)
        g = 1.04 - .16 * (np.arange(64) / 63)[:, None, None]
        im[r * 64:r * 64 + 64, c * 64:c * 64 + 64] = np.array(PAL[n], np.float32) * g + _noise(rng, 64, 64, 2, 2.0)[..., None]
    _save("qa23_palette.jpg", im, 92)


class Wall:
    """Drawing of a facade, S pixels per metre, y from the foot of the wall."""
    def __init__(self, w, h, S, base, rng, seams=0, k=2):
        self.k, self.S, self.w, self.h, self.rng = k, S * k, w, h, rng
        W, H = int(round(w * S * k)), int(round(h * S * k))
        im = np.ones((H, W, 3), np.float32) * np.array(base, np.float32)
        im *= (1 + _noise(rng, H, W, 1.2, .020) + _noise(rng, H, W, 9, .015) + _noise(rng, H // 1, W, 60, .012))[..., None]
        course = np.sin(np.arange(H) / (S * k) * 2 * math.pi / .225)                      # three courses of brick, just visible
        im *= (1 + .020 * np.sign(course) * (np.abs(course) > .8))[:, None, None]
        if seams:
            for y in np.arange(0, h, seams):
                a = int((h - y) * S * k)
                im[max(a - 2, 0):a + 1] *= .90
        self.im = im

    def rect(self, x0, y0, x1, y1, col, a=1.0):
        S, H = self.S, self.im.shape[0]
        q = self.im[max(int(round(H - y1 * S)), 0):int(round(H - y0 * S)), max(int(round(x0 * S)), 0):int(round(x1 * S))]
        q[:] = q * (1 - a) + np.array(col, np.float32) * a
        return q

    def glass(self, x0, y0, x1, y1):
        """Pane: reflected sky above, dark room below, sometimes a curtain."""
        r = self.rng
        q = self.rect(x0, y0, x1, y1, (58, 68, 80))
        n = q.shape[0]
        if not n:
            return
        g = np.linspace(1, 0, n)[:, None, None]
        q += g * np.array((58, 70, 84), np.float32) * r.uniform(.3, 1.15)
        if r.random() < .42:
            c = np.array((206, 202, 192) if r.random() < .7 else (190, 164, 130), np.float32)
            m = int(q.shape[1] * r.uniform(.25, .55))
            f = 1 - .10 * np.abs(np.sin(np.arange(m) * .9))[None, :, None]
            q[:, :m] = q[:, :m] * .35 + c * f * .62
            if r.random() < .5:
                q[:, -m:] = q[:, -m:] * .35 + c * f * .62

    def window(self, x, y, w, h, parts=2, frame=(236, 236, 232), sill=True):
        self.rect(x - .10, y - .06, x + w + .10, y + h + .10, (0, 0, 0), .16)               # reveal
        self.rect(x, y, x + w, y + h, frame)
        d = w / parts
        for i in range(parts):
            self.glass(x + i * d + .055, y + .06, x + (i + 1) * d - .055, y + h - .06)
        if parts > 1:                                                                       # vent light
            self.rect(x + (parts - 1) * d, y + h * .70, x + w, y + h * .70 + .05, frame)
        self.rect(x, y + h - .10, x + w, y + h, (0, 0, 0), .30)
        if sill:
            self.rect(x - .08, y - .09, x + w + .08, y - .02, (190, 190, 186))
            self.rect(x - .02, y - .55, x + w + .02, y - .10, (0, 0, 0), .05)

    def loggia(self, x, y, w, h):
        """Glazed loggia: parapet of panels or boards, wooden or white frames above."""
        r = self.rng
        col = np.array([(214, 214, 208), (196, 200, 204), (222, 214, 194), (178, 190, 178), (206, 200, 190), (160, 172, 186), (198, 170, 144)][r.choice(7, p=[.30, .2, .16, .08, .14, .06, .06])], np.float32)
        p = y + h * .44
        self.rect(x, y, x + w, p, col)
        if r.random() < .5:
            for q in np.arange(x + .18, x + w - .05, .18):                                  # boards
                self.rect(q, y, q + .025, p, (0, 0, 0), .16)
        else:
            for q in np.linspace(x, x + w, 4)[1:-1]:
                self.rect(q, y, q + .03, p, (0, 0, 0), .22)
        self.rect(x, p - .05, x + w, p + .03, col * .82)
        frame = [(238, 238, 236), (126, 98, 72), (210, 206, 196), (120, 132, 124)][r.choice(4, p=[.52, .2, .2, .08])]
        self.rect(x, p + .03, x + w, y + h, frame)
        n = int(r.choice([4, 5, 6]))
        d = w / n
        for i in range(n):
            self.glass(x + i * d + .04, p + .09, x + (i + 1) * d - .04, y + h - .08)
        self.rect(x, y + h - .16, x + w, y + h, (0, 0, 0), .34)                              # shade of the slab above
        self.rect(x, y - .16, x + w, y, (92, 88, 84))                                       # slab

    def dirt(self, top=.9):
        import cv2
        H, W = self.im.shape[:2]
        st = cv2.GaussianBlur(self.rng.normal(0, 1, (1, W)).astype(np.float32), (0, 0), 4)
        f = np.clip(np.linspace(1.4, 0, H), 0, 1)[:, None] * np.clip(st, 0, 3) * .05 * top
        g = np.clip(1 - np.linspace(H / self.S, 0, H) / 1.6, 0, 1)[:, None] * .16
        self.im *= (1 - f - g)[..., None]

    def done(self):
        import cv2
        return cv2.resize(self.im, None, fx=1 / self.k, fy=1 / self.k, interpolation=cv2.INTER_AREA)


H9 = dict(w=22.5, side=14.0, h=29.6, f0=2.35, fh=2.80, cols=((4.3, 5.3), (10.35, 5.6)))         # the nine-storey house, metres; cols: x and width of the loggias
H5 = dict(w=31.0, h=17.0, f0=1.5, fh=3.05)


def houses():
    """qa23_house9.jpg: section A, section B, end wall, side by side; qa23_house5.jpg: 31 m of a five-storey house."""
    brick, S = (186, 130, 98), 34
    out = []
    for sec in (0, 1):
        r = np.random.default_rng(90 + sec)
        W = Wall(H9["w"], H9["h"], S, brick, r, 2.8)
        W.rect(0, 0, H9["w"], 1.0, (150, 146, 140))                                         # plinth
        W.rect(0, H9["h"] - .35, H9["w"], H9["h"], (138, 128, 120))                          # flashing
        for x in np.arange(2.2, H9["w"], 4.4):                                              # vents of the loft
            W.rect(x, H9["h"] - 1.75, x + .28, H9["h"] - 1.40, (52, 44, 40))
        for f in range(9):
            y = H9["f0"] - .85 + f * H9["fh"]
            for x, w in H9["cols"]:
                if f:
                    W.loggia(x, y + .10, w, 2.50)
                else:
                    W.window(x + .5, y + .9, 1.5, 1.45), W.window(x + w - 2.0, y + .9, 1.5, 1.45)
            for x in ((1.35,) if sec == 0 else (.75, 2.45)):
                W.window(x, y + .9, 1.15, 1.45, 1 if sec else 2)
        W.dirt()
        out.append(W.done())
    r = np.random.default_rng(95)
    W = Wall(H9["side"], H9["h"], S, brick, r, 2.8)
    W.rect(0, 0, H9["side"], 1.0, (150, 146, 140)), W.rect(0, H9["h"] - .35, H9["side"], H9["h"], (138, 128, 120))
    for f in range(9):
        y = H9["f0"] - .85 + f * H9["fh"]
        W.window(6.3, y + .9, 1.3, 1.45)
        if f:
            W.loggia(.25, y + .10, 1.9, 2.5)
    W.dirt()
    out.append(W.done())
    h = min(o.shape[0] for o in out)
    im = np.hstack([o[-h:] for o in out])
    import cv2
    _save("qa23_house9.jpg", cv2.resize(im, (2048, 1024), interpolation=cv2.INTER_AREA), 86)
    r = np.random.default_rng(97)
    W = Wall(H5["w"], H5["h"], 33, (196, 170, 140), r)
    W.rect(0, 0, H5["w"], .9, (142, 138, 132))
    W.rect(0, H5["h"] - .55, H5["w"], H5["h"], (222, 214, 200)), W.rect(0, H5["h"] - .68, H5["w"], H5["h"] - .55, (0, 0, 0), .25)
    W.rect(0, H5["f0"] + H5["fh"] - .55, H5["w"], H5["f0"] + H5["fh"] - .35, (220, 212, 198))
    for f in range(5):
        y = H5["f0"] + f * H5["fh"]
        for i in range(10):
            x = .85 + i * 3.1
            if f and i in (2, 7):                                                           # balcony with a door
                W.window(x - .1, y - .45, .85, 2.15, 1), W.window(x + .95, y + .25, 1.05, 1.45, 1)
                W.rect(x - .55, y - .55, x + 2.35, y - .42, (120, 116, 110))
                W.rect(x - .5, y - .42, x + 2.3, y + .50, [(204, 200, 190), (160, 176, 170), (196, 180, 150)][int(r.integers(3))], .92)
            else:
                W.window(x, y + .25, 1.45, 1.55)
    W.dirt()
    _save("qa23_house5.jpg", cv2.resize(W.done(), (1024, 512), interpolation=cv2.INTER_AREA), 86)


# ---- geometry ----------------------------------------------------------------------------------------------------------------

class Kit:
    """Collects coloured parts, one mesh with the palette texture."""
    def __init__(self, bs, name, c, smooth=35, z=0.0):
        self.bs, self.name, self.c, self.smooth, self.z = bs, name, c, smooth, z
        self.V, self.F, self.UV, self.rng = [], [], [], np.random.default_rng(len(name) * 7)

    def add(self, v, f, col, out=None):
        """out: centre of a convex part, its faces are turned to look away from it"""
        v = np.asarray(v, float)
        i = NAMES.index(col)
        r, c = divmod(i, 8)
        lo, hi = v[:, 2].min(), max(v[:, 2].max(), v[:, 2].min() + .05)
        o = len(self.V)
        for q in f:
            q = list(q)
            if out is not None and len(q) > 2:
                n = np.cross(v[q[1]] - v[q[0]], v[q[2]] - v[q[0]])
                if n @ n < 1e-12 and len(q) > 3:
                    n = np.cross(v[q[2]] - v[q[0]], v[q[3]] - v[q[0]])
                if n @ (v[q].mean(0) - np.asarray(out, float)) < 0:
                    q = q[::-1]
            self.F.append(tuple(o + k for k in q))
            for j, k in enumerate(q):
                self.UV.append(((c + .3 + .4 * (j % 2)) / 8, 1 - (r + .85 - .70 * (v[k, 2] - lo) / (hi - lo)) / 4))
        self.V += [tuple(p) for p in v]
        return self

    def box(self, x, y, z, sx, sy, sz, col, rot=0.0):
        v, f = self.bs.box(x, y, z, sx, sy, sz, rot)
        return self.add(v, f, col, np.mean(v, 0))

    def bar(self, a, b, r, col, n=5):
        v, f = self.bs.tube([a, b], r, n)
        return self.add(v, f, col)

    def pipe(self, P, r, col, n=5):
        v, f = self.bs.tube(P, r, n)
        return self.add(v, f, col)

    def cone(self, x, y, z, r, h, cols, n=8, r1=0.0, turn=0.0):
        """Pyramid or cut cone; cols: one colour or several that go round."""
        cols = [cols] if isinstance(cols, str) else cols
        a = turn + np.arange(n + 1) * 2 * math.pi / n
        ctr = (x, y, z + h * .3)
        for i in range(n):
            p = [(x + r * math.cos(a[i]), y + r * math.sin(a[i]), z), (x + r * math.cos(a[i + 1]), y + r * math.sin(a[i + 1]), z)]
            if r1 > 0:
                p += [(x + r1 * math.cos(a[i + 1]), y + r1 * math.sin(a[i + 1]), z + h), (x + r1 * math.cos(a[i]), y + r1 * math.sin(a[i]), z + h)]
            else:
                p += [(x, y, z + h)]
            self.add(p, [tuple(range(len(p)))], cols[i % len(cols)], ctr)
        if r1 > 0:
            self.add([(x + r1 * math.cos(q), y + r1 * math.sin(q), z + h) for q in a[:-1]], [tuple(range(n))], cols[0], (x, y, z))
        return self

    def ball(self, x, y, z, r, col, n=10, m=6, sz=1.0, neck=0.0, cols=None):
        """Ball; neck pulls the lower half down to a point like a balloon."""
        t, h = np.arange(n) * 2 * math.pi / n, np.linspace(-math.pi / 2, math.pi / 2, m + 1)
        P = [[(x + r * math.cos(b) * (1 - neck * .25 * (b < 0) * abs(math.sin(b))) * math.cos(a), y + r * math.cos(b) * (1 - neck * .25 * (b < 0) * abs(math.sin(b))) * math.sin(a),
               z + sz * r * math.sin(b) * (1 + neck * (b < 0) * abs(math.sin(b)))) for a in t] for b in h]
        for j in range(n):
            v, f = [], []
            for i in range(m):
                k = len(v)
                q = [P[i][j], P[i][(j + 1) % n], P[i + 1][(j + 1) % n], P[i + 1][j]]
                q = q[1:] if i == 0 else q[:3] if i == m - 1 else q
                v += q
                f.append(tuple(range(k, k + len(q))))
            self.add(v, f, cols[j % len(cols)] if cols else col, (x, y, z))
        return self

    def done(self, mode="none"):
        v, inv = np.unique(np.round(np.array(self.V), 4), axis=0, return_inverse=True)      # joined, so that round parts are shaded round
        F, UV, i, seen = [], [], 0, set()
        inv = np.asarray(inv).ravel()
        for f in self.F:
            q = [int(inv[k]) for k in f]
            if len(set(q)) == len(q) and frozenset(q) not in seen:                          # no face twice, Blender would drop it and lose the UVs
                seen.add(frozenset(q))
                F.append(tuple(q))
                UV += self.UV[i:i + len(f)]
            i += len(f)
        v[:, 2] += self.z
        return self.bs.make_mesh(self.name, v, F, ["palette"], collection=self.c, uv=np.array(UV), mode=mode, smooth_angle=self.smooth)


def quads(bs, name, Q, UV, mat, c):
    V = np.array(Q, float).reshape(-1, 3)
    return bs.make_mesh(name, V, [tuple(range(4 * i, 4 * i + 4)) for i in range(len(V) // 4)], [mat], collection=c, uv=np.array(UV, float).reshape(-1, 2), mode="none")


def house9(bs, t16, c, z0):
    """Two sections, the left one stands further forward (fk_sajt_18 and 26). Loggias stand out of the wall."""
    U0, U1, Us = (0, H9["w"]), (H9["w"], 2 * H9["w"]), (2 * H9["w"], 2 * H9["w"] + H9["side"])
    tot, h = Us[1], H9["h"]
    Q, UV = [], []

    def wall(a, b, u, z=(0, h), v=None):
        v = v or z
        Q.extend([[*a, z0 + z[0]], [*b, z0 + z[0]], [*b, z0 + z[1]], [*a, z0 + z[1]]])
        UV.extend([(u[0] / tot, v[0] / h), (u[1] / tot, v[0] / h), (u[1] / tot, v[1] / h), (u[0] / tot, v[1] / h)])
    xy = t16.street_xy
    K = Kit(bs, "ENV_House9_Roof", c, None, z0)
    for sec, (s0, d0, u) in enumerate(((-38.0, 138.5, U0), (-38.0 + H9["w"] + .02, 142.0, U1))):
        s1, d1 = s0 + H9["w"], d0 + H9["side"]
        wall(xy(s0, d0), xy(s1, d0), u)
        wall(xy(s1, d0), xy(s1, d1), Us), wall(xy(s1, d1), xy(s0, d1), u[::-1]), wall(xy(s0, d1), xy(s0, d0), Us[::-1])
        for f in range(1, 9):
            y = H9["f0"] - .85 + f * H9["fh"]
            for x, w in H9["cols"]:
                a, b, z = s0 + x, s0 + x + w, (y - .06, y + 2.60)
                o = 1.0
                A, B, C, D = xy(a, d0), xy(b, d0), xy(b, d0 - o), xy(a, d0 - o)
                wall(D, C, (u[0] + x, u[0] + x + w), z)                                     # front, ends, soffit, top
                wall(C, B, (u[0] + x, u[0] + x + o), z), wall(A, D, (u[0] + x + w - o, u[0] + x + w), z)
                for k, zz in ((0, z[0]), (1, z[1])):
                    P = [[*q, z0 + zz] for q in ((A, B, C, D) if k == 0 else (D, C, B, A))]
                    Q.extend(P)
                    UV.extend([((u[0] + x + .5) / tot, (y + .02) / h)] * 4)
        m, r = xy((s0 + s1) / 2, (d0 + d1) / 2), math.atan2(t16.STREET_E[1], t16.STREET_E[0])
        K.box(*m, h - .02, H9["w"] + .3, H9["side"] + .3, .22, "roof", r)
        for s in (-7, 0, 7):
            K.box(*xy((s0 + s1) / 2 + s, d0 + 7), h + .2, 2.2, 1.6, 1.5, "brick", r)
        K.bar((*xy(s0 + 7, d0 + 5), h), (*xy(s0 + 7, d0 + 5), h + 3.2), .04, "dark", 4)
    quads(bs, "ENV_House9", Q, UV, "house9", c)
    K.done()


def house5(bs, t16, name, s0, s1, d0, d1, c, z0, roof=3.2):
    """Five storeys and a hipped roof (left of the tall house in fk_sajt_26)."""
    xy, h = t16.street_xy, H5["h"]
    P = [xy(s0, d0), xy(s1, d0), xy(s1, d1), xy(s0, d1)]
    Q, UV = [], []
    for a, b in zip(P, P[1:] + P[:1]):
        L = np.linalg.norm(b - a)
        n = max(L / H5["w"], .4)
        n = round(n * 10) / 10
        Q += [[*a, z0], [*b, z0], [*b, z0 + h], [*a, z0 + h]]
        UV += [(0, 0), (n, 0), (n, 1), (0, 1)]
    quads(bs, name, Q, UV, "house5", c)
    K = Kit(bs, name + "_Roof", c, None, z0)
    o, w = .5, min(s1 - s0, d1 - d0) / 2 + .5
    lng = (s1 - s0) > (d1 - d0)
    sm, dm = (s0 + s1) / 2, (d0 + d1) / 2
    e0, e1 = ((s0 - o + w, dm), (s1 + o - w, dm)) if lng else ((sm, d0 - o + w), (sm, d1 + o - w))
    v = [[*xy(s, d), h] for s, d in ((s0 - o, d0 - o), (s1 + o, d0 - o), (s1 + o, d1 + o), (s0 - o, d1 + o))] + [[*xy(*e0), h + roof], [*xy(*e1), h + roof]]
    f = [(0, 1, 5, 4), (1, 2, 5), (2, 3, 4, 5), (3, 0, 4)] if lng else [(0, 1, 4), (1, 2, 5, 4), (2, 3, 5), (3, 0, 4, 5)]
    K.add(v, f + [(0, 1, 2, 3)], "roof", (*xy(sm, dm), h + .5))
    for t in np.linspace(.2, .8, 4):
        q = np.array(e0) * (1 - t) + np.array(e1) * t
        K.box(*xy(*q), h + roof - .5, .9, .9, 1.4, "brick")
    K.done()


def car(K, x, y, rot, col, van=False):
    """Car 4.4 m, or van 5.2 m: sections along the length, windows in glass colour."""
    #      x      w     z0    belt  roof  half width of the roof
    S = [(-2.18, .74, .42, .74, .77, .60), (-2.10, .84, .26, .90, .93, .74), (-1.70, .88, .22, .96, 1.02, .68), (-1.05, .89, .22, .95, 1.42, .60), (-.10, .89, .22, .93, 1.47, .60),
         (.55, .89, .22, .92, 1.40, .60), (1.18, .88, .22, .90, .95, .70), (1.85, .85, .24, .80, .83, .72), (2.18, .76, .40, .66, .69, .60)]
    if van:
        S = [(-2.60, .90, .35, 1.05, 2.02, .82), (-2.52, .95, .28, 1.08, 2.12, .84), (-.60, .96, .28, 1.08, 2.14, .84), (.70, .96, .28, 1.05, 2.10, .82), (1.45, .95, .28, 1.02, 1.30, .84), (2.30, .92, .30, .94, 1.0, .82), (2.55, .84, .42, .74, .77, .70)]
    cs, sn = math.cos(rot), math.sin(rot)
    R = lambda p: (x + cs * p[0] - sn * p[1], y + sn * p[0] + cs * p[1], p[2])
    ring = lambda q: [R(p) for p in ((q[0], -q[1] * .92, q[2]), (q[0], -q[1], (q[2] + q[3]) / 2), (q[0], -q[1] * .97, q[3]), (q[0], -q[5], q[4]), (q[0], q[5], q[4]), (q[0], q[1] * .97, q[3]), (q[0], q[1], (q[2] + q[3]) / 2), (q[0], q[1] * .92, q[2]))]
    ctr = R((0, 0, .6))
    for i, (a, b) in enumerate(zip(S, S[1:])):
        A, B = ring(a), ring(b)
        for j in range(8):
            k = (j + 1) % 8
            cab = max(a[4], b[4]) > 1.25 and j in (2, 4) and not (van and b[0] < .5)
            screen = j == 3 and abs(a[4] - b[4]) > .3
            K.add([A[j], B[j], B[k], A[k]], [(0, 1, 2), (0, 2, 3)], "glass" if cab or screen else "black" if j == 7 else col, ctr)
    K.add(ring(S[0]), [tuple(range(8))], col, ctr), K.add(ring(S[-1]), [tuple(range(8))], col, ctr)
    e = S[-1][0], S[0][0]
    for sg in (-1, 1):
        for wx in ((e[0] - .82), (e[1] + .80)):
            v, f = K.bs.tube([R((wx, sg * .70, .32)), R((wx, sg * .91, .32))], .32, 12)
            K.add(v, f, "tyre")
            v, f = K.bs.tube([R((wx, sg * .90, .32)), R((wx, sg * .925, .32))], .19, 8)
            K.add(v, f, "chrome")
        K.box(*R((e[0] - .06, sg * .58, S[-1][3] - .12))[:2], S[-1][3] - .14, .10, .30, .13, "lamp", rot)
        K.box(*R((e[1] + .03, sg * .62, .62))[:2], .66, .08, .24, .14, "red", rot)


def street(bs, t16, c, hedge=True):
    """Everything on the side of the street. The wall at the fence keeps the player in the park."""
    xy, z0 = t16.street_xy, -0.45
    rng = np.random.default_rng(23)
    r = math.atan2(t16.STREET_E[1], t16.STREET_E[0])
    Q, U = [], []
    for s in np.arange(-108, 108, 3.0):
        a, b = xy(s, 78.4), xy(s + 3.0, 78.4)
        Q += [[*a, z0], [*b, z0], [*b, z0 + 2.2], [*a, z0 + 2.2]]
        U += [(0, 0), (1, 0), (1, 1), (0, 1)]
    quads(bs, "ENV_Park_Fence", Q, U, "far_fence", c)
    v, f = bs.box(*xy(0, 78.5), z0 - .5, 216.0, .3, 7.0, r)
    bs.make_mesh("ENV_Park_Fence_Collision", v, f, ["invisible"], collection=c, mode="hull")
    S = np.arange(-108, 108.1, 1.0)
    prof = [(79.7, 0.0), (79.5, .45), (79.55, .85), (79.9, 1.14), (80.5, 1.20), (80.95, 1.05), (81.2, .70), (81.15, 0.0)]
    V = np.array([[*xy(s, d + rng.normal(0, .05) * (h > 0)), z0 + h + rng.normal(0, .05) * (h > 0)] for s in S for d, h in prof])
    k = len(prof)
    F = [(i * k + j, (i + 1) * k + j, (i + 1) * k + j + 1, i * k + j + 1) for i in range(len(S) - 1) for j in range(k - 1)]
    if hedge:                                                                              # QA27: "no bushes along the perimeter"
        bs.make_mesh("ENV_Hedge", V, F, ["hedge"], collection=c, mode="none", smooth_angle=60)
    K = Kit(bs, "ENV_Street_Things", c, 40, z0)
    for a, b, d in ((-108, 108, 95.55), (-108, 108, 118.25)):                                # curbs
        K.box(*xy((a + b) / 2, d), -.20, b - a, .16, .24, "curb", r)
    for s in np.arange(-105, 106, 8.0):                                                    # lane line
        v = [[*xy(s + a, 106.9 + b), -.103] for a, b in ((-1.6, -.06), (1.6, -.06), (1.6, .06), (-1.6, .06))]
        K.add(v, [(0, 1, 2, 3)], "white", (*xy(s, 106.9), -5))
    for i, s in enumerate(np.arange(-98, 100, 33.0)):                                      # street lamps, concrete poles
        a = xy(s, 94.4)
        K.cone(*a, -.2, .15, 8.6, "concrete", 8, .085)
        K.pipe([(*a, 8.3), (*xy(s, 95.0), 9.1), (*xy(s, 96.4), 9.35)], .045, "concrete")
        K.box(*xy(s, 96.7), 9.28, .28, .75, .12, "grey", r)
    K.done()
    K = Kit(bs, "ENV_Cars", c, None, z0 - .12)
    cols = ["carwhite", "carsilver", "carblack", "carwhite", "carblue", "carsilver", "carred", "grey", "carwhite", "beige"]
    n = 0
    for d, turn, s in ((97.0, 0, -88.0), (116.9, math.pi, -80.0)):
        while s < 90:
            s += rng.uniform(5.3, 6.2) if rng.random() < .72 else rng.uniform(9, 17)
            van = rng.random() < .10
            car(K, *xy(s, d + rng.uniform(-.12, .12)), r + turn + rng.normal(0, .015), cols[int(rng.integers(len(cols)))] if not van else "carwhite", van)
            n += 1
    K.done()
    house9(bs, t16, c, z0)
    house5(bs, t16, "ENV_House5_R1", 76, 148, 139, 151, c, z0)
    house5(bs, t16, "ENV_House5_R2", 6, 76, 174, 186, c, z0)
    house5(bs, t16, "ENV_House5_L1", -70, -56.5, 143, 205, c, z0)
    house5(bs, t16, "ENV_House5_L2", -150, -92, 146, 158, c, z0)
    print(f"  street: {n} parked cars")


def wheel(K, x, y, z, face, R=9.0, hub=13.6, n=18):
    """Ferris wheel: blue tower, white double spokes, coloured round cabins (ya_pano_02, fk_sajt_30)."""
    a, t = np.array([math.cos(face), math.sin(face), 0]), np.array([-math.sin(face), math.cos(face), 0])       # axle; across
    o, up = np.array([x, y, z + hub]), np.array([0, 0, 1.0])
    P = lambda q, r, off: o + (t * math.cos(q) + up * math.sin(q)) * r + a * off
    for sg in (-1, 1):
        for r_, th in ((R, .07), (R * .62, .05)):
            K.pipe([P(q, r_, sg * .55) for q in np.linspace(0, 2 * math.pi, 41)], th, "white", 5)
        for i in range(n):
            q = 2 * math.pi * i / n
            K.bar(P(q, .5, sg * .75), P(q, R, sg * .55), .045, "white" if i % 2 else "chrome", 4)
        for s in (-1, 1):                                                                  # legs
            K.bar(o + a * sg * 1.0, np.array([x, y, z]) + a * sg * 2.3 + t * s * 4.6, .19, "blue", 8)
        for h in (.30, .58, .80):
            e = 4.6 * (1 - h)
            m = np.array([x, y, z + hub * h]) + a * sg * (2.3 - 1.3 * h)
            K.bar(m - t * e, m + t * e, .09, "blue", 6)
        for h0, h1 in ((0, .30), (.30, .58), (.58, .80)):                                  # crossed stays
            for s in (-1, 1):
                p = np.array([x, y, z + hub * h0]) + a * sg * (2.3 - 1.3 * h0) + t * s * 4.6 * (1 - h0)
                q = np.array([x, y, z + hub * h1]) + a * sg * (2.3 - 1.3 * h1) - t * s * 4.6 * (1 - h1)
                K.bar(p, q, .05, "sky", 4)
    K.bar(o - a * 1.2, o + a * 1.2, .42, "blue", 12)
    cols = ["red", "red", "lime", "grey", "yellow", "sky", "orange", "green", "yellow"]
    arc = np.linspace(-math.pi / 2, math.pi / 2, 7)
    for i in range(n):                                                                     # cabins: round baskets, open above the belt (fk_sajt_30)
        q = 2 * math.pi * i / n
        p = P(q, R, 0)
        K.bar(P(q, R, -.6), P(q, R, .6), .05, "grey", 5)
        b, col = p - up * 1.35, cols[i % len(cols)]
        K.cone(b[0], b[1], b[2] - 1.02, .42, .42, col, 10, .86), K.cone(b[0], b[1], b[2] - .60, .86, .55, col, 10, 1.0)
        K.pipe([b + np.array([math.cos(w), math.sin(w), -.05]) for w in np.linspace(0, 2 * math.pi, 13)], .05, "white", 4)
        for w in range(4):
            e = np.array([math.cos(w * math.pi / 4 + face), math.sin(w * math.pi / 4 + face), 0])
            K.pipe([b + e * math.sin(v_) + up * (1.0 * math.cos(v_)) for v_ in arc], .035, col, 4)
        K.cone(b[0], b[1], b[2] + .82, .52, .24, col, 8)
        K.bar(b + up * 1.0, p, .04, "grey", 5)
    K.box(x, y, z, 11.5, 7.0, .45, "concrete", face + math.pi / 2)
    for s in (-1, 1):
        rail(K, np.array([x, y]) + t[:2] * s * 5.6 - a[:2] * 3.4, np.array([x, y]) + t[:2] * s * 5.6 + a[:2] * 3.4, z + .45, "yellow")


def rail(K, a, b, z, col, h=1.0, gap=.45, th=.030):
    """Low guard rail with uprights."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = np.linalg.norm(b - a)
    for q in (.12, h):
        K.bar((*a, z + q), (*b, z + q), th, col, 4)
    n = max(int(L / gap), 1)
    for i in range(n + 1):
        p = a + (b - a) * i / n
        m = i % 5 == 0
        K.bar((*p, z), (*p, z + h), th * (1.3 if m else .5), col, 4)


def barrier(K, P, z, col="green"):
    """Two tubes on posts every 3 m, 1 m high (fk_sajt_22 and 30)."""
    for a, b in zip(P, P[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        for q in (.50, .92):
            K.bar((*a, z + q), (*b, z + q), .032, col, 6)
        n = max(int(round(np.linalg.norm(b - a) / 3.0)), 1)
        for i in range(n + 1):
            K.cone(*(a + (b - a) * i / n), z - .05, .065, 1.07, "lime" if i % 7 == 3 else col, 8, .065)


def turrets(K, a, b, z):
    """Fence of the rides for children: turquoise turrets with pointed caps, red bars, rings between them (fk_sajt_22)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = float(np.linalg.norm(b - a))
    u = (b - a) / L
    n = int(round(L / 2.4))
    for i in range(n + 1):
        x, y = a + (b - a) * i / n
        K.cone(x, y, z, .27, .45, "navy", 8, .24), K.cone(x, y, z + .45, .20, .95, "teal", 8, .20), K.cone(x, y, z + 1.40, .27, .12, "purple", 8, .27), K.cone(x, y, z + 1.52, .27, .52, "teal" if i % 2 else "purple", 8)
        if i < n:
            for h in (.42, 1.22):
                K.bar((x, y, z + h), (*(a + (b - a) * (i + 1) / n), z + h), .045, "red", 5)
            c = a + (b - a) * (i + .5) / n
            w = np.linspace(0, 2 * math.pi, 13)
            K.pipe([(*(c + u * .36 * math.cos(t)), z + .82 + .36 * math.sin(t)) for t in w], .045, ("yellow", "orange", "lime", "pink")[i % 4], 4)
            for sg in (-1, 1):
                K.bar((*(c + u * sg * .36), z + .82), (*(c + u * sg * 1.0), z + .82), .035, "white", 4)


def spiral(K, x, y, z, h=4.2):
    """Post with yellow and orange turns and a ball (fk_sajt_22)."""
    m = 12
    for i in range(m):
        K.cone(x, y, z + h * i / m, .13, h / m, ("yellow", "orange")[i % 2], 8, .13)
    K.ball(x, y, z + h + .16, .22, "red", 8, 5)


def dome(K, x, y, z, r, col):
    """Onion dome on a drum."""
    K.cone(x, y, z, r * .8, r * .7, "red", 10, r * .8)
    prof = [(.80, .70), (1.05, 1.05), (1.0, 1.45), (.70, 1.85), (.36, 2.2), (.14, 2.6), (.03, 3.1)]
    for (r0, h0), (r1, h1) in zip(prof, prof[1:]):
        K.cone(x, y, z + r * h0, r * r0, r * (h1 - h0), col, 10, r * r1)


def stall(K, x, y, z, rot, w, d, cols, tip):
    """Stall: counter, four posts, fascia, pointed roof."""
    h = 2.35
    cs, sn = math.cos(rot), math.sin(rot)
    R = lambda a, b: (x + cs * a - sn * b, y + sn * a + cs * b)
    K.box(*R(0, d * .30), z, w * .96, d * .36, h, cols[0], rot)
    K.box(*R(0, -d * .36), z, w * .96, .30, 1.0, cols[1], rot)
    K.box(*R(0, -d * .36), z + 1.0, w * 1.0, .42, .05, "white", rot)
    for a in (-1, 1):
        K.bar((*R(a * w * .47, -d * .46), z), (*R(a * w * .47, -d * .46), z + h), .045, "white", 5)
    K.box(*R(0, 0), z + h, w * 1.08, d * 1.08, .38, cols[1], rot)
    v = [(*R(a * w * .60, b * d * .60), z + h + .38) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    m = [(*R(a * w * .20, b * d * .20), z + h + .95) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    t = (x, y, z + h + tip)
    for i in range(4):
        j = (i + 1) % 4
        K.add([v[i], v[j], m[j], m[i]], [(0, 1, 2, 3)], cols[2 + i % (len(cols) - 2)], (x, y, z + h + .2))
        K.add([m[i], m[j], t], [(0, 1, 2)], cols[2 + i % (len(cols) - 2)], (x, y, z + h + .2))
    K.ball(x, y, z + h + tip + .08, .12, "yellow", 6, 4)


def carousel(K, x, y, z, r=4.2):
    """Round carousel under a red and white tent."""
    K.cone(x, y, z, r, .35, "blue", 20, r)
    K.cone(x, y, z + .35, .9, 3.3, ["cream", "yellow"], 12, .9)
    K.cone(x, y, z + 3.55, r + .35, 1.9, ["red", "white"], 20)
    a = np.arange(41) * 2 * math.pi / 40
    for i in range(40):                                                                    # scalloped valance
        p = [(x + (r + .35) * math.cos(q), y + (r + .35) * math.sin(q)) for q in (a[i], a[i + 1])]
        m = (p[0][0] + p[1][0]) / 2, (p[0][1] + p[1][1]) / 2
        K.add([(*p[0], z + 3.56), (*p[1], z + 3.56), (*p[1], z + 3.18), (*m, z + 3.02), (*p[0], z + 3.18)], [(0, 1, 2, 3, 4)], ("white", "red")[(i // 2) % 2], (x, y, z + 3))
    for i in range(10):
        q = 2 * math.pi * i / 10
        p = x + r * .80 * math.cos(q), y + r * .80 * math.sin(q)
        K.bar((*p, z + .35), (*p, z + 3.6), .04, "yellow", 5)
        zz, col = z + 1.05 + .25 * math.sin(i * 2.2), ("white", "brown", "cream", "dark", "pink")[i % 5]
        t = q + math.pi / 2                                                                # horse: body, neck, head, legs
        d = np.array([math.cos(t), math.sin(t), 0])
        o = np.array([*p, zz])
        K.bar(o - d * .42, o + d * .38, .17, col, 7)
        K.bar(o + d * .34 + [0, 0, .06], o + d * .58 + [0, 0, .48], .09, col, 6), K.bar(o + d * .55 + [0, 0, .46], o + d * .82 + [0, 0, .33], .075, col, 6)
        for u, w in ((-.36, -.12), (-.30, .06), (.28, .16), (.34, -.04)):
            K.bar(o + d * u, o + d * (u + w) - [0, 0, .55], .035, col, 4)
    K.ball(x, y, z + 5.6, .22, "yellow", 8, 5)


def apple(K, x, y, z, face):
    """Caterpillar coaster for children: track in a loop round a big red apple (v2_153)."""
    K.ball(x, y, z + 3.2, 2.3, "red", 16, 9, .92)
    K.pipe([(x, y, z + 5.1), (x + .12, y, z + 5.7), (x + .4, y, z + 6.05)], .09, "brown", 6)
    K.add([(x + .1, y, z + 5.6), (x + .75, y + .32, z + 5.95), (x + 1.35, y, z + 5.8), (x + .75, y - .32, z + 5.7)], [(0, 1, 2, 3)], "lime", (x + .75, y, z))
    c, s = math.cos(face), math.sin(face)
    R = lambda u, w: (x + c * u - s * w, y + s * u + c * w)
    T = np.linspace(0, 2 * math.pi, 73)
    zt = lambda t: z + 1.7 + .85 * math.sin(2 * t + .6) + .35 * math.sin(3 * t)
    path = lambda t, k=1.0: (*R((7.4 * k) * math.cos(t), (4.6 * k) * math.sin(t)), zt(t))
    for k in (.955, 1.045):
        K.pipe([path(t, k) for t in T], .055, "red", 5)
    for i, t in enumerate(T[:-1]):
        K.bar(path(t, .955), path(t, 1.045), .03, "red", 4)
        if i % 6 == 0:
            p = path(t)
            K.bar((p[0], p[1], z), p, .06, "yellow", 5)
    for i in range(6):                                                                     # the caterpillar
        p = path(.9 + i * .165)
        K.ball(p[0], p[1], p[2] + .48, .52 if i else .62, "lime" if i % 2 else "green", 9, 6)
    rail(K, R(-8.6, -5.9), R(8.6, -5.9), z, "blue"), rail(K, R(-8.6, 5.9), R(8.6, 5.9), z, "blue")
    rail(K, R(-8.6, -5.9), R(-8.6, 5.9), z, "blue"), rail(K, R(8.6, -5.9), R(8.6, 5.9), z, "blue")


def balloons(K, x, y, z):
    """Balloon ride, new in 2026: blue mast with a ball, balloons with baskets on arms (frames of 25. and 30.08.2026)."""
    K.cone(x, y, z, 1.5, .35, "concrete", 16, 1.5)
    K.cone(x, y, z + .3, .42, 9.4, "sky", 12, .30)
    K.ball(x, y, z + 10.2, .52, "sky", 12, 7)
    for h in (2.6, 5.0, 7.4):
        K.cone(x, y, z + h, .52, .18, "white", 12, .52)
    pal = [("red", "white"), ("yellow", "orange"), ("sky", "white"), ("pink", "yellow"), ("lime", "white"), ("orange", "red"), ("purple", "pink"), ("blue", "yellow")]
    for i in range(8):
        a = i * math.pi / 4 + .2
        zb = z + (3.6 if i % 2 else 3.0)
        p = np.array([x + 2.7 * math.cos(a), y + 2.7 * math.sin(a), zb])
        K.bar((x + .3 * math.cos(a), y + .3 * math.sin(a), zb + 1.55), (p[0], p[1], zb + 1.15), .06, "white", 6)
        K.bar((x + .3 * math.cos(a), y + .3 * math.sin(a), zb + 2.3), (p[0], p[1], zb + 1.15), .03, "white", 4)
        K.ball(*p, .88, None, 12, 7, 1.06, .30, pal[i])
        for q in range(4):
            b = q * math.pi / 2 + a
            K.bar((p[0] + .34 * math.cos(b), p[1] + .34 * math.sin(b), zb - 1.0), (p[0] + .36 * math.cos(b), p[1] + .36 * math.sin(b), zb - 1.62), .015, "brown", 3)
        K.cone(p[0], p[1], zb - 2.20, .44, .60, "wood", 8, .52)
        K.cone(p[0], p[1], zb - 1.62, .56, .07, pal[i][0], 8, .56)
    ang = np.linspace(0, 2 * math.pi, 13)
    for a, b in zip(ang[:-1], ang[1:]):
        if abs(a - 1.2) > .4:
            rail(K, (x + 4.4 * math.cos(a), y + 4.4 * math.sin(a)), (x + 4.4 * math.cos(b), y + 4.4 * math.sin(b)), z, "blue")


def mast(K, x, y, z):
    """Tall yellow and red mast of a drop ride with a ring of seats."""
    for i in range(6):
        K.box(x, y, z + i * 2.0, .85, .85, 2.0, ("yellow", "red")[i % 2], .3)
    K.cone(x, y, z + 12.0, .9, 1.2, ["red", "yellow"], 8), K.ball(x, y, z + 13.3, .2, "white", 6, 4)
    K.cone(x, y, z + 2.4, 1.6, .25, "blue", 12, 1.6)
    for i in range(8):
        a = i * math.pi / 4
        p = x + 1.55 * math.cos(a), y + 1.55 * math.sin(a)
        K.box(*p, z + 1.75, .45, .45, .16, "red", a), K.box(p[0] + .2 * math.cos(a + math.pi), p[1] + .2 * math.sin(a + math.pi), z + 1.75, .12, .45, .85, "red", a)
    K.cone(x, y, z, 2.6, .3, "blue", 12, 2.6)


def swings(K, x, y, z):
    """Little ride with white arms and round boats."""
    K.cone(x, y, z, .7, 2.6, "blue", 10, .35), K.ball(x, y, z + 2.9, .5, "yellow", 10, 6)
    for i in range(6):
        a = i * math.pi / 3
        d = np.array([math.cos(a), math.sin(a), 0])
        o = np.array([x, y, z])
        e = o + d * 3.1 + [0, 0, 1.0 + .5 * (i % 2)]
        K.bar(o + d * .4 + [0, 0, 1.7], e, .07, "white", 6)
        K.ball(*(e + [0, 0, .1]), .62, ("red", "orange", "lime", "sky", "pink", "yellow")[i], 10, 6, .75)
    K.cone(x, y, z - .02, 4.2, .12, "sky", 20, 4.2)


PAL_STALL = [("white", "red", "orange", "yellow"), ("cream", "yellow", "orange"), ("sky", "blue", "yellow", "orange"), ("white", "green", "orange"), ("cream", "red", "yellow"),
             ("white", "purple", "orange", "yellow"), ("sky", "orange", "red", "white"), ("cream", "teal", "yellow", "orange")]


def stall_row(K, row, z):
    """Stalls with pointed roofs, their fronts to the high deck of the park (ya_pano_02)."""
    for i, (x, y) in enumerate(row):
        stall(K, x, y, z(x, y), math.atan2(16 - y, 29 - x) + math.pi / 2, 3.2, 2.8, PAL_STALL[i % 8], 1.9 + .3 * (i % 3))


def fair(bs, t16, c):
    """QA27: what ya_pano_02 shows from the high deck: the Ferris wheel and the row of stalls at its foot."""
    zf = lambda x, y: float(t16.lawn_z(np.array([[x, y]]))[0]) - .05
    K = Kit(bs, "ENV_Ferris_Wheel", c, 40)
    wheel(K, 57.0, -85.0, zf(57.0, -85.0), math.atan2(16.4 + 85, 29.4 - 57))
    K.done()
    K = Kit(bs, "ENV_Stalls", c, 35)
    stall_row(K, [(39.5, -80.5), (44.2, -77.8), (48.6, -79.6), (53.4, -76.4), (58.2, -76.0), (62.8, -78.8), (67.6, -75.4), (72.5, -78.2)], zf)
    K.done()


def rides(bs, c, M, zz):
    z = -.05
    K = Kit(bs, "ENV_Ferris_Wheel", c, 40)
    wheel(K, 57.0, -85.0, z, math.atan2(16.4 + 85, 29.4 - 57))
    K.done()
    K = Kit(bs, "ENV_Rides", c, 38)
    apple(K, 50.5, -70.5, z, -.35)
    carousel(K, 25.5, -78.0, z, 3.8)
    mast(K, 42.5, -79.0, z)
    swings(K, 33.5, -76.0, z)
    swings(K, -23.5, -58.5, z)
    K.done()
    K = Kit(bs, "ENV_Balloon_Ride", c, 40)
    balloons(K, 1.5, -36.8, z)
    K.done()
    K = Kit(bs, "ENV_Stalls", c, 35)
    pal = PAL_STALL
    row = [(18.0, -70.5), (31.5, -72.3), (34.2, -68.0), (37.6, -71.2), (62.5, -73.0), (66.0, -69.8), (70.2, -67.6), (74.0, -64.2)]
    stall_row(K, row, lambda x, y: z)
    for i, (x, y) in enumerate([(8.6, -53.8), (12.6, -54.6), (-38.0, -73.5), (-43.0, -74.5), (-32.5, -72.5)]):
        stall(K, x, y, z, (-.35 if x > 0 else .1) + math.pi, 3.0, 2.6, pal[(i * 3 + 1) % 8], 1.6)
    for i, (x, y, b, h) in enumerate(M["funfair"]["tents"]):                                  # tents of the rides behind the wood (v2_123)
        w = [("red", "white"), ("sky", "white"), ("orange", "yellow"), ("white", "blue")][i % 4]
        K.cone(x, y, z, b * .56, h * .45, [w[0], "cream"], 16, b * .56), K.cone(x, y, z + h * .45, b * .60, h * .62, list(w), 16)
        K.ball(x, y, z + h * 1.07, .18, "yellow", 6, 4)
    barrier(K, [(40.0, -46.6), (27.0, -47.2), (14.0, -48.2), (5.0, -49.0)], z)              # along the asphalt (ya_pano_02, fk_sajt_22, fk_sajt_30)
    turrets(K, (47.0, -55.6), (15.5, -57.6), z)
    for x, y in ((21.0, -60.0), (27.0, -59.6), (33.0, -59.2), (39.0, -58.8)):
        spiral(K, x, y, z)
    for i, (x, y) in enumerate(((23.5, -62.0), (27.6, -61.6), (36.0, -60.8))):                # little house with an onion dome
        K.cone(x, y, z, 1.25, 2.2, ["cream", "yellow"], 8, 1.25), dome(K, x, y, z + 2.2, 1.35, ("yellow", "orange", "white")[i])
    K.done()
    K = Kit(bs, "ENV_Poles", c, 40)
    for x, y, h in ((17.6, -62.8, 8.0), (73.0, -56.0, 8.5), (-34.0, -70.0, 8.0)):              # concrete light poles (ya_pano_02)
        K.cone(x, y, zz(x, y) - .1, .16, h, "concrete", 8, .10)
        K.bar((x, y, h - .2), (x + .1, y + 1.3, h + .25), .04, "grey", 5), K.box(x + .12, y + 1.6, h + .18, .26, .7, .12, "grey", 0)
    K.done()


def pylons(bs, c, paths, zz):
    """Three black square pylons at the fork of the paths, low lights along the path to the pond (fk_sajt_28 and 29)."""
    from shapely.geometry import LineString, Point
    out = []
    for i, (x, y) in enumerate(((-17.0, 37.4), (-22.5, 40.3), (-27.2, 43.2))):
        p = Point(x, y)
        if paths.buffer(.42).contains(p):                                                  # beside the path, not on it
            q = paths.buffer(.42).exterior if hasattr(paths, "exterior") else paths.buffer(.42).boundary
            p = q.interpolate(q.project(p))
        x, y = p.x, p.y
        z = zz(x, y)
        K = Kit(bs, f"ENV_Pylon_{i + 1}", c, None)
        K.box(x, y, z - .05, .50, .50, .09, "dark", .55), K.box(x, y, z + .04, .34, .34, 1.74, "black", .55)
        K.box(x, y, z + 1.78, .30, .30, .05, "dark", .55), K.box(x, y, z + 1.83, .34, .34, 1.75, "black", .55)
        K.done("hull")
        out.append((x, y))
    cam = np.array([-12.88, 27.35])
    K = Kit(bs, "ENV_Path_Lights", c, None)
    n = 0
    for b in (139, 151, 164, 173, 181.5, 189, 196):
        d = np.array([math.cos(math.radians(b)), math.sin(math.radians(b))])
        L = LineString([cam + d * 7, cam + d * 45]).intersection(paths.buffer(.3))
        if L.is_empty:
            continue
        g = L if L.geom_type == "LineString" else L.geoms[0]
        x, y = g.coords[0]
        z = zz(x, y)
        K.box(x, y, z - .04, .12, .12, .60, "black"), K.box(x, y, z + .56, .16, .16, .05, "black"), K.box(x, y, z + .46, .125, .125, .08, "lamp")
        n += 1
    K.done()
    print("  pylons", [tuple(round(q, 1) for q in p) for p in out], n, "path lights")


def horizon(bs, t16, c):
    """Closed edge of the wood at the end of the lawn; on the side of the street it stands behind the houses."""
    P = [(-104, 150), (-108, 60), (-108, -60), (-98, -100), (-60, -108), (100, -108), (172, -108), (186, -60)]
    N = [tuple(t16.street_xy(s, 212)) for s in (150, 60, -40, -120)]
    P = np.array(P + N[:0], float)
    W, H = 150.0, 18.75
    Q, U = [], []

    def run(P, z, h0=1.0):
        t = 0.0
        for a, b in zip(P, P[1:]):
            L = float(np.linalg.norm(b - a))
            n = max(int(L / 25), 1)
            for i in range(n):
                p, q = a + (b - a) * i / n, a + (b - a) * (i + 1) / n
                u0, u1 = (t + L * i / n) / W, (t + L * (i + 1) / n) / W
                Q.extend([[*p, z], [*q, z], [*q, z + H * h0], [*p, z + H * h0]])
                U.extend([(u0, 0), (u1, 0), (u1, 1), (u0, 1)])
            t += L
    run(P, -.1)
    run(np.array([t16.street_xy(s, 214) for s in (-190, -100, 0, 100, 190)]), -.6, 1.1)
    # turned to the park
    V = np.array(Q, float).reshape(-1, 4, 3)
    ctr = np.array([10., 10., 5.])
    UU = np.array(U, float).reshape(-1, 4, 2)
    for i, q in enumerate(V):
        if np.cross(q[1] - q[0], q[3] - q[0]) @ (ctr - q.mean(0)) < 0:
            V[i], UU[i] = q[::-1].copy(), UU[i][::-1].copy()
    ob = quads(bs, "ENV_Wood_Horizon", V, UU, "treeline", c)
    m = ob.data
    m.shade_smooth()
    n = []
    for f in m.polygons:                                                                   # lit from above like the crowns before it
        k = np.array(f.normal) * .75 + [0, 0, .75]
        n += [tuple(k / np.linalg.norm(k))] * f.loop_total
    m.normals_split_custom_set(n)


if __name__ == "__main__":
    palette()
    houses()
