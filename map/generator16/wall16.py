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
NEG = 2                                      # strips before the corner: k = -1 the wall behind the canopy, k = -2 the wall along the walkway
ROWS = N + NEG                               # strip k lies in row k % ROWS
H = ROW * ROWS


def line():
    import terrain16 as t16
    f = np.array(t16.M["F1"], float)[1:]      # from the corner on
    return f, np.r_[0, np.cumsum(np.linalg.norm(np.diff(f[:, :2], axis=0), axis=1))]


def full_line():
    """The whole painted outside of the upper deck: from the foot of quarter Q1 along the walkway and the lower deck D, round the corner at
    the canopy, along the court to the lip of Q3. Returns the points and their distance s, s = 0 at the corner canopy / court."""
    import terrain16 as t16
    f1, d = np.array(t16.M["F1"], float), np.array(t16.M["deckD"], float)
    f = np.vstack([[[12.2, 34.91, 0]], d[1::-1], [[d[0, 0], f1[0, 1], 1.8]], f1])
    S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(f[:, :2], axis=0), axis=1))]
    return f, S - S[5]


def wall_uv(s, z):
    """UV of wall points (one face at a time) and whether the face fits its strip."""
    s, z = np.asarray(s, float), np.asarray(z, float)
    k0 = int(np.clip(s.mean() // CORE, -NEG, N - 1))
    for k in (k0, k0 - 1, k0 + 1):                              # a long face may lie better in the neighbouring strip
        x = s - (k * CORE - MARG)
        fits = -NEG <= k < N and (x >= -1e-6).all() and (x <= LEN + 1e-6).all()
        if fits:
            break
    else:
        k, x = k0, s - (k0 * CORE - MARG)
    y = (k % ROWS) * ROW + ROW - GUT - np.clip(z, 0, Z1) * PX
    return np.column_stack([x / LEN, 1 - y / H]), fits


SRC = [  # frame, s range of full weight, excluded polygons
    ("thumb", (-2, 14.6), [[[892, 0], [955, 0], [955, 480], [880, 480]]]),
    ("v2_000", (23.6, 33.6), [[[267, 0], [289, 0], [294, 502], [271, 502]]]),
    ("v2_144", (14.6, 32), [[[502, 0], [536, 0], [522, 258], [506, 258]]]),
    ("night1", (39.6, 49.22), [[[378, 255], [328, 330], [290, 385], [545, 385], [532, 330], [516, 255]], [[704, 255], [804, 255], [822, 330], [816, 390], [738, 390], [708, 330]]]),
    ("t009", (32.5, 38.4), []),
    ("t012", (37.3, 46.6), []),
]


def no_basket(big, K):
    """v2_144 is the only frame of the wall behind the basket. The paint seen through the glass of the backboard is freed from the
    white haze; the ring, its bracket and the frame are filled from the paint around and inside them."""
    I = lambda p: [np.array(np.array(p, float) * K, np.int32)]
    m = np.zeros(big.shape[:2], np.uint8)
    cv2.fillPoly(m, I([[0, 267], [128, 234], [145, 335], [92, 357], [90, 346], [0, 375]]), 255)
    m = cv2.GaussianBlur(m, (0, 0), 0.5 * K).astype(np.float32)[..., None] / 255
    b = np.clip(big * (1 - m) + (big.astype(np.float32) - 85) / 0.55 * m, 0, 255).astype(np.uint8)
    k = np.zeros(big.shape[:2], np.uint8)
    cv2.ellipse(k, ((63.9 * K, 389 * K), (76 * K, 37.5 * K), -13), 255, int(9.5 * K))
    for p in ([[22, 373], [50, 361], [66, 370], [36, 392], [24, 392]], [[0, 331], [65, 307], [67, 316], [0, 342]], [[61, 306], [74, 306], [83, 363], [66, 365]],
              [[64, 240], [77, 240], [90, 347], [75, 347]], [[0, 371], [88, 340], [95, 356], [146, 333], [126, 232], [136, 228], [156, 338], [95, 366], [0, 388]]):
        cv2.fillPoly(k, I(p), 255)
    h = K // 2
    r = (slice(230 * h, 480 * h), slice(0, 170 * h))
    c = cv2.resize(b, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)[r]
    kk = (cv2.resize(k, None, fx=0.5, fy=0.5)[r] > 60).astype(np.uint8)
    c = cv2.inpaint(c, kk, 7, cv2.INPAINT_TELEA).astype(np.float32)
    lay, on = c.copy(), np.zeros(c.shape[:2], np.uint8)       # the fields crossed by the ring, continued under it
    J = lambda p: [np.array((np.array(p, float) / 4 + [0, 200] - [0, 230]) * h, np.int32)]
    for p, col in (([[322, 700], [388, 680], [410, 730], [404, 790], [388, 856], [318, 858]], (160, 118, 206)),
                   ([[150, 730], [300, 690], [324, 700], [316, 856], [262, 858], [240, 822], [205, 780]], (52, 34, 88)),
                   ([[70, 800], [96, 762], [140, 740], [165, 756], [206, 784], [238, 826], [246, 862], [190, 846], [150, 826], [92, 850]], (42, 34, 32))):
        cv2.fillPoly(lay, J(p), col)
        cv2.fillPoly(on, J(p), 1)
    cv2.polylines(lay, J([[128, 742], [160, 757], [203, 785], [236, 828], [250, 856]]), False, (236, 230, 232), int(1.6 * h))
    lay = cv2.GaussianBlur(lay, (0, 0), 0.5 * h)
    w = cv2.GaussianBlur((kk & on).astype(np.float32), (0, 0), 0.6 * h)[..., None]
    c = cv2.resize(c * (1 - w) + lay * w, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    R = (slice(230 * K, 480 * K), slice(0, 170 * K))
    w = cv2.GaussianBlur(k[R], (0, 0), 0.5 * K).astype(np.float32)[..., None] / 255
    b[R] = np.clip(b[R] * (1 - w) + c * w, 0, 255).astype(np.uint8)
    return b


def west_gap(img, s, z, top):
    """Between 14.3 m (last seen in "thumb") and 15.9 m (first seen in v2_144) the wall is on no photo, and the bracket of the ring covers
    a patch at 16-17 m. The neighbouring fields are continued by hand: pink ground, dark body of the bird, pale field above it."""
    i0, i1 = int(13.9 * PX), int(17.6 * PX)
    s, top, out = s[i0:i1], top[i0:i1], img
    lay = img[:, i0:i1].astype(np.float32)
    A = lambda p: np.array([[(x - s[0]) * PX, (z[0] - y) * PX] for x, y in p])

    def curve(p, closed=False):                                # Catmull-Rom through the points
        P = A(p)
        P = np.vstack([P[-1:], P, P[:2]]) if closed else np.vstack([2 * P[:1] - P[1:2], P, 2 * P[-1:] - P[-2:-1]])
        u = np.linspace(0, 1, 16)[:, None]
        return np.vstack([0.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u ** 2 + (3 * b - a - 3 * c + d) * u ** 3)
                          for a, b, c, d in zip(P, P[1:], P[2:], P[3:])])

    def put(mask, col, soft):
        m = cv2.GaussianBlur(mask, (0, 0), soft).astype(np.float32)[..., None] / 255
        lay[:] = lay * (1 - m) + np.asarray(col, np.float32) * m

    def field(P, col, soft=1.0, clip=None):
        m = np.zeros(lay.shape[:2], np.uint8)
        cv2.fillPoly(m, [np.round(P * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
        if clip:
            m[:, int((clip - s[0]) * PX):] = 0
        put(m, col, soft)

    def stroke(P, width, clip=None):
        m = np.zeros(lay.shape[:2], np.uint8)
        cv2.polylines(m, [np.round(P * 16).astype(np.int32)], False, 255, int(width * PX), cv2.LINE_AA, 4)
        if clip:
            m[:, int((clip - s[0]) * PX):] = 0
        put(m, (226, 220, 224), 1.0)

    def pick(x, y, r=6):
        i, j = int((z[0] - y) * PX), int((x - s[0]) * PX)
        return np.median(lay[i - r:i + r, j - r:j + r].reshape(-1, 3), axis=0)
    y1 = lambda x: float(np.interp(x, s, top)) + 0.02
    low, high, rose, wine = pick(14.32, 0.1), pick(13.95, 1.6), pick(17.08, 0.82), pick(16.78, 0.82)
    g = np.interp(-z, [-1.7, -1.3, -0.7, 0], [0, 0.45, 0.85, 1])[:, None, None]
    field(A([(14.02, y1(14.02)), (15.93, y1(15.93)), (15.93, -0.1), (14.62, -0.1), (14.58, 0.2)]), high * (1 - g) + (0.5 * low + 0.5 * rose) * g, 3.0)
    body = curve([(16.2, 1.12), (15.85, 1.05), (15.62, 0.94), (15.5, 0.75), (15.46, 0.5), (15.52, 0.24), (15.66, -0.05)])
    field(np.vstack([body, A([(16.2, -0.05)])]), pick(15.96, 0.95), 1.0, 15.93)
    stroke(body, 0.03, 15.93)
    pale = (204, 197, 203)
    field(A([(15.90, y1(15.90)), (16.30, y1(16.30)), (16.34, 1.52), (16.60, 1.46), (17.10, 1.44), (17.37, 1.27), (17.39, 1.0), (17.18, 0.98), (17.0, 1.08), (16.7, 1.16), (16.2, 1.10), (15.80, 1.07), (15.68, 1.25), (15.66, 1.5), (15.74, y1(15.74))]), pale, 2.5)
    field(curve([(16.95, 1.06), (17.18, 0.98), (17.27, 0.82), (17.25, 0.62), (17.12, 0.50), (16.92, 0.50)], True), rose, 1.0)
    inner = curve([(16.31, 1.17), (16.45, 1.08), (16.56, 0.89), (16.62, 0.68), (16.70, 0.55), (16.84, 0.49)])
    field(np.vstack([inner, curve([(16.86, 0.52), (16.93, 0.65), (16.96, 0.92), (16.96, 1.12), (16.68, 1.21), (16.36, 1.18)])]), wine, 1.0)
    stroke(inner, 0.028)
    stroke(curve([(16.33, 1.17), (16.68, 1.21), (16.96, 1.12), (16.96, 0.92), (16.93, 0.68)]), 0.016)
    out[:, i0:i1] = lay
    return out


def daylight(c, q):
    """The night frame under lamps -> paint colours of the day frames: even light along the wall, neutral greys, orange kept."""
    c = c.astype(np.float32) * np.interp(q[..., 0], [600, 900, 1280], [1.0, 1.06, 1.24])[..., None].astype(np.float32)
    L = c.mean(axis=2)
    o = cv2.GaussianBlur(np.clip((c[..., 2] - c[..., 0] - 55) / 40, 0, 1), (0, 0), 1.5)
    n = np.interp(L, [0, 45, 62, 100, 145, 178, 215, 255], [8, 26, 40, 78, 130, 184, 220, 238])
    day = n[..., None] + np.array([1.5, 0.3, -1.8])
    return (day * (1 - o[..., None]) + np.clip(L[..., None] + (c - L[..., None]) * 1.05, 0, 255) * o[..., None]).astype(np.float32)


def east_end(img, s, z, top):
    """Behind the last sharp frame (s > 49.2 m) the wall is seen only far away behind people, in Ru1NlkSUI88 kadr2 and kadr3 (pose night3):
    the stripes go on up to 49.9 m, then plain graphite paint, from 55.7 m white with a grey cloud and a red field at the end."""
    px = PX
    i0, i1 = int(49.18 * px), int(49.92 * px)
    zone = (z > 1.06) & (z < 1.30)
    ref = img[zone][:, i0 - int(0.25 * px):i0].mean(axis=2)
    best = min(range(int(0.30 * px), int(1.0 * px)), key=lambda d: np.abs(ref - img[zone][:, i0 - int(0.25 * px) - d:i0 - d].mean(axis=2)).mean())
    for i in range(i0, i1):
        img[:, i] = img[:, i - best]
    print("stripes repeat every", round(best / px, 2), "m")
    X, Z = np.meshgrid(s, z)
    big = cv2.GaussianBlur(np.random.default_rng(5).normal(0, 1, Z.shape).astype(np.float32), (0, 0), 40)
    big /= big.std()
    lay = np.zeros(Z.shape + (3,), np.float32) + np.array([72, 69, 67], np.float32) + 2.2 * big[..., None]

    def area(poly, col, soft=0.012):
        m = np.zeros(Z.shape, np.uint8)
        cv2.fillPoly(m, [np.array([[(a - s[0]) * px, (z[0] - b) * px] for a, b in poly], np.int32)], 255)
        m = cv2.GaussianBlur(m, (0, 0), soft * px).astype(np.float32)[..., None] / 255
        lay[:] = lay * (1 - m) + (np.array(col, np.float32) + 2 * big[..., None]) * m
    area([(55.72, 0), (55.76, 1.3), (55.70, 2.3), (59, 2.3), (59, 0)], (214, 212, 210))
    t = np.linspace(0, np.pi / 2, 12)
    area([(56.05, 0), (56.05, 1.16), (56.30, 1.22), *zip(56.32 + 0.14 * np.sin(t), 1.24 + 0.24 * (1 - np.cos(t))), (56.72, 1.60), (57.05, 1.72), (57.35, 1.72), (57.40, 0)], (150, 146, 145))
    area([(57.36, 1.75), (57.72, 1.75), (57.60, 1.44), (57.40, 1.52)], (62, 66, 178))
    area([(57.60, 1.62), (57.80, 1.66), (57.98, 1.02), (57.80, 1.02)], (214, 212, 210))
    area([(57.80, 1.70), (58.6, 1.70), (58.6, 1.18), (57.96, 1.20)], (58, 62, 176))
    area([(57.94, 1.20), (58.6, 1.18), (58.6, 0), (57.90, 0)], (60, 58, 56))
    cap = np.clip((Z - (top[None, :] - 0.125)) / 0.008, 0, 1)[..., None]
    lay = lay * (1 - cap) + np.array([52, 49, 47], np.float32) * cap
    k = np.clip((s - 49.90) / 0.03, 0, 1)[None, :, None]
    return img * (1 - k) + lay * k


# behind the lamp post of v2_000 the wall is taken from v2_144, laid onto the neighbouring paint: ds, dz = a + b (s - s0) + c (z - 1.1)
BEHIND_MAST = {"frame": "v2_144", "s": (26.7, 28.0), "s0": 27.4, "ds": (0.0572, -0.0137, -0.0316), "dz": (-0.0703, 0.0091, 0.0074)}


def main(dbg=None):
    import murals16 as mu
    import sharp16 as sh16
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
        big, up = sh16.load(name), sh16.K      # in "thumb" the contact line under the stencil, personal data, is already painted over
        if name == "v2_144":
            big = no_basket(big, up)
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
        if name == "v2_144":                   # laid onto the neighbour frame v2_000 (24 matches, 1 cm), fading out to the west
            ss, zz = np.meshgrid(s[m], z)
            k_ = np.clip((ss - 18.5) / 4.5, 0, 1)
            k_ = k_ * k_ * (3 - 2 * k_) * (1 if not fix.any() else ~np.tile(fix, (len(z), 1)))
            ds = k_ * (0.152 - 0.049 * (np.clip(ss, 23.2, 26.5) - 24.5) - 0.039 * (zz - 1.1))
            dz = -0.086 * k_
            U = np.dstack([np.interp(ss + ds, S, f[:, 0]), np.interp(ss + ds, S, f[:, 1]), zz + dz])
            Xm = np.where((k_ > 0)[..., None], U, Xm)
        q, w = v16.proj(cam, Xm.reshape(-1, 3))
        q = np.where((np.isfinite(q).all(axis=1) & (w > 0.2))[:, None], q, -99).reshape(len(z), -1, 2).astype(np.float32)
        c = cv2.remap(big, (q[..., 0] + 0.5) * up - 0.5, (q[..., 1] + 0.5) * up - 0.5, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        if name == "night1":
            c = daylight(c, q)
        al = cv2.remap(cv2.GaussianBlur(k, (0, 0), 1.2), q[..., 0], q[..., 1], cv2.INTER_LINEAR, borderValue=0).astype(np.float32) / 255
        al = np.clip(al * 2 - 1, 0, 1) * np.clip(np.minimum(s[m] - a, b - s[m]) / 0.5 + 1, 0, 1)
        if fix.any():                          # colours of this frame -> colours of the sharp frame around the post
            both = (wa[:, m] > 0.95) & fix[None, :]
            c = c.astype(np.float32)
            for j in range(3):
                x, y = c[..., j][both], (acc[:, m][..., j] / np.maximum(wa[:, m], 1e-3))[both]
                c[:, fix, j] = (c[:, fix, j] - x.mean()) * y.std() / max(x.std(), 1) + y.mean()
            c = np.clip(c, 0, 255)
            c[:, fix] = np.maximum(c[:, fix], [56, 49, 45])          # the black fields as in the sharp frame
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
    img = west_gap(img, s, z, np.interp(s, S, f[:, 2]))
    img = east_end(img, s, z, np.interp(s, S, f[:, 2]))
    # concrete relief under the paint, so that enlarged frames do not look like a flat print
    T = mu.tile()
    gr = T.mean(axis=2) / cv2.GaussianBlur(T, (0, 0), 6).mean(axis=2)
    gr = np.tile(gr, (1, n // gr.shape[1] + 1))[:len(z), :n]
    img = np.clip(img * (0.45 + 0.55 * np.clip(gr, 0.8, 1.2))[..., None], 0, 255).astype(np.uint8)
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
