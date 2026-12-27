"""The three paintings of the bowl that were still soft -> map/textures/qa23_mural_{L,S2,Q3W}.jpg (wish of the owner of 27.12.2026: no
blurred places, large graffiti bright). L: the orange word on the L radius with the painted stones, cracks and the wheel beside it;
S2: the spine with USTYLES; Q3W: the red rocks with HYPE SPIN by the court wall.

Up to QA22 they were top views in one atlas: coarse on the steep part, filtered twice, the stones and the wheel of L left out. Now
every slope is unrolled (chart23.py) and filled from the sharpest frames of the friend's video, one frame per place, moved onto each
other by their common details (murals16.register). Every frame is divided by the colour of its own bare concrete and multiplied by the
concrete of the map, so shade, dirt and puddles of the photographs stay out.

    python map/generator16/mural23.py           two minutes; the scene only needs the finished textures and chart23.py"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import shapely

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import chart23  # noqa: E402

PX = 200                                          # pixels per metre of the sampling; all polygons below in these pixels (u from the left edge, w)


def k(f, P):
    return [(x * f, y * f) for x, y in P]


ALL = [(-9, -9), (9999, -9), (9999, 999), (-9, 999)]
# frames in the order of registration (the first is the reference), place where each is used, order of laying; keep: the painting; out: no paint
WORK = {
    "L": {"src": {"y1_120": (0, ALL), "v1_100": (1, k(1.568, [(275, 62), (335, 10), (1385, 10), (1395, 60), (1385, 150), (1420, 215), (1410, 262), (1330, 285), (1040, 290), (710, 200), (440, 128)]))},
          "keep": k(1.568, [(120, 90), (180, 30), (330, 6), (1395, 6), (1400, 32), (1700, 30), (1740, 60), (1790, 110), (1795, 190), (1745, 240), (1570, 218), (1560, 186), (1480, 216), (1428, 246), (1496, 282), (1500, 332), (1484, 384), (450, 384), (425, 322),
                            (380, 288), (235, 262), (130, 205)]), "out": [], "vib": 1.18, "calm": 0, "lift": 0.05, "soft": (0.045, 0.12)},
    "S2": {"src": {"v1_026": (3, k(1.397, [(600, 22), (1330, 22), (1330, 424), (820, 424), (700, 290), (600, 205)])), "v1_112": (2, k(1.397, [(255, 12), (860, 12), (700, 60), (560, 108), (450, 125), (255, 118)])),
                   "v1_014": (0, ALL), "hd_188": (1, k(1.397, [(75, 12), (530, 12), (520, 100), (500, 190), (560, 210), (640, 330), (600, 350), (560, 470), (90, 470), (75, 270)]))},
           "keep": k(1.397, [(116, 12), (150, 9), (1140, 9), (1141, 135), (1225, 150), (1230, 250), (1190, 330), (1120, 335), (960, 312), (945, 352), (725, 352), (690, 330), (640, 348), (560, 348), (260, 368), (224, 470),
                             (190, 470), (184, 360), (128, 290), (104, 240), (118, 170), (100, 110), (108, 50)]), "out": [], "vib": 1.30, "calm": 2, "lift": 0.13, "edge": 26, "soft": (0.07, 0.17)},
    "Q3W": {"src": {"hd_150": (0, ALL), "y2_014": (1, k(1.29, [(0, 0), (1230, 0), (1290, 180), (1310, 270), (1100, 450), (0, 450)])), "v1_016": (2, [(2110, 0), (3680, 0), (3680, 650), (2000, 650), (2060, 200)])},
            "keep": [(90, 20), (700, 12), (2330, 12), (2440, 96), (2640, 96), (2760, 170), (3080, 240), (3400, 250), (3470, 300), (3470, 400), (3440, 470), (3340, 610), (2900, 612), (2700, 588), (2350, 568), (1990, 600), (1900, 505),
                     (1740, 560), (1560, 560), (1500, 510), (1240, 496), (1000, 510), (600, 510), (380, 420), (250, 370), (90, 230)],
            "out": [], "vib": 1.35, "calm": 2, "lift": 0.05, "soft": (0.07, 0.17),
            "hole": {"v1_016": [(2310, 370), (2640, 350), (2640, 520), (2310, 540)]},            # the signature is only readable on hd_150
            "wash": [[(1074, 442), (1218, 440), (1240, 580), (1066, 580)],                      # dry leaves on the painting: the rock beside them goes on;
                     [(1400, 27), (1745, 27), (1745, 54), (1400, 54)]],                                # what is left of the lettering is a stencil of its own (coping_marks)
            "patch": ("v1_240", (14, 88), [(2066, 126), (2110, 118), (2330, 118), (2330, 196), (2200, 204), (2070, 190)])},   # HYPE SPIN, readable only here
}


def ramp(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def mask(P, shape, soft):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(np.array(P)).astype(np.int32)], 255)
    if not soft:
        return m > 0
    return ramp(cv2.distanceTransform(cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_REPLICATE), cv2.DIST_L2, 5)[1:-1, 1:-1], 0, soft)


def places():
    """For every strip: position on the finished surface and the place of the same point on the measured one (the photographs show that)."""
    import terrain16 as t16
    r = t16.build(verbose=False)
    G = {}
    for n in WORK:
        ch = chart23.Chart(r, t16.M["top"], n)
        g = ch.grid(PX)
        a = g[::8, ::8]
        G[n] = (r["model"].plan0(a.reshape(-1, 3)).reshape(*a.shape[:2], 2), g.shape[:2], ch.grid()[..., :2].astype(np.float32))
    t16.measured()
    r = t16.build(verbose=False)
    regs = [q for q in chart23.REGS if q in r["polys"]]
    out = {}
    for n, (p, (h, w), now) in G.items():
        P = p.reshape(-1, 2)
        near = np.argmin([shapely.distance(r["polys"][q], shapely.points(P)) for q in regs], axis=0)
        z = np.choose(near, [r["fn"][q](P) for q in regs]).reshape(p.shape[:2])
        y, x = np.mgrid[0:h, 0:w].astype(np.float32) / 8
        out[n] = cv2.remap(np.dstack([p, z]).astype(np.float32), x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), now
    return out


def bare(c, a, keep):
    """Colour of the unpainted concrete of a frame at every pixel: a quadric through the light grey pixels round the painting."""
    s = c.max(axis=2) - c.min(axis=2)
    g = c.mean(axis=2)
    ok = (a > 0.9) & ~keep & (s < 26) & (g > 105)
    if ok.sum() < 4000:
        ok = (a > 0.9) & (s < 20) & (g > 120)
    h, w = g.shape
    y, x = np.nonzero(ok)
    lim = np.percentile(g[y, x], [15, 92])
    q = (g[y, x] > lim[0]) & (g[y, x] < lim[1])
    y, x = y[q][::23], x[q][::23]
    F = lambda x, y: np.stack([np.ones_like(x), x / w, y / h, (x / w) ** 2], -1)
    A = F(x.astype(float), y.astype(float))
    Y, X = np.mgrid[0:h, 0:w].astype(float)
    B = F(X, Y)
    co = np.linalg.lstsq(np.vstack([A, np.sqrt(len(A)) * np.diag([0, .3, .3, .3])]), np.vstack([c[y, x], np.zeros((4, 3))]), rcond=None)[0]
    return np.clip(B @ co, 90, 235)


def ustyles(im, base, grain):
    """The black band with USTYLES under the emblem: on the photographs its foot is lost between two frames, so the letters of v1_026 are drawn
    after it stroke by stroke. Coordinates: the band on v1_026, four times enlarged."""
    K, H, W = 4, 84, 420                                        # window of the texture, painted four times larger
    ox, oy = 1186, 526
    q = lambda P: np.round([(((x * .833 + 56) / 2.717 + 1148 - ox) * K, ((y * .80 + 80) / 2.717 + 474 - oy) * K) for x, y in P]).astype(np.int32)
    band, word = np.zeros((H * K, W * K), np.uint8), np.zeros((H * K, W * K), np.uint8)
    top = [(108, 165), (128, 112), (250, 84), (600, 66), (960, 78), (1200, 98), (1300, 118), (1352, 152)]
    foot = [(1332, 225), (1300, 290), (1262, 304), (1130, 292), (960, 268), (760, 252), (560, 254), (400, 270), (270, 292), (185, 306), (150, 270)]
    cv2.fillPoly(band, [q(top + foot)], 255, cv2.LINE_AA)
    for w, P in ((28, [(270, 122), (280, 188), (308, 236), (334, 184), (340, 114)]), (27, [(458, 104), (398, 108), (392, 138), (452, 188), (440, 218), (378, 228)]),
                 (27, [(488, 100), (606, 98)]), (30, [(543, 100), (540, 214)]), (27, [(640, 98), (698, 166)]), (27, [(750, 96), (694, 220)]),
                 (26, [(842, 88), (826, 214), (890, 216)]), (28, [(1074, 126), (986, 130), (970, 234), (1062, 238)]), (24, [(978, 182), (1044, 180)]),
                 (30, [(1226, 146), (1138, 148), (1126, 182), (1208, 216), (1194, 262), (1120, 254)])):
        cv2.polylines(word, [q(P)], False, 255, int(round(w * .82 / 2.717 * K)), cv2.LINE_AA)
    word[band == 0] = 0
    im = im.copy()
    y0, y1, x0, x1 = oy, oy + H, ox, ox + W
    m = np.zeros((H * K, W * K), np.uint8)                       # torn remains of the old picture left of the band and under it
    cv2.fillPoly(m, [q([(20, 130), (120, 130), (260, 90), (1400, 215), (1420, 420), (20, 420)])], 255)
    small = lambda a, b: cv2.resize(cv2.GaussianBlur(a, (0, 0), b), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255
    keep = small(band, 2.5)
    a = small(m, 14)
    f = im[y0:y1, x0:x1]
    f = f * (1 - a) + base[y0:y1, x0:x1] * a
    f = f * (1 - keep) + np.array((36, 32, 34), np.float32) * keep
    t = np.linspace(0, 1, H)[:, None, None]
    gold = np.array((118, 200, 232), np.float32) * (1 - t) + np.array((62, 146, 204), np.float32) * t      # blue, green, red
    b = small(word, 2.0)
    f = f * (1 - b) + gold * b
    im[y0:y1, x0:x1] = np.where(np.maximum(keep, b) > .01, f * (0.6 + 0.4 * grain[y0:y1, x0:x1]), f)
    return im


def make(n, X, now):
    import murals16 as mu
    import views16 as v16
    v = WORK[n]
    mu.MM = 1 / PX
    shape = X.shape[:2]
    keep = mask(v["keep"], shape, 0)
    N = np.cross(np.gradient(X.astype(float), axis=1), np.gradient(X.astype(float), axis=0))
    N /= np.linalg.norm(N, axis=2)[..., None] + 1e-9
    N *= np.sign(N[..., 2:3])
    L, ref, wr = {}, None, None
    for f, (o, where) in v["src"].items():
        cam = v16.load(f)
        c, a = mu.sample(f, cam, X.astype(float), [])
        V = cam[2] - X
        a = a * ((N * V).sum(axis=2) / np.linalg.norm(V, axis=2) > 0.05)
        c = c / bare(c, a, keep) * 178.0
        if ref is None:
            ref, wr, note = c.copy(), a.copy(), "reference"
        else:
            c, a, note = mu.register(ref, wr, c, a)
            t = (a > wr)[..., None]
            ref, wr = np.where(t, c, ref), np.maximum(a, wr)
        a = a * mask(where, shape, 26)
        if f in v.get("hole", {}):
            a = a * (1 - mask(v["hole"][f], shape, 40))
        L[o] = c, a
        print(n, f, note, flush=True)
    r = L[0][0]
    for o in sorted(L)[1:]:
        c, a = L[o]
        b = np.clip(a, 0, 1)[..., None]
        r = r * (1 - b) + c * b
    r = np.clip(r, 0, 330).astype(np.float32)
    if "wash" in v:
        m = np.maximum.reduce([mask(q, shape, 0) for q in v["wash"]]).astype(np.uint8)
        r = np.where(m[..., None] > 0, cv2.inpaint(np.clip(r, 0, 255).astype(np.uint8), m, 9, cv2.INPAINT_TELEA).astype(np.float32), r)
    if "patch" in v:
        f, (dx, dy), P = v["patch"]
        c, a = mu.sample(f, v16.load(f), X.astype(float), [])
        c = cv2.warpAffine((c / bare(c, a, keep) * 178).astype(np.float32), np.float32([[1, 0, dx], [0, 1, dy]]), shape[::-1], borderMode=cv2.BORDER_REPLICATE)
        b = mask(P, shape, 8)[..., None]
        r = r * (1 - b) + c * b
    for _ in range(v["calm"]):                                 # worn, speckled places come back to even paint; drawn edges stay
        r = cv2.bilateralFilter(r, 11, 34, 5)
    h = np.arange(shape[0], dtype=np.float32)                  # the painting begins under the photographed pipe: its upper half metre is drawn up to the pipe
    y = np.where(h < 100, v["lift"] * PX + h * (1 - v["lift"] * PX / 100), h).astype(np.float32)
    r = cv2.remap(r, np.broadcast_to(np.arange(shape[1], dtype=np.float32), shape).copy(), np.broadcast_to(y[:, None], shape).copy(), cv2.INTER_LINEAR)
    e = r / 178.0
    d = np.maximum(np.abs(e.mean(axis=2) - 1) * 1.15, (e.max(axis=2) - e.min(axis=2)) * 1.6)
    al = ramp(cv2.GaussianBlur(d, (0, 0), 1.6), *v["soft"]) * mask(v["keep"], shape, v.get("edge", 14))
    for P in v["out"]:
        al = al * (1 - mask(P, shape, 10))
    W, H = now.shape[1], now.shape[0]
    e, al = [cv2.resize(q, (W, H), interpolation=cv2.INTER_CUBIC) for q in (e, al.astype(np.float32))]
    T = cv2.imread(str(mu.TEX / "qa18_concrete.jpg")).astype(np.float32)
    q = T.shape[0]
    x, y = now[..., 0] / 8.0 * q % q, -now[..., 1] / 8.0 * q % q
    base = cv2.remap(np.pad(T, ((0, 1), (0, 1), (0, 0)), mode="wrap"), x, y, cv2.INTER_LINEAR)
    grain = np.clip(base.mean(axis=2) / cv2.GaussianBlur(base, (0, 0), 6).mean(axis=2), 0.85, 1.15)[..., None]
    g = e.mean(axis=2, keepdims=True)
    e = g + (e - g) * v["vib"]                                 # fresh paint: colours and depth come back
    e = np.where(e < 1, np.clip(e, 0, 1) ** 1.18, 1 + (e - 1) * 1.1)
    im = np.clip(e * 184.0, 6, 246) * (0.6 + 0.4 * grain)
    al = np.clip(al, 0, 1)[..., None]
    im = im * al + base * (1 - al)
    if n == "S2":
        im = ustyles(im, base, grain)
    out = mu.TEX / f"qa23_mural_{n}.jpg"
    cv2.imwrite(str(out), np.clip(im, 0, 255).astype(np.uint8), [1, 90])
    return f"{out.name} {im.shape[1]}x{im.shape[0]} {out.stat().st_size / 1e6:.2f} MB, concrete {base.mean():.0f}"


def main():
    from concurrent.futures import ProcessPoolExecutor
    P = places()
    names = [n for n in WORK if n in sys.argv[1:] or len(sys.argv) < 2]
    with ProcessPoolExecutor(3) as ex:
        for s in ex.map(make, names, *zip(*[P[n] for n in names])):
            print(s)


if __name__ == "__main__":
    main()
