"""QA18: textures drawn by this script: grass with blades, leaf and needle sprays, grass tufts, fissured bark, small things.

python map/generator16/nature18.py            draws the textures (about 20 s)
python map/generator16/nature18.py --forest   renders the pictures of whole trees for the far wood (qa18_forest.png, about 60 s)"""
import math
import sys
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "textures"
HERE = Path(__file__).resolve().parent


def fbm(n, seed, lo=2, hi=6, p=0.55):
    """Seamless noise, mean 0, about -1..1."""
    rng = np.random.default_rng(seed)
    out, a = np.zeros((n, n), np.float32), 1.0
    for o in range(lo, hi + 1):
        k = 2 ** o
        g = rng.normal(0, 1, (k, k)).astype(np.float32)
        g = np.pad(g, 4, mode="wrap")
        z = cv2.resize(g, None, fx=n / k, fy=n / k, interpolation=cv2.INTER_CUBIC)
        m = int(4 * n / k)
        out += a * z[m:m + n, m:m + n]
        a *= p
    return out / out.std() / 2


def grass(n=2048, seed=4):
    """Park lawn, 4 x 4 m: short blades over thatch and soil, some clover and last year's leaves. Colours of v1_050, v1_100, v2_129."""
    rng = np.random.default_rng(seed)
    base = np.array([44, 62, 60], np.float32) + fbm(n, 1, 4, 9)[..., None] * np.array([7, 10, 11])
    im = np.clip(base, 0, 255).astype(np.uint8).copy()
    dens = fbm(n, 2, 1, 4)
    SH = 3
    col = np.array([[52, 104, 92], [44, 92, 78], [60, 118, 108], [66, 120, 124], [48, 84, 72], [84, 132, 142]], float)       # bgr
    dry = np.array([[96, 132, 150], [78, 112, 128]], float)
    N = 120000
    P = rng.uniform(0, n, (N, 2))
    an = rng.uniform(0, 2 * math.pi, N)
    ln = rng.gamma(4.0, 6.5, N)
    sh = np.linspace(0.62, 1.12, N)                                # the upper blades are lit
    for i in range(N):
        d = dens[int(P[i, 1]), int(P[i, 0])]
        if d < -0.55 and rng.random() < 0.5:                       # thin places
            continue
        c = (dry[rng.integers(2)] if rng.random() < 0.10 - 0.05 * d else col[rng.integers(len(col))]) * sh[i] * (1 + 0.10 * d) * rng.uniform(0.86, 1.12)
        a, L = an[i], min(ln[i], 60)
        q = P[i]
        m = q + np.array([math.cos(a), math.sin(a)]) * L * 0.55
        e = m + np.array([math.cos(a + rng.normal(0, .5)), math.sin(a + rng.normal(0, .5))]) * L * 0.45
        pts = np.array([q, m, e])
        for ox in ((0, n) if pts[:, 0].min() < 0 else (0, -n) if pts[:, 0].max() >= n else (0,)):
            for oy in ((0, n) if pts[:, 1].min() < 0 else (0, -n) if pts[:, 1].max() >= n else (0,)):
                cv2.polylines(im, [np.int32((pts + [ox, oy]) * 2 ** SH)], False, c.tolist(), 1 + (L > 34), cv2.LINE_AA, SH)
    for i in range(300):                                           # leaves
        x, y, s, a = rng.uniform(20, n - 20), rng.uniform(20, n - 20), rng.uniform(5, 10), rng.uniform(0, 180)
        c = np.array([[52, 84, 122], [60, 100, 140], [44, 66, 92]][rng.integers(3)], float) * rng.uniform(.8, 1.15)
        cv2.ellipse(im, (int(x), int(y)), (int(s), int(s * .55)), a, 0, 360, c.tolist(), -1, cv2.LINE_AA)
    f = im.astype(np.float32)
    g = cv2.resize(np.tile(cv2.resize(f, (256, 256), interpolation=cv2.INTER_AREA), (3, 3, 1)), None, fx=1, fy=1)
    g = cv2.resize(cv2.GaussianBlur(g, (0, 0), 14)[256:512, 256:512], (n, n), interpolation=cv2.INTER_CUBIC)
    f = f / (g / g.reshape(-1, 3).mean(0)) ** .9                   # no large spots: they repeat every 4 m and show as stripes from above
    f = f * (np.array([60, 107, 96]) / f.reshape(-1, 3).mean(0))    # mean colour as in QA16, measured on the frames
    cv2.imwrite(str(OUT / "qa18_grass.jpg"), np.clip(f, 0, 255).astype(np.uint8), [1, 68])
    g = cv2.GaussianBlur(cv2.cvtColor(np.clip(f, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.2)
    g = cv2.resize(g, (1024, 1024), interpolation=cv2.INTER_AREA)
    dx, dy = np.roll(g, -1, 1) - np.roll(g, 1, 1), np.roll(g, -1, 0) - np.roll(g, 1, 0)
    v = np.dstack([-dx * .035, dy * .035, np.ones_like(g)])
    v /= np.linalg.norm(v, axis=2)[..., None]
    cv2.imwrite(str(OUT / "qa18_grass_n.jpg"), np.clip(v[..., ::-1] * 127.5 + 127.5, 0, 255).astype(np.uint8), [1, 68])


def save_rgba(name, im, colours=160, steps=15):
    """PNG with alpha from a limited set of colours: a third of the size, no visible difference on leaves."""
    from PIL import Image
    a = im[..., 3]
    q = np.asarray(Image.fromarray(im[..., 2::-1].copy()).quantize(colours, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).convert("RGB"))
    a = np.where(a > 250, 255, np.where(a < 5, 0, np.round(a / 255 * steps) * 255 / steps)).astype(np.uint8)
    q = np.where((a == 0)[..., None], cv2.resize(cv2.resize(q, None, fx=1 / 16, fy=1 / 16, interpolation=cv2.INTER_AREA), (q.shape[1], q.shape[0]), interpolation=cv2.INTER_NEAREST), q)
    Image.fromarray(np.dstack([q, a])).save(OUT / name, optimize=True, compress_level=9)
    print(name, (OUT / name).stat().st_size // 1024, "KB")


def bleed(rgb, a, n=24):
    """Colour spreads into the empty pixels so that the edges stay clean in the small mip levels."""
    m = (a > 0.4).astype(np.float32)
    acc = rgb * m[..., None]
    out, w = acc.copy(), m.copy()
    for s in (1, 2, 4, 8, 16, 32, 64):
        b, k = cv2.GaussianBlur(acc, (0, 0), s), cv2.GaussianBlur(m, (0, 0), s)
        t = np.clip(k * 40, 0, 1) * (w < 0.5)
        out = np.where((t > 0)[..., None] & (w < 0.5)[..., None], b / np.maximum(k, 1e-5)[..., None], out)
        w = np.maximum(w, (k > 0.02).astype(np.float32))
    return np.where((w < 0.5)[..., None], out.reshape(-1, 3)[w.reshape(-1) > .5].mean(0), out)


def spray(name, seed, cols, leaf=(15, 9), twigs=26, per=34, droop=0.0, n=512, wood=(40, 48, 58)):
    """Leafy twigs growing from the lower middle of the square: a branch end seen from the side."""
    rng = np.random.default_rng(seed)
    k = 2
    N = n * k
    rgb, al = np.zeros((N, N, 3), np.uint8), np.zeros((N, N), np.uint8)
    L = []
    for t in range(twigs):
        a = -math.pi / 2 + rng.uniform(-1.45, 1.45)
        p = np.array([N * .5 + rng.normal(0, N * .02), N * .93])
        d = np.array([math.cos(a), math.sin(a)])
        s = rng.uniform(.5, .95) * N * (.86 - .26 * abs(a + math.pi / 2))
        pts = [p]
        for i in range(12):
            d = d + rng.normal(0, .10, 2) + np.array([0, droop * i / 12])
            d /= np.linalg.norm(d)
            pts.append(pts[-1] + d * s / 12)
        pts = np.array(pts)
        cv2.polylines(rgb, [np.int32(pts)], False, wood, 3, cv2.LINE_AA)
        cv2.polylines(al, [np.int32(pts)], False, 255, 3, cv2.LINE_AA)
        for j in range(per):
            u = rng.uniform(.25, 1) ** .7 * 11.99
            q = pts[int(u)] + (pts[int(u) + 1] - pts[int(u)]) * (u % 1) + rng.normal(0, N * .022, 2)
            L.append((q, rng.uniform(0, 360)))
    rng.shuffle(L)
    for i, (q, an) in enumerate(L):
        if not (16 < q[0] < N - 16 and 16 < q[1] < N - 16):
            continue
        c = np.array(cols[rng.integers(len(cols))], float) * (0.60 + 0.5 * i / len(L)) * rng.uniform(.88, 1.12)
        w = leaf[0] * rng.uniform(.7, 1.15) * k / 2, leaf[1] * rng.uniform(.6, 1.1) * k / 2
        r = math.radians(an)
        u, v = np.array([math.cos(r), math.sin(r)]) * w[0], np.array([-math.sin(r), math.cos(r)]) * w[1]
        P = np.array([q - u, q - .3 * u + v, q + .25 * u + .85 * v, q + 1.15 * u, q + .25 * u - .85 * v, q - .3 * u - v])
        cv2.fillPoly(rgb, [np.int32(P * 8)], c.tolist(), cv2.LINE_AA, 3)
        cv2.fillPoly(al, [np.int32(P * 8)], 255, cv2.LINE_AA, 3)
        cv2.fillPoly(rgb, [np.int32(np.array([P[0], P[1], P[2], P[3]]) * 8)], np.minimum(c * 1.13, 255).tolist(), cv2.LINE_AA, 3)
    a = cv2.resize(al, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    c = bleed(cv2.resize(rgb, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32) / np.maximum(a, .25)[..., None], a)
    save_rgba(name, np.dstack([np.clip(c, 0, 255), a * 255]).astype(np.uint8))
    print(name, "cover", round(float((a > .5).mean()), 2))


def needles(name, seed=3):
    """Branch of a fir from above, trunk on the left: 512 x 256."""
    rng = np.random.default_rng(seed)
    W, H, k = 512, 256, 2
    rgb, al = np.zeros((H * k, W * k, 3), np.uint8), np.zeros((H * k, W * k), np.uint8)

    def twig(p, d, L, lv):
        q = p + d * L
        c = (np.array([42, 70, 56]) if lv else np.array([36, 50, 58])) * rng.uniform(.8, 1.2)
        cv2.line(rgb, tuple(np.int32(p)), tuple(np.int32(q)), (34, 50, 66), 2, cv2.LINE_AA)
        cv2.line(al, tuple(np.int32(p)), tuple(np.int32(q)), 255, 2, cv2.LINE_AA)
        nr = np.array([-d[1], d[0]])
        for t in np.arange(0, L, 2.6):
            for sg in (-1, 1):
                e = p + d * t + (d * .75 + nr * sg) * rng.uniform(8, 13) * (1 - .4 * t / max(L, 1))
                cc = np.array([[46, 82, 64], [38, 68, 52], [60, 104, 86]][rng.integers(3)], float) * rng.uniform(.8, 1.2)
                cv2.line(rgb, tuple(np.int32(p + d * t)), tuple(np.int32(e)), cc.tolist(), 2, cv2.LINE_AA)
                cv2.line(al, tuple(np.int32(p + d * t)), tuple(np.int32(e)), 255, 2, cv2.LINE_AA)
    o, X = np.array([6., H * k / 2]), np.array([1., 0.])
    for t in np.linspace(.03, .97, 46):
        for sg in (-1, 1):
            w = H * k * .47 * math.sin(math.pi * min(1, .28 + t * .9)) ** .8 * rng.uniform(.8, 1)
            a = sg * rng.uniform(.75, 1.0)
            twig(o + X * t * W * k * .96, np.array([math.cos(a), math.sin(a)]), min(w / abs(math.sin(a)), (W * k - 14 - t * W * k * .96) / max(math.cos(a), .2)), 1)
    twig(o, X, W * k * .975, 0)
    a = cv2.resize(al, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    c = bleed(cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / np.maximum(a, .25)[..., None], a)
    save_rgba(name, np.dstack([np.clip(c, 0, 255), a * 255]).astype(np.uint8))
    print(name, "cover", round(float((a > .5).mean()), 2))


def tuft(name="qa18_tuft.png", seed=8):
    """Grass at the border of the lawn, side view, four different tufts of 0.35 x 0.2 m in a row."""
    rng = np.random.default_rng(seed)
    W, H, k = 512, 128, 3
    rgb, al = np.zeros((H * k, W * k, 3), np.uint8), np.zeros((H * k, W * k), np.uint8)
    for j in range(4):
        x0 = (j + .5) * W * k / 4
        for i in range(70 + 25 * j):
            b = np.array([x0 + rng.normal(0, 30 * k / 2), H * k - 1.])
            h = rng.uniform(.25, .95) * H * k * (.75 + .06 * j)
            lean = rng.normal(0, .42) + (b[0] - x0) / (90 * k)
            m, e = b + [lean * h * .3, -h * .6], b + [np.clip(lean * h * .95, -(W * k / 8 - 8), W * k / 8 - 8), -h]
            e[0], m[0] = np.clip(e[0], x0 - W * k / 8 + 6, x0 + W * k / 8 - 6), np.clip(m[0], x0 - W * k / 8 + 6, x0 + W * k / 8 - 6)
            t = np.linspace(0, 1, 9)[:, None]
            P = (1 - t) ** 2 * b + 2 * t * (1 - t) * m + t * t * e
            w = np.linspace(3.2, .5, 9)[:, None] * k / 2 * np.array([1., 0])
            c = np.array([[60, 124, 108], [52, 104, 90], [72, 138, 134], [96, 140, 156]][rng.choice(4, p=[.35, .3, .25, .1])], float) * rng.uniform(.75, 1.12)
            q = np.int32(np.vstack([P - w, (P + w)[::-1]]) * 8)
            cv2.fillPoly(rgb, [q], c.tolist(), cv2.LINE_AA, 3)
            cv2.fillPoly(al, [q], 255, cv2.LINE_AA, 3)
    a = cv2.resize(al, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    c = bleed(cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / np.maximum(a, .25)[..., None], a)
    save_rgba(name, np.dstack([np.clip(c, 0, 255), a * 255]).astype(np.uint8))
    print(name, "cover", round(float((a > .5).mean()), 2))


def bark(name="qa18_bark.jpg", n=512):
    """Old lime: grey brown ridges along the trunk. The fibres run along U of the picture."""
    def drawn(sd, k):                                            # noise stretched k times along the trunk, still seamless
        z = fbm(n, sd, 4, 8, .7)
        w = cv2.resize(z[:, :n // k], (n, n), interpolation=cv2.INTER_CUBIC)
        e = cv2.resize(np.roll(z, n // 2, 1)[:, :n // k], (n, n), interpolation=cv2.INTER_CUBIC)
        t = np.clip(np.abs(np.linspace(-1, 1, n)) * 2.5 - 1.5, 0, 1)[None]      # cross-fade over the seam
        return w * (1 - t) + np.roll(e, n // 2, 1) * t
    r = np.minimum(np.abs(drawn(12, 8)), np.abs(drawn(13, 6)) + .12)            # fissures where the noise crosses zero
    v = 34 + 66 * np.clip(r / .45, 0, 1) ** .6 + 10 * fbm(n, 14, 5, 9, .8)
    c = np.dstack([v * .88, v * .96, v]) + fbm(n, 9, 2, 4)[..., None] * np.array([0, 4, -1])
    cv2.imwrite(str(OUT / name), np.clip(c, 0, 255).astype(np.uint8), [1, 82])


def details():
    """Small things whose colour differed from the photographs."""
    n = 512
    rng = np.random.default_rng(31)
    # cast stone of the benches and bins, about 95 of 255 (v1_114, v1_092, v2_060)
    g = 96 + 7 * fbm(n, 41, 2, 5) + 8 * rng.normal(0, 1, (n, n)) + 5 * fbm(n, 42, 7, 9)
    cv2.imwrite(str(OUT / "qa18_bench.jpg"), np.clip(np.dstack([g * 1.0, g * 1.0, g * .985]), 0, 255).astype(np.uint8), [1, 80])
    # roof of the shelter from above: greyed plastic with dirt (v2_045); one picture for the whole sheet, 2.08 x 6.49 m
    h, w = 1024, 320
    f1 = cv2.resize(fbm(1024, 43, 2, 7), (w * 2, h))[:, :w]
    f2 = cv2.resize(fbm(1024, 44, 5, 9), (w * 2, h))[:, :w]
    im = np.dstack([128 + 16 * f1, 138 + 17 * f1, 145 + 18 * f1]) + 8 * f2[..., None]
    y, x = np.mgrid[0:h, 0:w]
    edge = np.minimum(np.minimum(x, w - 1 - x), np.minimum(y, h - 1 - y)) / 30.0
    im *= (.72 + .28 * np.clip(edge + .35 * f2, 0, 1))[..., None]
    m = np.clip((f1 + .7 * f2 - .75) * 2.2, 0, 1)[..., None] * .55
    im = im * (1 - m) + np.array([62, 82, 92]) * m
    for i in range(130):                                       # leaves and twigs on the sheet
        q = (int(rng.uniform(4, w - 4)), int(rng.uniform(4, h - 4)))
        cv2.ellipse(im, q, (int(rng.uniform(2, 5)), 2), rng.uniform(0, 180), 0, 360, (44, 66, 92), -1, cv2.LINE_AA)
    cv2.imwrite(str(OUT / "qa18_roof.jpg"), np.clip(im, 0, 255).astype(np.uint8), [1, 84])
    # notice on the lawn: a white plate with grey print that nobody can read on the frames (v2_045)
    im = np.full((360, 256, 3), 226, np.float32)
    cv2.rectangle(im, (24, 22), (231, 46), (120, 116, 112), -1)
    for k in range(17):
        a = 24 + (k % 5 == 0) * 12
        x = a
        while x < 226 - (60 if k % 5 == 4 else 0):
            l = int(rng.integers(8, 30))
            cv2.line(im, (x, 72 + k * 15), (min(x + l, 230), 72 + k * 15), (142, 140, 138), 4)
            x += l + 6
    im = cv2.GaussianBlur(im, (0, 0), .8) + 5 * cv2.resize(fbm(512, 45, 2, 5), (256, 360))[..., None]
    cv2.imwrite(str(OUT / "qa18_sign.jpg"), np.clip(im, 0, 255).astype(np.uint8), [1, 85])
    # bare dark pipes of Q1 and L: 4 m of pipe, V 0.25 is the top (v1_114, v1_022, v1_100)
    h, w = 256, 2048
    a = np.tile(cv2.resize(fbm(512, 46, 1, 5), (w // 2, h)), (1, 2))
    b = np.tile(cv2.resize(fbm(1024, 47, 5, 9), (w // 2, h)), (1, 2))
    c = cv2.GaussianBlur(np.tile(rng.normal(0, 1, (h, w // 2)), (1, 2)).astype(np.float32), (0, 0), 14, sigmaY=.6)
    c /= c.std()
    v = 1 - (np.arange(h) + .5) / h
    top = np.exp(-.5 * ((np.minimum(np.abs(v - .25), 1 - np.abs(v - .25)) + .02 * 0) / .075) ** 2)[:, None]
    val = 56 + 7 * a + 5 * b + 3 * c + top * (34 + 14 * a + 9 * c)
    rust = np.clip(.8 * a + .7 * b - .55, 0, 1) * (1 - .75 * top)
    im = np.dstack([val * 1.02, val * .99, val * .99]) * (1 - .6 * rust[..., None]) + np.array([42, 56, 84]) * (.6 * rust[..., None])
    cv2.imwrite(str(OUT / "qa18_steel.jpg"), np.clip(im, 0, 255).astype(np.uint8), [1, 82])


def bare(seed=61):
    """Trodden earth with a ragged border (4 pictures: a strip that repeats every 3 m, and a round patch under a tree)."""
    n = 512
    rng = np.random.default_rng(seed)
    f1, f2, f3 = fbm(n, seed, 2, 5), fbm(n, seed + 1, 4, 8, .8), rng.normal(0, 1, (n, n))
    for name, W, H in (("qa18_trail.png", 512, 256), ("qa18_bare.png", 512, 512)):
        y, x = np.mgrid[0:H, 0:W]
        g1, g2, g3 = (cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA) if H != n else g for g in (f1, f2, f3))
        d = (1 - np.abs(y / (H - 1) - .5) * 2) if H != n else 1 - np.hypot(x / (W - 1) - .5, y / (H - 1) - .5) * 2
        a = d * (1.5 if H != n else 1.5) - .62 + .46 * g1 + .55 * g2 + .30 * g3
        c = np.array([66, 88, 98], np.float32) * (1 + .10 * g1 + .13 * g2 + .05 * g3)[..., None]
        im = np.clip(c, 0, 255).astype(np.uint8).copy()
        for i in range(260 if H != n else 1100):                 # leaves, needles, small stones
            q = (int(rng.uniform(0, W)), int(rng.uniform(0, H)))
            if H == n or rng.random() < .5:
                cv2.ellipse(im, q, (int(rng.uniform(2, 7)), int(rng.uniform(1, 3))), rng.uniform(0, 180), 0, 360,
                            [(44, 74, 112), (60, 96, 128), (36, 54, 78), (72, 96, 110)][rng.integers(4)], -1, cv2.LINE_AA)
            else:
                cv2.circle(im, q, int(rng.uniform(1, 3)), (112, 122, 128), -1, cv2.LINE_AA)
        a = np.clip((a - .1) * 3 + .5, 0, 1)
        if H == n:
            a[d <= .01] = 0
        a[0] = a[-1] = 0
        save_rgba(name, np.dstack([im, a * 255]).astype(np.uint8), 48, 5)


def main():
    details()
    bare()
    grass()
    lime = [(46, 104, 86), (40, 92, 72), (58, 122, 100), (52, 112, 104)]
    birch = [(54, 116, 104), (48, 104, 88), (66, 134, 126), (60, 122, 120)]
    shrub = [(44, 96, 82), (38, 82, 70), (60, 116, 104), (54, 98, 104)]
    spray("qa18_leaves_lime.png", 21, lime, (17, 13), 30, 46)
    spray("qa18_leaves_birch.png", 22, birch, (11, 8), 30, 62, droop=.55)
    spray("qa18_leaves_bush.png", 23, shrub, (13, 8), 34, 44)
    needles("qa18_spruce.png")
    tuft()
    bark()


if __name__ == "__main__":
    if "--forest" in sys.argv:
        import trees18
        trees18.render_atlas()
    else:
        main()
