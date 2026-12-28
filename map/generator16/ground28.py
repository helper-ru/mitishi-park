"""QA28: the lawn. qa28_grass.jpg (4 x 4 m, repeats) is a mown summer lawn, greener than the picture of QA18 (oqmtNkTQvYE, v1_046); on it lie patches with
a frayed edge, qa28_patches.png, so that the lawn does not look like one carpet: earth with needles and old leaves under the trees (v1_092, v2_129),
lush clover, dry thin places, daisies and dandelions."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nature18  # noqa: E402
from nature18 import fbm  # noqa: E402

TEX = HERE.parent / "textures"
nature18.OUT = TEX
SH = 3
GREEN = np.array([[42, 98, 74], [36, 86, 62], [48, 112, 86], [58, 122, 100], [40, 82, 64], [66, 130, 118]], float)       # bgr
DRY = np.array([[92, 134, 148], [74, 114, 124]], float)


def blades(im, rng, N, n, length, cols, wrap=True, mask=None, al=None, dry=.06, w=1):
    """Short strokes in all directions, the later ones lighter. mask: only where it is above a random number."""
    P = rng.uniform(0, n, (N, 2))
    an, ln, u = rng.uniform(0, 2 * math.pi, N), rng.gamma(4.0, length / 4, N), rng.random(N)
    sh = np.linspace(.56, 1.16, N)
    for i in range(N):
        q = P[i]
        if mask is not None and mask[int(q[1]), int(q[0])] < u[i]:
            continue
        c = (DRY[rng.integers(2)] if rng.random() < dry else cols[rng.integers(len(cols))]) * sh[i] * rng.uniform(.86, 1.12)
        L = min(ln[i], length * 2.2)
        m = q + np.array([math.cos(an[i]), math.sin(an[i])]) * L * .55
        e = m + np.array([math.cos(an[i] + rng.normal(0, .5)), math.sin(an[i] + rng.normal(0, .5))]) * L * .45
        p = np.array([q, m, e])
        for ox in ((0, n) if wrap and p[:, 0].min() < 0 else (0, -n) if wrap and p[:, 0].max() >= n else (0,)):
            for oy in ((0, n) if wrap and p[:, 1].min() < 0 else (0, -n) if wrap and p[:, 1].max() >= n else (0,)):
                k = [np.int32((p + [ox, oy]) * 2 ** SH)]
                cv2.polylines(im, k, False, c.tolist(), w + (L > length * 1.5), cv2.LINE_AA, SH)
                if al is not None:
                    cv2.polylines(al, k, False, 255, w + (L > length * 1.5), cv2.LINE_AA, SH)


def grass(n=1536, seed=28):
    rng = np.random.default_rng(seed)
    f = fbm(n, 1, 4, 8)
    im = np.clip(np.array([34, 56, 48], np.float32) + f[..., None] * np.array([7, 10, 10]), 0, 255).astype(np.uint8).copy()
    dens = np.clip(.80 + .5 * fbm(n, 2, 2, 5), .30, 1)
    blades(im, rng, 98000, n, 20, GREEN, mask=dens)
    for i in range(110):                                          # clover leaves, a few old leaves
        x, y, s = rng.uniform(16, n - 16), rng.uniform(16, n - 16), rng.uniform(3, 5)
        if i % 5:
            for k in range(3):
                a = k * 2.094 + x
                cv2.circle(im, (int(x + s * math.cos(a)), int(y + s * math.sin(a))), int(s * .8), (52, 112, 78), -1, cv2.LINE_AA)
        else:
            cv2.ellipse(im, (int(x), int(y)), (int(s * 1.3), int(s * .8)), rng.uniform(0, 180), 0, 360, (62, 104, 136), -1, cv2.LINE_AA)
    f = im.astype(np.float32)
    g = np.tile(cv2.resize(f, (256, 256), interpolation=cv2.INTER_AREA), (3, 3, 1))
    g = cv2.resize(cv2.GaussianBlur(g, (0, 0), 14)[256:512, 256:512], (n, n), interpolation=cv2.INTER_CUBIC)
    f = f / (g / g.reshape(-1, 3).mean(0)) ** .9                   # no large spots: they repeat every 4 m
    f = f * (np.array([50, 104, 82]) / f.reshape(-1, 3).mean(0))
    f = np.clip(f, 0, 255).astype(np.uint8)
    cv2.imwrite(str(TEX / "qa28_grass.jpg"), f, [1, 62])
    g = cv2.resize(cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.0), (768, 768), interpolation=cv2.INTER_AREA)
    dx, dy = np.roll(g, -1, 1) - np.roll(g, 1, 1), np.roll(g, -1, 0) - np.roll(g, 1, 0)
    v = np.dstack([-dx * .030, dy * .030, np.ones_like(g)])
    v /= np.linalg.norm(v, axis=2)[..., None]
    cv2.imwrite(str(TEX / "qa28_grass_n.jpg"), np.clip(v[..., ::-1] * 127.5 + 127.5, 0, 255).astype(np.uint8), [1, 66])
    print("grass", (TEX / "qa28_grass.jpg").stat().st_size // 1024, (TEX / "qa28_grass_n.jpg").stat().st_size // 1024, "KB")


def patches(c=512):
    """2 x 2 pictures, one shows 5 m: earth with litter, clover; dry grass, flowers."""
    out = np.zeros((2 * c, 2 * c, 4), np.uint8)
    y, x = np.mgrid[0:c, 0:c]
    r = np.hypot(x / (c - 1) - .5, y / (c - 1) - .5) * 2
    for k in range(4):
        rng = np.random.default_rng(280 + k)
        f1, f2 = fbm(c, 40 + k, 1, 4), fbm(c, 50 + k, 4, 7, .8)
        d = np.clip((.80 + .20 * f1 + .10 * f2 - r) * 1.9, 0, 1)      # 1 in the middle, ragged fall to the edge
        d[r > .97] = 0
        al = np.zeros((c, c), np.uint8)
        if k == 0:
            im = np.clip(np.array([54, 78, 86], np.float32) * (1 + .10 * f1 + .13 * f2)[..., None], 0, 255).astype(np.uint8).copy()
            for _ in range(1500):
                q = (int(rng.uniform(0, c)), int(rng.uniform(0, c)))
                cv2.ellipse(im, q, (int(rng.uniform(2, 5)), int(rng.uniform(1, 3))), rng.uniform(0, 180), 0, 360,
                            [(50, 78, 106), (64, 98, 120), (44, 62, 78), (70, 96, 108), (50, 90, 92)][rng.integers(5)], -1, cv2.LINE_AA)
            al[(d * 1.25 - .28 + .20 * f2 + rng.normal(0, .12, (c, c))) > .28] = 255
            blades(im, rng, 15000, c, 7, GREEN * .95, False, np.clip(1.10 - .95 * d, .18, 1) * (d > .02), None, .15)      # grass grows into it
        elif k == 1:
            im = np.full((c, c, 3), (38, 82, 56), np.uint8)
            for _ in range(26000):
                q = (int(rng.uniform(0, c)), int(rng.uniform(0, c)))
                if d[q[1], q[0]] < rng.random():
                    continue
                col = np.array([(46, 108, 72), (40, 96, 62), (54, 120, 84), (62, 128, 96)][rng.integers(4)], float) * rng.uniform(.8, 1.15)
                s = int(rng.integers(1, 4))
                cv2.circle(im, q, s, col.tolist(), -1, cv2.LINE_AA)
                cv2.circle(al, q, s, 255, -1)
        else:
            im = np.full((c, c, 3), (56, 106, 98) if k == 2 else (46, 100, 78), np.uint8)
            cols = np.array([[62, 114, 112], [54, 108, 94], [70, 126, 124], [50, 102, 84]], float) if k == 2 else GREEN * 1.08
            blades(im, rng, 44000 if k == 2 else 26000, c, 6, cols, False, d * (.8 if k == 2 else .6), al, .12 if k == 2 else .02)
            if k == 3:
                for _ in range(330):
                    q = (int(rng.uniform(0, c)), int(rng.uniform(0, c)))
                    if d[q[1], q[0]] < rng.random():
                        continue
                    col, s = ((64, 210, 236), 2) if rng.random() < .45 else ((226, 232, 232), 2)      # dandelions, daisies
                    cv2.circle(im, q, s, col, -1, cv2.LINE_AA), cv2.circle(al, q, s, 255, -1)
        al[r > .98] = 0
        i, j = divmod(k, 2)
        f = nature18.bleed(im.astype(np.float32), al / 255.0) if k else im
        out[i * c:(i + 1) * c, j * c:(j + 1) * c] = np.dstack([np.clip(f, 0, 255), al]).astype(np.uint8)
        print("patch", k, "cover", round(float((al > 127).mean()), 2))
    nature18.save_rgba("qa28_patches.png", out, 72, 1)


if __name__ == "__main__":
    grass()
    patches()
