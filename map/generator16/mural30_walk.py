"""Wall along the walkway and the short wall beside the canopy, QA30 -> map/textures/qa30_mural_F1.jpg (from qa21_mural_F1.jpg).

Wish of the owner of 31.12.2026: behind the canopy there was a black block and a strange red and black pattern. Neither was on a photo, both
were filled in by hand. The part known from the photos of 2023 (chequerboard, grey and red field, mural21_walk) stays, the rest and the short
wall get the plain white ground of the same painting. The picture is drawn again from s = -15.02 m on and brought to the colours of the atlas.

    python map/generator16/mural30_walk.py        some seconds"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mural21_walk
import murals16 as mu
import paint26 as p26
import wall16 as w16

TEX = HERE.parent / "textures"
PX, GUT, ROW, W = w16.PX, w16.GUT, w16.ROW, w16.W
_, S = w16.full_line()
NEW, STEP, END = -15.02, float(S[3]), float(S[4])                  # edge of the grey panel, step up from the lower deck, corner at the canopy


def main():
    im = cv2.imread(str(TEX / "qa21_mural_F1.jpg")).astype(np.float32)
    s0 = mural21_walk.RANGE[0]
    c = p26.Canvas(s0, END + .3)
    mural21_walk.draw(c)
    i, j = int(round((-10.3 - s0) * PX)), int(round((STEP - s0) * PX))
    c.im[:, i:j] = c.im[:, i - 1:i]                                # black band under the edge up to the step
    c.im[:, j:] = p26.rgb(mural21_walk.WHITE)                      # the short wall has its own dark slab on top
    # grain of the concrete under the paint
    T = mu.tile()
    gr = T.mean(axis=2) / cv2.GaussianBlur(T, (0, 0), 6).mean(axis=2)
    gr = np.tile(gr, (1, c.w // gr.shape[1] + 1))[:c.h, :c.w]
    z = p26.Z1 - (np.arange(c.h) + .5) / PX
    big = cv2.GaussianBlur(np.random.default_rng(3).normal(0, 1, (c.h // 8, c.w // 8)).astype(np.float32), (0, 0), 5)
    big = cv2.resize(big / big.std(), (c.w, c.h), interpolation=cv2.INTER_CUBIC)
    # colours of the atlas: read off where the old and the new drawing are the same
    r = 6                                                          # strip k = -2
    x = lambda s, k: int(round((s - (k * w16.CORE - w16.MARG)) * PX))
    a, b = -18.3, -14.35
    A = c.im[:, int(round((a - s0) * PX)):int(round((b - s0) * PX))]
    B = im[r * ROW + GUT:r * ROW + GUT + c.h, x(a, -2):x(a, -2) + A.shape[1]]
    lo = (z > .20) & (z < 1.12)
    A, B = A[lo][::3, ::3].reshape(-1, 3), B[lo][::3, ::3].reshape(-1, 3)
    G = np.column_stack([A, np.ones(len(A))])
    w = np.ones(len(A))
    for _ in range(6):                                             # outlines and marker lines do not count
        Q = np.linalg.lstsq(G * w[:, None], B * w[:, None], rcond=None)[0]
        w = 1 / (1 + (np.linalg.norm(G @ Q - B, axis=1) / 10) ** 2)
    print("colour fit, median error", round(float(np.median(np.linalg.norm(G @ Q - B, axis=1))), 1))
    n = c.im @ Q[:3].astype(np.float32) + Q[3].astype(np.float32)
    n *= ((.45 + .55 * np.clip(gr, .8, 1.2)) * (1 + .018 * big))[..., None]
    dirt = (.40 * np.clip((.10 - z) / .10, 0, 1)[:, None] * np.clip(.55 + .25 * big, 0, 1))[..., None]
    n = np.clip(n * (1 - dirt) + p26.rgb("#6f6d69") * dirt, 0, 255)
    for k in (-2, -1):
        o = x(s0, k)                                               # column of the atlas where the canvas begins
        j0, j1 = max(x(NEW, k), 0), min(x(END, k), W)
        q = im[(k % w16.ROWS) * ROW:(k % w16.ROWS + 1) * ROW]
        q[GUT:GUT + c.h, j0:j1] = n[:, j0 - o:j1 - o]
        q[:GUT, j0:j1], q[GUT + c.h:, j0:j1] = q[GUT, j0:j1], q[GUT + c.h - 1, j0:j1]
        j0 = max(x(STEP, k), 0)                                  # dark front edge of the slab on the short wall, as along the court (mural21_wall.slab)
        g = np.random.default_rng(9).normal(0, 1, (164, j1 - j0)).astype(np.float32)
        g, b_ = cv2.GaussianBlur(g, (0, 0), 1.2), cv2.GaussianBlur(g, (0, 0), 20)
        q[:164, j0:j1] = np.array((44, 41, 40), np.float32) + (g / g.std() * 2 + b_ / b_.std() * 2)[..., None]
    dst = TEX / "qa30_mural_F1.jpg"
    Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)[..., ::-1]).save(dst, quality=82, subsampling=2, optimize=True)
    print(dst.name, dst.stat().st_size)


if __name__ == "__main__":
    main()
