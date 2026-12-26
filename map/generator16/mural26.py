"""Assemble the paint of the F1 wall into the atlas of wall16 (strips of 11 m in 8 rows).

  python map/generator16/mural26.py              state of 2026 -> map/textures/qa17_mural_F1.jpg
  python map/generator16/mural26.py --paint 2023 state of 2023 -> map/textures/qa18_mural_F1.jpg (lettering МЫТИЩИ; used by QA18)

2026: walkway wall (mural21_walk), wall behind the canopy (mural26_canopy), Mari panel, Russian panel, geometric panel up to s = 32.6 m,
all drawn as own shapes. East of that no picture of 2026 was found: the paint of 2023 from the friend's photos (qa16_mural_F1.jpg) stays."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mural21_walk
import mural23_gap
import mural26_canopy
import mural26_geo
import mural26_mari
import mural26_rus
import paint26 as p26
import wall16 as w16

TEX = HERE.parent / "textures"
PX, GUT, ROW, W = w16.PX, w16.GUT, w16.ROW, w16.W
S0, S1 = -24.6, w16.CORE * w16.N + w16.MARG       # the whole unrolled wall
ORANGE, BLACK = "#e0860f", "#1a1c1f"
SEAM = 32.6                                       # seen in 2026 up to 32.1


def old_wall():
    """The wall of 2023 unrolled again from its six strips."""
    at = cv2.imread(str(TEX / "qa16_mural_F1.jpg"))
    n, m = int(round(w16.CORE * PX)), int(round(w16.MARG * PX))
    L = [at[i * ROW + GUT:(i + 1) * ROW - GUT, m:m + n] for i in range(w16.N)]
    return np.hstack(L + [at[(w16.N - 1) * ROW + GUT:w16.N * ROW - GUT, m + n:]]).astype(np.float32)


def layer(mod, a, b):
    c = p26.Canvas(*mod.RANGE)
    mod.draw(c)
    i, j = int(round((a - mod.RANGE[0]) * PX)), int(round((b - mod.RANGE[0]) * PX))
    return c.im[:, i:j]


def bands(c, top):
    """Painted face of the coping: black, orange over the Mari panel with a slanted cut at its right end; a white disc further east."""
    z = p26.Z1 - (np.arange(c.h) + .5) / PX
    s = c.s0 + (np.arange(c.w) + .5) / PX
    o = p26.rgb(ORANGE)
    k = p26.rgb(BLACK)
    e = cv2.GaussianBlur((z[:, None] > top[None, :] - .104).astype(np.float32), (0, 0), .5)[..., None]
    zone = ((s > -10.09) & (s < SEAM)).astype(np.float32)[None, :, None]
    cut = np.clip((11.02 + (top[None, :] + .03 - z[:, None]) * 1.9 - s[None, :]) / .006, 0, 1) * (s > 0)
    col = k * (1 - cut[..., None]) + o * cut[..., None]
    c.im = c.im * (1 - e * zone) + col * (e * zone)
    c.fill(p26.ell((26.10, 1.80), .036), "#d8d9d8")
    # shadow and drips under the coping
    d = np.clip((z[:, None] - (top[None, :] - .16)) / .056, 0, 1)[..., None] * (1 - e) * zone
    c.im *= 1 - .22 * d


def main(paint="2026", dbg=None):
    import murals16 as mu
    f, S = w16.full_line()
    n = int(round((S1 - S0) * PX))
    c = p26.Canvas(S0, S0 + n / PX, 60)
    base = old_wall()
    i0 = int(round(-S0 * PX))
    c.im[:, i0:i0 + base.shape[1]] = base[:, :n - i0]
    new = [(mural21_walk, -21.4, -10.09), (mural26_canopy, -8.45, 0.0)]
    if paint == "2026":
        new += [(mural26_mari, 0.0, 11.262), (mural26_rus, 11.262, 17.21), (mural26_geo, 17.21, SEAM)]
    p26.GREY[:] = p26.COOL
    i, j = int(round((-10.09 - S0) * PX)), int(round((-8.45 - S0) * PX))
    c.im[:, i:j] = p26.rgb("#101719")
    for mod, a, b in new:
        im = layer(mod, a, b)
        i = int(round((a - S0) * PX))
        c.im[:, i:i + im.shape[1]] = im
        print(mod.__name__, a, b, flush=True)
    s = S0 + (np.arange(n) + .5) / PX
    top = np.interp(s, S, f[:, 2])
    if paint == "2023":
        # the letters are seen more and more along the wall towards the right: the width of the blur grows, sharpen across it only
        i, j = int((5.0 - S0) * PX), int((11.3 - S0) * PX)
        im, t = c.im[:, i:j], np.linspace(0, 1, j - i)[None, :, None]
        for sg, k in ((3, .55), (8, .75)):
            im = im + (im - cv2.GaussianBlur(im, (0, 0), sigmaX=sg, sigmaY=1)) * k * t
        c.im[:, i:j] = np.clip(im, 0, 255)
        mural23_gap.draw(c)                                       # the smeared part of the old photograph, drawn again
    if paint == "2026":
        c.line([(SEAM, 1.72), (SEAM - .004, .0)], .02, 40, .003)
        bands(c, top)
    # concrete relief under the paint, thin dirt at the foot of the drawn part
    T = mu.tile()
    gr = T.mean(axis=2) / cv2.GaussianBlur(T, (0, 0), 6).mean(axis=2)
    gr = np.tile(gr, (1, n // gr.shape[1] + 1))[:c.h, :n]
    k = (.45 + .55 * np.clip(gr, .8, 1.2))[..., None]
    z = p26.Z1 - (np.arange(c.h) + .5) / PX
    big = cv2.GaussianBlur(np.random.default_rng(3).normal(0, 1, (c.h // 8, n // 8)).astype(np.float32), (0, 0), 5)
    big = cv2.resize(big / big.std(), (n, c.h), interpolation=cv2.INTER_CUBIC)
    dirt = np.clip((.13 - z) / .13, 0, 1)[:, None] * np.clip(.55 + .25 * big, 0, 1)
    drawn = np.zeros(n, bool)
    for _, a, b in new:
        drawn |= (s > a) & (s < b)
    drawn |= (s > -10.1) & (s < -8.4)
    if paint == "2023":
        drawn |= (s > 11.05) & (s < 15.46)
    new_im = c.im * k * (1 + .018 * big)[..., None]
    new_im = new_im * (1 - .55 * dirt[..., None]) + p26.rgb("#6f6d69") * .55 * dirt[..., None]
    img = np.clip(np.where(drawn[None, :, None], new_im, c.im), 0, 255).astype(np.uint8)
    at = np.zeros((w16.H, W, 3), np.uint8)
    pad = W
    ext = cv2.copyMakeBorder(img, GUT, GUT, pad, pad, cv2.BORDER_REPLICATE)
    for q in range(-w16.NEG, w16.N):
        o = int(round((q * w16.CORE - w16.MARG - S0) * PX)) + pad
        r = q % w16.ROWS
        at[r * ROW:(r + 1) * ROW] = ext[:, o:o + W]
    out = TEX / ("qa17_mural_F1.jpg" if paint == "2026" else "qa18_mural_F1.jpg")
    cv2.imwrite(str(out), at, [1, 90 if paint == "2026" else 84])
    print(out.name, at.shape, round(out.stat().st_size / 1e6, 2), "MB")
    if dbg:
        cv2.imwrite(dbg, img)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[a.index("--paint") + 1] if "--paint" in a else "2026", a[a.index("--dbg") + 1] if "--dbg" in a else None)
