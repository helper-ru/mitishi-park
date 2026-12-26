"""Court wall, walkway wall and the 2026 pieces in the pocket, cleaned (the owner's wish of 26.12.2026)
 -> map/textures/qa19_mural_F1.jpg (from qa18_mural_F1.jpg) and qa19_mural_Q2.jpg (from qa17_mural_Q2.jpg).

The pictures stay as they are. Removed: marker scribbles, the paper stuck on the wall, a chipped patch, the shadow of a passer-by and the
leftovers between two photographs, the cut lettering under the pipe of S1. Colours and contrast are lifted a little.
Coordinates: row of the texture and pixels inside it; a row repeats the last 886 px of the row before it."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
TEX = HERE.parent / "textures"
ROW, STEP = 672, 3210


def poly(shape, P, s=1.2):
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [np.array(P, np.int32)], 255)
    return cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), s)[..., None]


def paint(r, P, col, s=1.2, noise=1.6, seed=1):
    """Fill with a colour that carries the light grain of the painted wall."""
    n = cv2.GaussianBlur(np.random.default_rng(seed).normal(0, 1, r.shape[:2]).astype(np.float32), (0, 0), 2.2)
    m = poly(r.shape, P, s)
    r[:] = r * (1 - m) + (np.array(col, np.float32) + (n / n.std() * noise)[..., None]) * m


def heal(r, m, rad=6):
    r[:] = cv2.inpaint(np.clip(r, 0, 255).astype(np.uint8), (m > 0).astype(np.uint8), rad, cv2.INPAINT_TELEA)


def box(r, x0, y0, x1, y1):
    m = np.zeros(r.shape[:2], np.uint8)
    m[y0:y1, x0:x1] = 1
    return m


def fresh(c, vib, sat=1.12, con=0.22, lift=0.0):
    """Colour of fresh paint; greys, black and white stay neutral."""
    hsv = cv2.cvtColor(np.clip(c / 255, 0, 1).astype(np.float32), cv2.COLOR_BGR2HSV)
    S, V = hsv[..., 1], hsv[..., 2]
    k = np.clip((S - 0.08) / 0.12, 0, 1)
    S1 = np.clip(S * sat, 0, 1)
    S1 = S1 * (1 - vib) + vib * (1 - (1 - S1) ** 1.8)
    hsv[..., 1] = S * (1 - k) + S1 * k
    hsv[..., 2] = np.clip(V + con * (V * V * (3 - 2 * V) - V) + lift * k * V * (1 - V), 0, 1)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR) * 255


def wall():
    im = cv2.imread(str(TEX / "qa18_mural_F1.jpg")).astype(np.float32)
    R = [im[i * ROW:(i + 1) * ROW] for i in range(8)]
    black, white, dark = (40, 37, 34), (209, 205, 203), (54, 51, 49)
    # paper on the purple creature and a small white scrawl beside it
    r = R[2]
    a, b = r[160:266, 1024:1036].mean(axis=1), r[160:266, 1134:1146].mean(axis=1)
    t = np.linspace(0, 1, 98)[None, :, None]
    q = cv2.GaussianBlur((a[:, None] * (1 - t) + b[:, None] * t).astype(np.float32), (0, 0), 2)
    r[160:266, 1036:1134] = q + 0.8 * (r[160:266, 1150:1248] - cv2.GaussianBlur(r[160:266, 1150:1248], (0, 0), 2))
    r[146:160, 1036:1134] = r[146:160, 1000:1036].mean(axis=1, keepdims=True)
    heal(r, box(r, 1470, 165, 1512, 222), 9)
    # shadow of a passer-by on the white field, rubbish between two photographs next to the bird
    m = poly(r.shape, [(2050, 70), (2384, 70), (2378, 520), (2300, 560), (2050, 500)], 1.5)[..., 0]
    lum = r.mean(axis=2)
    t = (m * np.clip((lum - 100) / 30, 0, 1))[..., None]
    r[:] = r * (1 - t) + (np.array(white, np.float32) + 0.35 * (r - cv2.GaussianBlur(r, (0, 0), 6))) * t
    paint(r, [(1946, 300), (2060, 300), (2060, 512), (1946, 512)], white)
    paint(r, [(1946, 540), (2075, 540), (2075, 640), (1946, 640)], black)
    paint(r, [(1940, 512), (2085, 512), (2085, 545), (1940, 545)], black)
    # chipped patch between the orange figure and the stripes
    paint(r, [(3262, 146), (3330, 163), (3480, 178), (3622, 188), (3612, 238), (3598, 275), (3572, 312), (3560, 366), (3000, 366), (3000, 338), (3180, 303), (3262, 245)], black)
    # scribble over a stripe: thin light gaps inside the black are closed
    q = r[215:372, 3790:4000]
    s = cv2.morphologyEx(np.clip(q, 0, 255).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
    k = poly(r.shape, [(3800, 365), (3796, 300), (3850, 262), (3925, 222), (3980, 222), (3950, 262), (3905, 330), (3880, 365)], 2)[215:372, 3790:4000]
    q[:] = q * (1 - k) + s.astype(np.float32) * k
    # two marker scrawls on the edge of the deck
    for x0, y0, x1, y1 in ((2432, 30, 2530, 62), (3128, 74, 3192, 112)):
        q = r[y0:y1, x0:x1]
        q[:] = np.minimum(q, np.median(np.concatenate([r[y0:y1, x0 - 40:x0], r[y0:y1, x1:x1 + 40]], axis=1), axis=1)[:, None] + 3)
    R[3][:, :886] = r[:, STEP:]
    # lettering of a sticker left on the edge of the deck
    r = R[3]
    paint(r, [(1165, 131), (1430, 131), (1430, 168), (1165, 168)], np.median(r[140:165, 1090:1155].reshape(-1, 3), axis=0), 2, 1.5)
    q = r[285:347, 900:1760]
    s = cv2.morphologyEx(np.clip(q, 0, 255).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    q[:] = np.minimum(q, s + 6.0)
    # scrawl like a dry bush: the dark check pattern goes on, the white wedge gets its edge back
    r[178:276, 3553:3723] = r[178:276, 3383:3553]
    paint(r, [(3553, 276), (3738, 262), (3738, 352), (3425, 352), (3500, 314), (3553, 304)], dark)
    paint(r, [(3500, 276), (3553, 269), (3738, 255), (3722, 274), (3680, 291), (3560, 303), (3505, 299)], (184, 180, 178), 1.2, 1.5)
    R[4][:, :886] = r[:, STEP:]
    # a piece of another photograph: its white and black are brought to those beside it
    r = R[4]
    m = poly(r.shape, [(880, 192), (1142, 232), (1142, 372), (954, 378), (890, 276)], 2)
    r[:] = r * (1 - m) + np.clip((r - 40) * 1.24 + 36, 0, 236) * m
    # marker scribbles on the walkway wall
    r = R[6]
    g = r.min(axis=2)
    for x0, y0, x1, y1, lim in ((2545, 360, 2700, 450, None), (2585, 438, 2795, 598, 165)):
        b = box(r, x0, y0, x1, y1)
        d = (r[..., 2] < 140) if lim is None else (g < lim) & (r[..., 2] < 185)
        k, lab, st, _ = cv2.connectedComponentsWithStats((b & d).astype(np.uint8))
        keep = np.array([False] + [st[i, 4] / max(st[i, 2] * st[i, 3], 1) < (0.6 if lim is None else 0.45) or st[i, 4] < 600 for i in range(1, k)])
        heal(r, cv2.dilate(keep[lab].astype(np.uint8), np.ones((7, 7), np.uint8)), 6)
    out = fresh(im, 0.30, lift=0.25)
    dst = TEX / "qa19_mural_F1.jpg"
    cv2.imwrite(str(dst), np.clip(out, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 88, cv2.IMWRITE_JPEG_OPTIMIZE, 1])
    print(dst.name, dst.stat().st_size)


def pocket():
    im = cv2.imread(str(TEX / "qa17_mural_Q2.jpg")).astype(np.float32)
    h, w = im.shape[:2]
    # the second strip begins at 0.54 of the height; what is left of FK-RAMPS.RU lies on its upper edge at 0.42 .. 0.50 of the width
    y0, x0, x1 = int(0.553 * h), int(0.434 * w), int(0.492 * w)
    q = im[y0:y0 + int(0.02 * h), x0:x1]
    im[y0 - 4:y0 + int(0.02 * h), x0:x1] = cv2.GaussianBlur(np.repeat(im[y0 + int(0.024 * h):y0 + int(0.026 * h), x0:x1].mean(axis=0, keepdims=True), q.shape[0] + 4, axis=0), (0, 0), 3)
    dst = TEX / "qa19_mural_Q2.jpg"
    cv2.imwrite(str(dst), np.clip(fresh(im, 0.35, lift=0.2), 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 90, cv2.IMWRITE_JPEG_OPTIMIZE, 1])
    print(dst.name, dst.stat().st_size)


if __name__ == "__main__":
    wall()
    pocket()
