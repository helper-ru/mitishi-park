"""Paint in the bowl, state of 30 August 2026 -> map/textures/qa17_mural_bowl.jpg

The pictures are the same as in 2023 (friend's photos, qa16_mural_bowl.jpg) but worn down to pale remains. How much of every colour is left
was measured on a frame of 30.08.2026 laid onto the east half of Q3: blue and orange 25-30 %, red 20 %, dark colours nothing, the middle of
the wall almost bare. L was measured on the park's video of 25.08.2026 laid onto the ground (its south half; the rest by analogy): about 60 %
of the yellow, half of the red, the dark splash and the grey ball are still there, the shadow under the letters is gone. The west half of Q3 is
nearly bare on the same video. No view of the east side of the spine exists: the same wear by analogy. New tags of 2026 are own strokes."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import murals16 as mu
from paint26 import curve

A = json.loads((HERE / "murals.json").read_text())["bowl"]
W, H = 4096, 4237
WEAR = {"Q3E": 1.0, "L": 1.05, "Q3W": 1.15, "S2": 1.25}


def noise(shape, s, seed, ay=1.0):
    r = np.random.default_rng(seed)
    h, w = shape
    n = r.normal(0, 1, (int(h / s / ay) + 3, int(w / s) + 3)).astype(np.float32)
    n = cv2.resize(cv2.GaussianBlur(n, (0, 0), .8), (w, h), interpolation=cv2.INTER_CUBIC)
    return n / n.std()


def stroke(cov, to, pts, a, b, n=8):
    """Marker line: an ellipse of half axes a, b metres (flatter across the slope) moved along a smooth curve; cov is in atlas pixels."""
    P = curve(pts, n=n) if len(pts) > 2 else np.asarray(pts, float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    t = np.arange(0, d[-1], .004)
    for x, y in np.column_stack([np.interp(t, d, P[:, 0]), np.interp(t, d, P[:, 1])]):
        u, v, k = to(x, y)
        cv2.ellipse(cov, (int(u * 16), int(v * 16)), (max(1, int(a * k * 16)), max(1, int(b * k * 16))), 0, 0, 360, 1.0, -1, cv2.LINE_AA, 4)


def patch(name, old, T):
    x0, y0, wm, hm = A[name]["rect"]
    ax, ay, aw, ah = A[name]["atlas"]
    c0, c1 = int(round(ax * W)), int(round((ax + aw) * W))
    r0, r1 = int(round((1 - ay - ah) * H)), int(round((1 - ay) * H))
    o = old[r0:r1, c0:c1].astype(np.float32)
    h, w = o.shape[:2]
    X, Y = np.meshgrid(x0 + (np.arange(w) + .5) / w * wm, y0 + hm - (np.arange(h) + .5) / h * hm)
    ix, iy = np.floor(X / mu.MM).astype(int) % T.shape[1], (T.shape[0] - 1 - np.floor(Y / mu.MM).astype(int)) % T.shape[0]
    base = T[iy, ix]
    s = cv2.GaussianBlur(o, (0, 0), 2.2) / T.reshape(-1, 3).mean(axis=0)
    B, G, R = s[..., 0], s[..., 1], s[..., 2]
    f = lambda v, a, b: np.clip((v - a) / (b - a), 0, 1)
    blue, warm = f(B - R, .06, .3), f(R - B, .06, .3)
    orange = warm * f(G - B, .0, .14)
    green = f(G - np.maximum(R, B), .02, .15)
    light = f(s.min(axis=2), 1.06, 1.16)
    dark = f(-s.mean(axis=2), -.80, -.62)
    keep = .10 + .25 * blue + .11 * warm + .13 * orange + .12 * green + .18 * light
    keep *= 1 - .9 * dark * (1 - .6 * np.maximum(np.maximum(blue, warm), green))
    if name == "L":
        xb = np.interp(Y, [20.0, 22.9, 24.4, 25.4, 27.5], [37.1, 37.2, 35.7, 34.8, 33.4])           # foot of the letters
        keep = .06 + np.maximum.reduce([.36 * warm + .22 * orange, .50 * light, .52 * np.maximum(dark, .8 * f(-s.mean(axis=2), -.97, -.88)) * f(X - xb, -.1, .3), .3 * blue * f(X - xb, -.1, .3)])
    if name == "Q3E":
        keep *= 1 - .72 * f(X, 38.1, 38.9) * (1 - f(X, 41.6, 42.6)) * (1 - .35 * blue)
        keep *= 1 + .5 * f(X, 41.8, 43.5)
    keep *= 1 - .4 * green                          # sun-bleached: no neon left
    q = noise((h, w), 60, 1) * .30 + noise((h, w), 16, 2) * .30 + noise((h, w), 4, 3) * .32 + noise((h, w), 1.6, 4) * .22
    keep = np.clip(keep * WEAR[name] * np.clip(1 + .85 * q, .08, 2.1), 0, .9)
    # a dark spot with little colour that is not part of a picture (damp patches, joints, crack filler) stays as it is
    if name == "Q3W":
        keep = np.maximum(keep, f(X, 24.6, 24.9) * f(Y, 5.9, 6.2) * f(-X, -29, -28.7))
    chalk = 1 + .10 * np.clip(blue + warm + green, 0, 1)[..., None]
    n = base + (np.clip(o * chalk, 0, 255) - base) * keep[..., None]
    if name == "Q3E":
        k = w / wm
        to = lambda x, y: ((x - x0) * k, (y0 + hm - y) * k, k)
        gr = np.clip(T.mean(axis=2) / cv2.GaussianBlur(T, (0, 0), 6).mean(axis=2), .8, 1.2)[iy, ix][..., None]

        def put(cov, col, a):
            cov = cv2.GaussianBlur(cov, (0, 0), .9)[..., None] * a
            return n * (1 - cov) + np.array(col[::-1], np.float32) * (.4 + .6 * gr) * cov
        # later pale fill-ins: two pink bubbles, a cream swoosh, an orange tip, crumbs of blue and yellow
        thin = np.clip(.9 + .5 * q, .15, 1.2)
        for pts, col, a in (([(38.24, 3.43), (37.91, 3.41), (37.70, 3.48), (37.78, 3.56), (38.07, 3.575), (38.28, 3.51)], (228, 172, 178), .62), ([(38.16, 3.59), (37.87, 3.59), (37.78, 3.70), (37.99, 3.77), (38.21, 3.73), (38.30, 3.65)], (230, 178, 182), .60),
                            ([(38.77, 4.20), (38.20, 4.13), (37.81, 3.95), (37.74, 3.80), (37.55, 3.95), (37.62, 4.12), (37.87, 4.25), (38.20, 4.29), (38.58, 4.27)], (226, 222, 182), .55), ([(37.26, 3.67), (37.02, 3.70), (37.15, 3.85), (37.40, 3.89), (37.42, 3.78)], (232, 158, 82), .55), ([(41.46, 4.11), (41.27, 4.14), (41.30, 4.20), (41.46, 4.20), (41.51, 4.17)], (128, 184, 214), .7)):
            c = np.zeros((h, w), np.float32)
            P = curve(pts, True, 8)
            cv2.fillPoly(c, [np.array([[int(v * 16) for v in to(*p)[:2]] for p in P], np.int32)], 1.0, cv2.LINE_AA, 4)
            n = put(c * thin, col, a)
        c = np.zeros((h, w), np.float32)
        r = np.random.default_rng(8)
        for t in r.uniform(0, 1, 260):
            x = np.interp(t, [0, .35, .7, 1], [41.52, 41.62, 41.62, 41.50]) + r.normal(0, .035)
            y = np.interp(t, [0, 1], [3.32, 3.74]) + r.normal(0, .02)
            u, v, _ = to(x, y)
            cv2.circle(c, (int(u), int(v)), int(r.integers(1, 5)), float(r.uniform(.4, 1)), -1, cv2.LINE_AA)
        n = put(c, (222, 214, 140), .55)
        # tyre dust where the bikes ride up
        u = np.clip(1 - np.abs((X - 40.6) * .35 - (Y - 3.35)) / .30, 0, 1) * f(X, 39.2, 40.4) * (1 - f(X, 41.0, 41.9))
        n = n * (1 - .20 * (u * np.clip(1 + .4 * q, .2, 1.6))[..., None] * np.array([1.25, 1.05, .85], np.float32))
        # black tag: a round head with a crossed eye and big letters (its left half is outside the frame)
        c = np.zeros((h, w), np.float32)
        for L in ([(42.28, 2.93), (42.21, 2.88), (42.08, 2.86), (41.94, 2.88), (41.85, 2.93), (41.84, 2.98), (41.90, 3.03), (41.99, 3.055)], [(42.10, 2.93), (41.97, 3.0)], [(42.0, 2.915), (42.08, 3.016)], [(41.99, 3.055), (41.90, 3.14), (41.80, 3.225)], [(41.80, 3.225), (41.92, 3.235), (42.04, 3.246), (42.063, 3.111)],
                  [(42.167, 2.90), (42.208, 3.028), (42.256, 3.157), (42.257, 3.248)], [(42.52, 3.255), (42.344, 3.243), (42.249, 3.241), (42.048, 3.242)], [(42.284, 3.04), (42.246, 3.105), (42.347, 3.113)], [(42.386, 3.15), (42.246, 3.146)]):
            stroke(c, to, L, .017, .010)
        n = put(np.clip(c * np.clip(1.05 + .18 * noise((h, w), 1.6, 9), .6, 1), 0, 1), (38, 42, 48), .88)
    d = np.minimum(np.minimum(X - x0, x0 + wm - X), np.minimum(Y - y0, y0 + hm - Y))        # untouched margin of the patch
    e = np.clip(d / .05, 0, 1)[..., None]
    old[r0:r1, c0:c1] = np.clip(o * (1 - e) + n * e, 0, 255).astype(np.uint8)
    print(name, "kept", round(float(keep[np.maximum(np.maximum(blue, warm), green) > .5].mean()), 2))


def main():
    old = cv2.imread(str(mu.TEX / "qa16_mural_bowl.jpg"))
    assert old.shape[:2] == (H, W)
    T = mu.tile()
    for name in WEAR:                               # the lilac tag on Q1 stays as it was: no later view of it
        patch(name, old, T)
    out = mu.TEX / "qa17_mural_bowl.jpg"
    cv2.imwrite(str(out), old, [1, 90])
    print(out.name, round(out.stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
