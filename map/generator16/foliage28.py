"""QA28: pictures of branches for the trees -> map/textures/qa28_foliage.png (2048 x 2048, alpha).

In foliage23 one picture showed 0.95 m of a twig and was stretched to 1.3-1.7 m in the crown: the leaves were almost twice too large and every
bunch was a round fan. Here a picture shows 1.5 m of a branch (spruce 2.0 x 1.0 m) with leaves of the real size (lime 7 cm, birch 5 cm), as it is
placed in the crown (trees28.py). Branches fork like real ones, the outline is ragged; two of the four birch pictures and one willow are
hanging strands (the foot of the picture is their upper end; 1VCyJHkQ9tw, ONcUGPjjmNE: the birches at the street hang like curtains).

    python map/generator16/foliage28.py            all pictures, about three minutes with four processes"""
from __future__ import annotations

import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import foliage23 as f23  # noqa: E402
from foliage23 import CELL, Buf, unit  # noqa: E402

OUT = HERE.parent / "textures" / "qa28_foliage.png"
SIZE = 1.5                       # metres shown by one picture
KINDS = {
    "lime":   dict(leaf=.074, wide=.82, base=.34, col=[(.060, .125, .026), (.072, .145, .030), (.050, .108, .024), (.098, .172, .040)], boughs=9, per=11, droop=.10),
    "birch":  dict(leaf=.052, wide=.74, base=.30, col=[(.080, .150, .034), (.092, .168, .038), (.066, .128, .030), (.122, .195, .050)], boughs=9, per=13, droop=.60),
    "willow": dict(leaf=.085, wide=.22, base=.45, col=[(.098, .152, .046), (.086, .138, .042), (.120, .176, .060), (.074, .122, .038)], boughs=10, per=13, droop=.45),
    "shrub":  dict(leaf=.056, wide=.66, base=.42, col=[(.060, .118, .028), (.074, .138, .032), (.050, .100, .024), (.100, .160, .042)], boughs=9, per=12, droop=.05),
}
HANG = {("birch", 0), ("birch", 1), ("willow", 1)}                # pictures of hanging strands
f23.KINDS = {k: dict(v, size=SIZE) for k, v in KINDS.items()}
GAIN = {"lime": (1.50, 1.48, 1.40), "birch": (1.48, 1.46, 1.36), "willow": (1.52, 1.52, 1.42), "shrub": (1.46, 1.46, 1.38), "spruce": (1.70, 1.66, 1.56), "pine": (1.80, 1.66, 1.45)}
TINT = [(1.0, 1.0, 1.0), (1.07, 1.03, .94), (.93, .96, .98), (1.03, .98, .90)]


def hang_leaves(B, K, rng, P, n, t0, S, dens=1.0):
    """n leaves along the twig P (k, 3), from the share t0 of its length on."""
    k = len(P) - 1
    side = 1
    for j in range(int(n * dens)):
        u = min(t0 + (1 - t0) * (j + rng.random()) / n / dens, .999) * k
        i = int(u)
        p = P[i] + (P[i + 1] - P[i]) * (u - i)
        t = unit(P[i + 1] - P[i])
        side = -side
        o = unit(np.cross(t, [0, 1, 0]) * side + rng.normal(0, .4, 3))
        e = unit(t * rng.uniform(.3, 1.0) + o - np.array([0, 0, K["droop"] * .4]) * rng.uniform(.1, 1))
        q = p + e * rng.uniform(.25, .7) * K["leaf"]
        c = q - np.array([0, q[1], .5 * S])
        if max(abs(c[0]), abs(c[2])) > .495 * S - K["leaf"]:
            e = unit(e - unit(c) * 1.8)
            q = p + e * .3 * K["leaf"]
        n_ = unit(np.array([0, -1.0, .45]) + rng.normal(0, .55, 3))
        col = np.array(K["col"][rng.integers(4)]) * rng.uniform(.80, 1.22) * (.74 + .36 * (p[1] < 0) + .15 * p[2] / S)
        B.leaf(q, e + rng.normal(0, .3, 3), n_, K, K["leaf"] * rng.uniform(.66, 1.14), tuple(col), rng)


def leafy(kind, var):
    K, S = KINDS[kind], SIZE
    rng = np.random.default_rng(2800 + 17 * var + 1000 * list(KINDS).index(kind))
    B, wood = Buf(), (.055, .042, .030)
    if (kind, var) in HANG:                                       # strands from a thin branch along the lower edge of the picture
        x = np.linspace(-.40, .40, 9) * S
        A = np.column_stack([x, x * 0, .07 * S + .03 * np.sin(x * 4)])
        B.rod(A, .006, .003, wood)
        m = 15
        for i in range(m):
            x0 = ((i + rng.uniform(.2, .8)) / m - .5) * .82 * S
            L = S * (.86 - .55 * abs(x0 / S) ** 1.4 * 2 - rng.uniform(0, .34) * (i % 2))
            t = np.linspace(0, 1, 13)
            sway, y = rng.normal(0, .030, 2), rng.normal(0, .09)
            P = np.column_stack([x0 * (1 - .22 * t) + S * (sway[0] * np.sin(3.0 * t) + sway[1] * np.sin(6.2 * t)), y + 0 * t, .065 * S + L * t])
            B.rod(P, .0030, .0009, wood, 4)
            n = int(L * (44 if kind == "birch" else 40))
            hang_leaves(B, K, rng, P, n, .02, S)
            for _ in range(5):                                    # side strands
                u = rng.uniform(.10, .70)
                i0 = int(u * 12)
                l = L * (1 - u) * rng.uniform(.35, .75)
                d = np.array([rng.choice([-1, 1]) * rng.uniform(.20, .55), rng.normal(0, .15), 1.0])
                q = np.linspace(0, 1, 6)[:, None]
                R = P[i0] + unit(d) * l * q + np.array([0, 0, 1.0]) * l * .22 * q * q
                R[:, 0] = np.clip(R[:, 0], -.46 * S, .46 * S)
                R[:, 2] = np.clip(R[:, 2], 0, .95 * S)
                B.rod(R, .0014, .0008, wood, 3)
                hang_leaves(B, K, rng, R, max(3, int(l * 38)), .05, S)
        return B, S, S
    foot = np.array([0, 0, .03 * S])
    ph = rng.uniform(0, 6.28, 2)
    for i in range(K["boughs"]):                                    # boughs fan out, each carries side twigs; no closed disc
        a = ((i + rng.uniform(.25, .75)) / K["boughs"] - .5) * 2.5
        r = S * .90 * (.74 + .16 * math.sin(3 * a + ph[0]) + .12 * math.sin(7 * a + ph[1])) * (1 - .22 * abs(a) / 1.25) * (.55 if i % 4 == 2 else 1)
        end = foot + np.array([math.sin(a) * r * .60, rng.normal(0, .10), math.cos(a * .86) * r])
        t = np.linspace(0, 1, 11)[:, None]
        m = (foot + end) / 2 + np.array([-math.sin(a) * .10 * S, 0, .05 * S]) + rng.normal(0, .04, 3) * S
        P = (1 - t) ** 2 * foot + 2 * t * (1 - t) * m + t * t * end + np.cumsum(rng.normal(0, .005, (11, 3)), axis=0)
        B.rod(P, .0062, .0014, wood)
        hang_leaves(B, K, rng, P, 14, .45, S)
        sg = 1
        for j in range(K["per"]):
            u = (.24 + .72 * (j + rng.random()) / K["per"]) * 9.99
            k = int(u)
            p = P[k] + (P[k + 1] - P[k]) * (u - k)
            d0 = unit(P[k + 1] - P[k])
            sg = -sg
            d = unit(d0 * rng.uniform(.6, 1.2) + unit(np.cross(d0, [0, 1, 0])) * sg + np.array([0, rng.normal(0, .5), -.35 * K["droop"]]))
            l = S * rng.uniform(.13, .23) * (1.15 - .55 * u / 10)
            q = np.linspace(0, 1, 5)[:, None]
            R = p + d * l * q - np.array([0, 0, 1.0]) * l * .30 * K["droop"] * q * q
            R[:, 0] = np.clip(R[:, 0], -.455 * S, .455 * S)
            R[:, 2] = np.clip(R[:, 2], .02 * S, .94 * S)
            B.rod(R, .0020, .0008, wood, 3)
            hang_leaves(B, K, rng, R, 9 if kind == "lime" else 11, .12, S)
    return B, S, S


def spruce(var):
    """Branch of a Norway spruce seen from above, 2.0 x 1.0 m, trunk on the left. The outline is ragged, the young tips are lighter."""
    rng = np.random.default_rng(281 + var)
    B = Buf()
    bark, W, H = (.045, .032, .022), 2.0, 1.0

    def twig(p, d, L, lv):
        d = unit(d)
        q = p + d * L
        q[2] = np.clip(q[2], .03, H - .03)
        q[0] = min(q[0], W - .02)
        P = np.array([p, (p + q) / 2 + rng.normal(0, .007, 3), q])
        B.rod(P, .0065 if lv == 0 else .0028, .0010, bark, 4)
        L = float(np.linalg.norm(q - p))
        d = unit(q - p)
        s = unit(np.cross(d, [0, 1, 0]))
        m = int(L / .0036)
        for i in range(m):
            t = i / m
            a = rng.uniform(0, 2 * math.pi)
            o = s * math.cos(a) + np.array([0, 1, 0]) * math.sin(a)
            r = P[0] + (P[1] - P[0]) * 2 * t if t < .5 else P[1] + (P[2] - P[1]) * (2 * t - 1)
            e = unit(d * .85 + o)
            l = rng.uniform(.016, .025) * (1 - .25 * t)
            w = np.cross(e, [0, 1, 0]) * .0024
            tip = max(0, (t - .55) / .45) * (lv > 0)
            c = np.array([.032, .074, .036]) * (1 - tip) + np.array([.068, .130, .046]) * tip
            c = c * rng.uniform(.7, 1.3) * (1.12 if o[1] < 0 else .80)
            B.add([r - w, r + w, r + e * l + w * .35, r + e * l - w * .35], [(0, 1, 2, 3)], tuple(c))
    o = np.array([.0, 0, H / 2])
    twig(o, np.array([1., 0, 0]), .97 * W, 0)
    x = .03
    while x < .95 * W:
        f = x / W
        env = .47 * min(1, (f + .06) / .26) * (1 - max(0, f - .30) / .70 * .82)
        for sg in (-1, 1):
            p = o + np.array([x + rng.uniform(-.014, .014), rng.uniform(-.02, .02), 0])
            a = rng.uniform(.72, 1.12)
            d = np.array([math.cos(a), rng.normal(0, .16), sg * math.sin(a)])
            L = env * rng.uniform(.66, 1.12) / math.sin(a)
            twig(p, d, L, 1)
            for t in np.arange(.16, .95, .15 if L > .25 else .24):
                for s2 in (-1, 1):
                    b = a * sg + s2 * rng.uniform(.50, .85)
                    twig(p + unit(d) * L * t, np.array([math.cos(b), rng.normal(0, .15), math.sin(b)]), L * (1 - t) * .50 + .030, 2)
        x += .058
    return B, W, H


f23.leafy, f23.spruce = leafy, spruce


def main():
    import cv2
    import nature18
    T = Path(tempfile.mkdtemp())
    jobs = [(k, v) for k, v, *_ in f23.CELLS]
    run = []
    while jobs or run:
        while jobs and len(run) < 4:
            k, v = jobs.pop(0)
            run.append(subprocess.Popen([sys.executable, __file__, "--cell", k, str(v), str(T / f"{k}{v}.png")], stdout=subprocess.DEVNULL))
        run[0].wait()
        run = [p for p in run if p.poll() is None]
    im = np.zeros((4 * CELL, 4 * CELL, 4), np.float32)
    for k, v, c, r, w in f23.CELLS:
        a = cv2.imread(str(T / f"{k}{v}.png"), -1).astype(np.float32)
        al = a[..., 3:] / 255
        p = cv2.resize(a[..., :3] * al, (w * CELL, CELL), interpolation=cv2.INTER_AREA)
        al = cv2.resize(al, (w * CELL, CELL), interpolation=cv2.INTER_AREA)
        rgb = p / np.maximum(al, .08)[..., None] * np.array(GAIN[k][::-1]) * np.array(TINT[v % 4 if k in ("lime", "birch") else 0][::-1])
        rgb = np.minimum(rgb, 232)
        al = np.clip(al * (1.8 if k in ("spruce", "pine") else 1.45), 0, 1)                   # small leaves must survive the cut at 0.5
        al[:3], al[-1:], al[:, -3:] = 0, 0, 0
        if k != "spruce":
            al[:, :3] = 0
        print(k, v, "cover", round(float((al > .5).mean()), 2), "colour", (rgb[al > .5].mean(0)[::-1]).round().tolist())
        im[r * CELL:(r + 1) * CELL, c * CELL:(c + w) * CELL] = np.dstack([nature18.bleed(rgb, al), al * 255])
    nature18.OUT = OUT.parent
    nature18.save_rgba(OUT.name, np.clip(im, 0, 255).astype(np.uint8), 28, 3)


if __name__ == "__main__":
    if "--cell" in sys.argv:
        i = sys.argv.index("--cell")
        f23.render(sys.argv[i + 1], int(sys.argv[i + 2]), Path(sys.argv[i + 3]))
    else:
        main()
