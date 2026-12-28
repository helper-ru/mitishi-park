"""QA26: the edge of the map. Trees stand round the park with room between them, behind them lies an open lawn (wishes of the owner of 28.12.2026:
"too dark with so many trees", "leave the trees in the surroundings", "the far border a town, not a wall of trees", "only the paved path round the
park, no paths that leave it"). Up to QA25 a closed wood stood there. The town itself is town27.py.

loop() is one smooth closed line round the concrete and the ring path. The first trees stand behind it. There is no hedge and no row of bushes
("don't put bushes along the perimeter"). The invisible wall stands on the lawn, 21 m from the concrete, towards the street in the park fence."""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

HERE = Path(__file__).resolve().parent
OUT = 11.0                       # lawn between the park and the first trees, m
WALL = 10.0                      # the invisible wall stands on the open lawn, this far behind the line
FENCE = 78.0                     # the wall ends just before the fence of the park at the street, m from F1 towards the street
R = 128.0                        # the groups of trees on the lawn end here, m from the middle of the park


SIGHT = Polygon([(29, -8), (39, -8), (76, -78), (36, -78)])     # from the high deck the Ferris wheel is seen whole (ya_pano_02)


def ring(p):
    """The paved path round the park without its two branches to the west: square ends at the corners of the concrete (its line on fk_sajt_10
    and fk_03 goes on along the whole east side of the lower street)."""
    q = [list(v) for v in p[:20]]
    q[0][0] = q[19][0] = -16.38
    q[12][1] = q[13][1] = -22.05
    q[13][0] = q[14][0] = 47.2                                    # reaches under the concrete, no strip of grass between them
    return q


@lru_cache(1)
def loop():
    """The line as a polygon."""
    M = json.loads((HERE / "measure.json").read_text(encoding="utf-8"))
    P = [p[:2] for k in ("P0_street", "F1") for p in M[k]] + [p[:2] for p in ring(M["paths"][0])]
    g = shapely.convex_hull(shapely.MultiPoint(P)).buffer(OUT, quad_segs=24)
    r = g.exterior
    n = int(round(r.length / 1.0))
    Q = np.array([r.interpolate(i * r.length / n).coords[0] for i in range(n)])
    k = np.hanning(25)                                            # the long straight sides get a little life, no corner is left
    k /= k.sum()
    t = np.arange(n) * 2 * math.pi / n
    c = Q.mean(0)
    d = (Q - c) / np.linalg.norm(Q - c, axis=1)[:, None]
    Q = Q + d * (1.0 * np.sin(5 * t + .6) + .7 * np.sin(11 * t + 2.0))[:, None]
    W = np.vstack([Q[-12:], Q, Q[:12]])
    return Polygon(np.column_stack([np.convolve(W[:, i], k, "valid") for i in (0, 1)]))


def mid():
    return np.array(loop().centroid.coords[0])


def lawn():
    """The lawn that carries the player. Behind it town27.ground() goes on."""
    return wall_line().buffer(2.5, quad_segs=8)


def walk_line(d, step, rng, jitter=.3):
    """Points about step apart on the line shifted out by d, with the way out of the park at each."""
    r = loop().buffer(d, quad_segs=16).exterior if d else loop().exterior
    m = int(round(r.length / step))
    for i in range(m):
        s = r.length * (i + rng.uniform(-jitter, jitter)) / m % r.length
        q, w = r.interpolate(s), r.interpolate((s + .5) % r.length)
        v = np.array([w.y - q.y, q.x - w.x])
        if loop().contains(Point(q.x + v[0], q.y + v[1])) and d < 1:
            v = -v
        yield np.array([q.x, q.y]), v / np.linalg.norm(v)


def trees(put, zz, near, c):
    """near: trunks (x, y) that stand already. Returns numbers for the report."""
    from terrain16 import STREET_N
    rng = np.random.default_rng(26)
    pts = [tuple(p) for p in near]

    def free(p, r):
        if SIGHT.contains(Point(*p)):
            return False
        if min(math.hypot(p[0] - a, p[1] - b) for a, b in pts) < r:
            return False
        pts.append((float(p[0]), float(p[1])))
        return True
    n = 0

    def tree(p, sp, H):
        nonlocal n
        put(f"ENV_Ring_{n:03d}", sp, p, zz(*p) - .05, H, float(rng.uniform(0, 6.28)), c, collide=wall_line().contains(Point(*p)))
        n += 1
    kinds = ["F", "B", "L"]
    size = {"F": (5.5, 9.0), "B": (10.5, 14.0), "L": (9.5, 13.0)}
    for q, v in walk_line(3.2, 13.0, rng, .38):                     # single trees, the town between them
        p = q + v * rng.uniform(-.6, 3.0)
        sp = str(rng.choice(kinds, p=[.40, .36, .24]))
        if p @ STREET_N < FENCE - 2 and free(p, 7.5):
            tree(p, sp, float(rng.uniform(*size[sp])))
    for d, step in ((18.0, 27.0), (36.0, 33.0)):     # groups of two to four on the lawn, fewer and fewer
        for q, v in walk_line(d, step, rng, .45):
            sp = str(rng.choice(kinds, p=[.34, .40, .26]))
            for _ in range(int(rng.integers(1, 4))):
                p = q + rng.normal(0, 3.2, 2)
                if math.hypot(*(p - mid())) < R - 9 and p @ STREET_N < FENCE - 2 and free(p, 4.2):
                    tree(p, sp, float(rng.uniform(*size[sp])))
    return n


@lru_cache(1)
def wall_line():
    """On the side of the street the wall stands in the fence of the park."""
    from terrain16 import STREET_N, street_xy
    a = loop().buffer(WALL, quad_segs=16).simplify(.06)
    return a.intersection(Polygon([street_xy(s, d) for s, d in ((-200, -200), (200, -200), (200, FENCE), (-200, FENCE))]))


def wall():
    """Invisible wall: one convex piece for each side, neighbours share their edge."""
    a = wall_line().exterior
    n = int(round(a.length / 4.5))
    P = np.array([a.interpolate(a.length * i / n).coords[0] for i in range(n)])
    if Polygon(P).exterior.is_ccw is False:
        P = P[::-1]
    d = np.roll(P, -1, 0) - P
    d /= np.linalg.norm(d, axis=1)[:, None]
    e = np.column_stack([d[:, 1], -d[:, 0]])                       # out of the park
    m = e + np.roll(e, 1, 0)
    m /= (m * e).sum(1)[:, None]                                  # mitre
    B, parts = P + m * .5, []
    for i in range(n):
        j = (i + 1) % n
        V = [[*q, z] for z in (-2.0, 14.0) for q in (P[i], P[j], B[j], B[i])]
        F = [(0, 1, 2, 3), (7, 6, 5, 4), (4, 5, 1, 0), (5, 6, 2, 1), (6, 7, 3, 2), (7, 4, 0, 3)]
        parts.append((np.array(V, float), F, 0))
    return parts


def foliage():
    """qa26_foliage.png: the leaves of QA23 lighter by half ("it got too dark"), a touch warmer. Same places in the picture."""
    from PIL import Image
    T = HERE.parent / "textures"
    a = np.asarray(Image.open(T / "qa23_foliage.png").convert("RGBA")).copy()
    q = (a[..., :3] / 255.0) ** 2.2 * np.array([1.55, 1.50, 1.42])
    q = q / (1 + .10 * q) * 1.03                                   # the light tips keep their drawing
    a[..., :3] = np.clip(255 * np.clip(q, 0, 1) ** (1 / 2.2), 0, 255).astype(np.uint8) // 2 * 2
    Image.fromarray(a).save(T / "qa26_foliage.png", optimize=True)


def chip():
    """qa26_chip.jpg: broken concrete, 0.32 m wide: pebbles in light mortar. For the half-sphere on the plaza."""
    import cv2
    from PIL import Image
    n, r = 512, np.random.default_rng(12)
    g = lambda s: cv2.GaussianBlur(r.normal(0, 1, (n, n)).astype(np.float32), (0, 0), s) * s * 3.2
    a = np.array([158, 154, 146], np.float32) + (g(1.2) * 9 + g(5) * 8 + g(28) * 7)[..., None]
    yy, xx = np.mgrid[:n, :n]
    for _ in range(620):
        x, y, w, t = *r.uniform(0, n, 2), r.uniform(.65, 1), r.uniform(0, math.pi)
        u, v = (xx - x) * math.cos(t) + (yy - y) * math.sin(t), -(xx - x) * math.sin(t) + (yy - y) * math.cos(t)
        d = np.hypot(u, v / w)
        k = r.uniform(5, 13)
        m = np.clip((k - d) / 1.6, 0, 1)[..., None]
        sh = np.clip((k + 2.6 - np.hypot(u + 1, (v - 1) / w)) / 3, 0, 1)[..., None]
        col = np.array([(196, 192, 184), (142, 138, 134), (176, 160, 142), (118, 116, 116), (206, 200, 188)][int(r.choice(5, p=[.3, .25, .2, .1, .15]))], np.float32) * r.uniform(.92, 1.06)
        a = a * (1 - .34 * sh)
        a = a * (1 - m) + (col * (1.10 - .22 * np.clip(d / k, 0, 1.4) ** 2)[..., None]) * m
    dx, dy = ((xx + g(6) * 2.6 + g(2.2) * 1.3).astype(np.float32), (yy + g(6) * 2.6 + g(2.2) * 1.3).astype(np.float32))      # broken stones, not balls
    a = cv2.remap(np.clip(a, 0, 255).astype(np.float32), dx, dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    a = (a * .55 + a.mean(2, keepdims=True) * .45 - 158) * .82 + 160 + (g(1.0) * 7)[..., None]
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(HERE.parent / "textures" / "qa26_chip.jpg", quality=90)


if __name__ == "__main__":
    foliage()
    chip()
