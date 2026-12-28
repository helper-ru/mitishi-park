"""QA24: the edge of the map. Only trees stand round the park (wish of the owner of 28.12.2026), no houses, street or rides.

loop() is one smooth closed line round the concrete, the ring path and the small path to the north. Everything follows it: the paths end
there, the first row of firs stands on it, the invisible wall runs along the branches of these firs, so the player stops where a tree stops
him. Behind come a second row, the wood on crossed cards and a closed picture of the edge of a wood; the lawn ends behind that."""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

HERE = Path(__file__).resolve().parent
OUT = 11.0                       # lawn between the park and the trees, m
WALL = 0.05                      # the invisible wall stands this far behind the line, among the branches
STRIP, LAWN = 30.0, 36.0         # closed picture of the wood and the end of the lawn, m behind the line


@lru_cache(1)
def loop():
    """The line as a polygon."""
    M = json.loads((HERE / "measure.json").read_text(encoding="utf-8"))
    P = [p[:2] for k in ("P0_street", "F1") for p in M[k]] + [p[:2] for p in M["paths"][0] if p[0] > -30]
    P += [(-9.0, 52.5), (6.0, 59.5)]                              # the small path that goes round the lawn with the willow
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


def cut(g):
    """Paths end at the trees."""
    return g.intersection(loop().buffer(.6))


def lawn():
    return loop().buffer(LAWN, quad_segs=12).simplify(.2)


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


def trees(put, wood, mesh, zz, near, c):
    """near: trunks (x, y) that stand already. Returns numbers for the report."""
    rng = np.random.default_rng(24)
    pts = [tuple(p) for p in near]

    def free(p, r):
        if min(math.hypot(p[0] - a, p[1] - b) for a, b in pts) < r:
            return False
        pts.append((float(p[0]), float(p[1])))
        return True
    whole = bush = 0
    foot = []
    for q, v in walk_line(0, 2.75, rng, .22):                      # first row: firs down to the ground, their branches touch each other
        H = float(rng.uniform(6.5, 10.5))
        p = q + v * (.55 + 1.55 * H / 8 * .62 + rng.uniform(0, .8))
        if free(p, 2.05):
            put(f"ENV_Ring_{whole:03d}", "F", p, zz(*p) - .05, H, float(rng.uniform(0, 6.28)), c, collide=False, wide=1.18)
            foot.append(p)
            whole += 1
    for q, v in walk_line(4.6, 4.3, rng):                          # second row: limes and birches over the firs
        u = rng.random()
        sp = "F" if u < .50 else "B" if u < .74 else "L"
        if free(q, 2.5):
            H = float(rng.uniform(9, 13.5) if sp == "F" else rng.uniform(11.5, 15.5))
            put(f"ENV_Ring_{whole:03d}", sp, q, zz(*q) - .05, H, float(rng.uniform(0, 6.28)), c, collide=False)
            whole += 1
    for q, v in walk_line(2.9, 4.4, rng):                          # undergrowth between the trunks
        put(f"ENV_Bush_{bush:02d}", "U", q, zz(*q) - .05, float(rng.uniform(1.8, 3.0)), float(rng.uniform(0, 6.28)), c, collide=False)
        bush += 1
    for q, v in walk_line(0, 1.2, rng, 0):                         # where a tall tree of the park stands on the line: shrubs at its foot
        p = q + v * .95
        if min(math.hypot(*(p - a)) for a in foot) > 1.75:
            put(f"ENV_Bush_{bush:02d}", "U", p, zz(*p) - .05, float(rng.uniform(1.9, 2.6)), float(rng.uniform(0, 6.28)), c, collide=False)
            foot.append(p)
            bush += 1
    far = []
    for d, step in ((9.0, 3.2), (12.5, 3.4), (16.5, 3.6), (21.0, 3.9), (26.0, 4.2)):
        for q, v in walk_line(d, step, rng):
            p = q + v * rng.uniform(-1.3, 1.3)
            u = rng.random()
            sp = "S" if u < .46 else "B" if u < .68 else "L"
            far.append((float(p[0]), float(p[1]), zz(*p) - .05, float(rng.uniform(11, 16) if sp == "S" else rng.uniform(12.5, 17.5)), sp, float(rng.uniform(0, 6.28))))
    for d, step in ((7.0, 2.4), (14.5, 2.4), (23.5, 2.4)):
        for q, v in walk_line(d, step, rng):
            far.append((float(q[0]), float(q[1]), zz(*q) - .05, float(rng.uniform(2.6, 4.6)), "U", float(rng.uniform(0, 6.28))))
    m = np.array(loop().centroid.coords[0])
    for a in (0, 1):
        for b in (0, 1):                                          # one mesh for each quarter: the game can leave out what is behind
            wood(mesh, f"ENV_Wood_{a}{b}", [t for t in far if (t[0] > m[0]) == bool(a) and (t[1] > m[1]) == bool(b)], c)
    return whole, bush, len(far)


def strip(mesh, c):
    """Closed edge of a wood behind the last trees. The picture is 150 m long and fits a whole number of times."""
    r = loop().buffer(STRIP, quad_segs=12).exterior
    n = int(round(r.length / 9.0))
    P = np.array([r.interpolate(r.length * i / n).coords[0] for i in range(n + 1)])
    k, H = max(1, round(r.length / 150.0)), 18.75
    V, F, uv, N = [], [], [], []
    ctr = np.array(loop().centroid.coords[0])
    for i in range(n):
        a, b, u0, u1 = P[i], P[i + 1], k * i / n, k * (i + 1) / n
        e = np.array([b[1] - a[1], a[0] - b[0]])
        if e @ (ctr - (a + b) / 2) < 0:                           # turned to the park
            a, b, u0, u1, e = b, a, u1, u0, -e
        q = len(V)
        V += [[*a, -.15], [*b, -.15], [*b, H - .15], [*a, H - .15]]
        uv += [(u0, 0), (u1, 0), (u1, 1), (u0, 1)]
        F.append((q, q + 1, q + 2, q + 3))
        v = np.array([*(e / np.linalg.norm(e) * .75), .75])
        N += [tuple(v / np.linalg.norm(v))] * 4
    ob = mesh("ENV_Wood_Horizon", np.array(V), F, ["treeline"], collection=c, uv=np.array(uv), mode="none")
    ob.data.shade_smooth()
    ob.data.normals_split_custom_set(N)


def wall():
    """Invisible wall: one convex piece for each side, neighbours share their edge. The inner face runs among the branches of the first row."""
    a = loop().buffer(WALL).simplify(.06).exterior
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
