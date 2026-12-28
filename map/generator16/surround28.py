"""QA28: what stands round the park, composed the way a game level is dressed: round the player full trees, behind the invisible wall light copies of
them, further out pictures on crossed cards, at the end solid houses (town27.py) and a low wood; patches, tufts and litter on the lawn; places to
look at in every direction.

Where trees stand is read off the satellite view (foto_parka/sputnik/sat_yandex.jpg): plant() finds the dark green crowns and writes around28.json.
In life the wood is almost closed. The owner wants light and "a town, not a wall of trees" (28.12.2026), so fewer trees are taken and none in WINDOWS, the
views to the brick house, the blocks across the street, the house of culture, the towers and the Ferris wheel. No hedge, no row of bushes, no
brick path but the one round the park.

    python map/generator16/surround28.py          writes around28.json again (a few seconds)"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import Point, Polygon

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "generator"))
import border26  # noqa: E402

JSON = HERE / "around28.json"
NEAR = 38.0                      # real trees up to this far behind the line of the park, then pictures
# direction seen from the middle of the park, half the width, degrees: what is seen there
WINDOWS = [(36, 9), (-14, 8), (14, 6), (54, 4), (72, 8), (151, 10), (-171, 9), (-144, 5), (115, 5), (-108, 7), (-68, 9), (-37, 5), (110, 4)]
FAIR = Polygon([(10, -51), (66, -51), (80, -72), (80, -116), (46, -136), (14, -122), (4, -84)])
FAIR2 = Polygon([(-70, -62), (-26, -55), (-17, -92), (-40, -122), (-72, -108)])


def window(p, m):
    a = math.degrees(math.atan2(p[1] - m[1], p[0] - m[0]))
    return any(abs((a - c + 180) % 360 - 180) < w for c, w in WINDOWS)


def plant():
    """Trees from the satellite view -> around28.json: near [x, y, height, species], far the same."""
    import cv2
    import town27
    import terrain16 as t16
    im = cv2.imread(str(HERE.parents[1] / "foto_parka" / "sputnik" / "sat_yandex.jpg"))
    S, H = .5, 340
    n, m = int(2 * H / S), border26.mid()
    P = np.array([[0, 0], [1000, 0], [0, 1000.]])
    A = np.linalg.solve(np.c_[P, np.ones(3)], town27.plan(P))
    xx, yy = np.meshgrid(m[0] - H + S * np.arange(n), m[1] + H - S * np.arange(n))
    px = ((np.stack([xx, yy], -1).reshape(-1, 2) - A[2]) @ np.linalg.inv(A[:2])).reshape(n, n, 2).astype(np.float32)
    o = cv2.remap(im, px, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT).astype(np.float32)
    B, G, R = [cv2.GaussianBlur(o[..., k], (0, 0), 1.5) for k in range(3)]
    crown = cv2.GaussianBlur((((G - (R + B) / 2) > 7) & ((R + G + B) < 264)).astype(np.float32), (0, 0), 5)
    sign = (((R > 150) & (G < 110)) | ((R + G + B) > 675)).astype(np.uint8)                 # the pin and the label of the map lie over the park
    sign = cv2.dilate(cv2.morphologyEx(sign, cv2.MORPH_OPEN, np.ones((9, 9))), np.ones((25, 25)))
    loop, blocks, rng = border26.loop(), town27.blocks(), np.random.default_rng(28)
    T = json.loads((HERE / "planting.json").read_text(encoding="utf-8"))
    pts = [(t[0], t[1]) for t in T["trees"] if t[3] != "U"] + [tuple(w[:2]) for w in T["willows"]]
    near = [[t[0], t[1], min(t[2], 15.0), {"L": "t", "B": "b", "S": "F"}.get(t[3], t[3])] for t in T["trees"] if t[3] != "U" and loop.distance(Point(*t[:2])) > 4.0]
    far, bush = [], []
    grid = {}

    def free(p, d):
        i, j = int(p[0] // 16), int(p[1] // 16)
        if any((p[0] - a) ** 2 + (p[1] - b) ** 2 < d * d for u in (-1, 0, 1) for v in (-1, 0, 1) for a, b in grid.get((i + u, j + v), ())):
            return False
        grid.setdefault((i, j), []).append((float(p[0]), float(p[1])))
        return True
    for p in pts:
        grid.setdefault((int(p[0] // 16), int(p[1] // 16)), []).append(p)
    for _ in range(26000):
        a, r = rng.uniform(0, 2 * math.pi), math.sqrt(rng.uniform(30 ** 2, 322 ** 2))
        p = m + r * np.array([math.cos(a), math.sin(a)])
        q = Point(*p)
        e, d = loop.distance(q), float(p @ t16.STREET_N)
        if e < 4 or 71 < d < 122 or blocks.distance(q) < 6 or border26.SIGHT.contains(q):
            continue
        fair = FAIR.distance(q) < 2 or FAIR2.distance(q) < 2
        i, j = int((m[1] + H - p[1]) / S), int((p[0] - m[0] + H) / S)
        dens = .30 if sign[i, j] else float(np.clip(crown[i, j] * 1.3 - .25, 0, 1))
        dens *= .10 if window(p, m) else 1
        dens *= .16 if fair else 1
        if e < NEAR:
            if rng.random() < dens * .55 and free(p, 7.4):
                u = rng.random()
                sp = "F" if u < .20 else "P" if u < .26 and p[0] < 0 else "b" if u < .64 else "t"
                h = {"F": (5.5, 10), "P": (6.5, 9.5), "b": (12.5, 16.5), "t": (11, 15.5)}[sp]
                near.append([round(float(p[0]), 2), round(float(p[1]), 2), round(float(rng.uniform(*h)), 1), sp])
        elif rng.random() < min(1, dens * 1.1) and free(p, 7.2 + 3.0 * min(1, (e - NEAR) / 160)):
            u = rng.random()
            sp = "S" if u < .15 else "P" if u < .20 else "B" if u < .52 else "L"
            far.append([round(float(p[0]), 1), round(float(p[1]), 1), round(float(rng.uniform(*{"S": (8, 14), "P": (8, 12), "B": (12.5, 17.5), "L": (11.5, 17)}[sp])), 1), sp])
            if e > 90 and rng.random() < .55:                     # undergrowth in the wood, out of reach
                bush.append([round(float(p[0] + rng.normal(0, 3)), 1), round(float(p[1] + rng.normal(0, 3)), 1), round(float(rng.uniform(1.8, 3.4)), 1), "U"])
    for i in range(560):                                           # low wood along the end of the ground: no bare edge against the sky
        a, r = 2 * math.pi * (i + rng.uniform(-.4, .4)) / 560, rng.uniform(318, 340)
        p = m + r * np.array([math.cos(a), math.sin(a)])
        if blocks.distance(Point(*p)) > 3:
            sp = "LBSLBU"[int(rng.integers(6))]
            far.append([round(float(p[0]), 1), round(float(p[1]), 1), round(float(rng.uniform(8, 13) if sp != "U" else rng.uniform(3, 4.5)), 1), sp])
            bush.append([round(float(p[0]), 1), round(float(p[1]), 1), round(float(rng.uniform(3.6, 5.6)), 1), "U"])
    JSON.write_text(json.dumps({"source": "foto_parka/sputnik/sat_yandex.jpg, planting.json", "near": near, "far": far + bush}, separators=(",", ":")), encoding="utf-8")
    print("near", len(near), "far", len(far), "bushes in the far wood", len(bush), JSON.stat().st_size // 1024, "KB")


# ---- in the scene --------------------------------------------------------------------------------------------------------------
def trees(put, make_mesh, zz, c):
    import trees23
    D, wall, m = json.loads(JSON.read_text(encoding="utf-8")), border26.wall_line(), border26.mid()
    rng = np.random.default_rng(5)
    out = []
    for i, (x, y, H, sp) in enumerate(D["near"]):
        put(f"ENV_Ring_{i:03d}", sp, (x, y), zz(x, y) - .05, H, float(rng.uniform(0, 6.28)), c, collide=wall.contains(Point(x, y)), wide=float(rng.uniform(.92, 1.12)))
        out.append((x, y, sp))
    parts = {}
    for x, y, H, sp in D["far"]:
        k = int((math.atan2(y - m[1], x - m[0]) % (2 * math.pi)) // (math.pi / 4))
        parts.setdefault(k, []).append((x, y, zz(x, y) - .1, H, sp, float(rng.uniform(0, 6.28))))
    for k, L in parts.items():
        trees23.wood(make_mesh, f"ENV_Far_Trees_{k}", L, c)
    return len(D["near"]), len(D["far"]), out


def horizon(make_mesh, zz, c):
    """QA29: the closed edge of a wood behind the last trees. Without it the white sky shone between and under their crowns. Lower than the houses."""
    m, n, R, W, H = border26.mid(), 14 * 6, 343.5, 150.0, 13.0
    V, F, U, N = [], [], [], []
    for i in range(n):
        a, b = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
        p, q = m + R * np.array([math.cos(a), math.sin(a)]), m + R * np.array([math.cos(b), math.sin(b)])
        z0, z1 = zz(*p) - .15, zz(*q) - .15
        o = len(V)
        V += [(*q, z1), (*p, z0), (*p, z0 + H), (*q, z1 + H)]                             # seen from the park
        F.append((o, o + 1, o + 2, o + 3))
        U += [((i + 1) / 6, .004), (i / 6, .004), (i / 6, .996), ((i + 1) / 6, .996)]
        d = [np.array([-math.cos(t), -math.sin(t), .95]) for t in (b, a, a, b)]
        N += [tuple(x / np.linalg.norm(x)) for x in d]
    ob = make_mesh("ENV_Far_Edge", np.array(V), F, ["far_edge"], collection=c, uv=np.array(U), mode="none")
    ob.data.shade_smooth()
    ob.data.normals_split_custom_set(N)


def patches(make_mesh, zz, solid, trunks, c):
    """Earth and litter under the trees, clover, dry places and flowers on the open lawn. Squares of 3 x 3 fields that follow the ground, a few
    millimetres over it, further out a little more so that they do not flicker."""
    from terrain16 import STREET_N
    rng = np.random.default_rng(41)
    m = border26.mid()
    V, F, uv, done = [], [], [], []

    def patch(x, y, r, k):
        if solid.distance(Point(x, y)) < r + .3:                  # the owner wants clean grass next to the concrete and the path
            return False
        used = {l for a, b, q, l in done if math.hypot(x - a, y - b) < (r + q) * 1.42}
        lv = next(l for l in range(99) if l not in used)
        if lv > 3:
            return False
        done.append((x, y, r, lv))
        d = math.hypot(x - m[0], y - m[1])
        lift = .006 + .004 * lv + .0009 * max(0, d - 60)
        t = rng.uniform(0, 6.28)
        i, j = divmod(k, 2)
        n = 6 if 58 < float(np.dot(STREET_N, (x, y))) < 80 else 3 if r < 6 else 4          # the slope to the street is not flat
        o = len(V)
        for a in np.linspace(-1, 1, n + 1):
            for b in np.linspace(-1, 1, n + 1):
                p = x + r * (a * math.cos(t) - b * math.sin(t)), y + r * (a * math.sin(t) + b * math.cos(t))
                V.append((*p, zz(*p) + lift))
        for a in range(n):
            for b in range(n):
                q = [(a, b), (a + 1, b), (a + 1, b + 1), (a, b + 1)]
                F.append(tuple(o + e * (n + 1) + f for e, f in q))
                uv.extend(((j + .004 + .992 * e / n) / 2, 1 - (i + 1 - .004 - .992 * f / n) / 2) for e, f in q)
        return True
    for x, y, sp in trunks:
        if math.hypot(x - m[0], y - m[1]) < 95:
            patch(x + rng.normal(0, .3), y + rng.normal(0, .3), {"S": 3.0, "F": 3.0, "P": 3.0}.get(sp, rng.uniform(1.9, 2.8)), 0)
    n = 0
    for _ in range(2500):
        a, r = rng.uniform(0, 2 * math.pi), math.sqrt(rng.uniform(25 ** 2, 170 ** 2))
        x, y = m + r * np.array([math.cos(a), math.sin(a)])
        if 69 < float(np.dot(STREET_N, (x, y))) < 126 or FAIR.distance(Point(x, y)) < 9 or FAIR2.distance(Point(x, y)) < 9:
            continue
        k = int(rng.choice([1, 2, 3], p=[.42, .30, .28]))
        if patch(x, y, float(rng.uniform(1.8, 4.2) * (1 + r / 130)), k):
            n += 1
            if n > 330:
                break
    make_mesh("ENV_Lawn_Patches", np.round(np.array(V), 4), F, ["lawn_patch"], collection=c, uv=np.array(uv), mode="none", smooth_angle=60)
    return len(done)


def alley(bs, t16, zf, c):
    """The walk along the fence of the street (ya_pano_03, v2_039): asphalt with light kerbs, benches in bays, low lamps. It runs along the street and
    does not touch the path round the park."""
    from surround23 import Kit, quads
    xy = t16.street_xy
    r = math.atan2(t16.STREET_E[1], t16.STREET_E[0])
    Q, U = [], []

    def strip(s0, s1, d0, d1, lift):
        n = max(1, int(round(s1 - s0)))
        for i in range(n):
            a, b = s0 + (s1 - s0) * i / n, s0 + (s1 - s0) * (i + 1) / n
            for e, f in zip(np.linspace(d0, d1, 4)[:-1], np.linspace(d0, d1, 4)[1:]):
                P = [xy(a, e), xy(b, e), xy(b, f), xy(a, f)]
                Q.append([[*p, zf(*p) + lift] for p in P][::-1] if np.cross(np.r_[P[1] - P[0], 0], np.r_[P[3] - P[0], 0])[2] < 0 else [[*p, zf(*p) + lift] for p in P])
                w = [(a / 8, e / 8), (b / 8, e / 8), (b / 8, f / 8), (a / 8, f / 8)]
                U.append(w[::-1] if len(Q[-1]) and tuple(np.round(Q[-1][0][:2], 6)) != tuple(np.round(P[0], 6)) else w)
    S = np.arange(-91, 92, 14.0)
    strip(-104, 104, 73.2, 75.6, .014)
    for s in S:
        strip(s - 1.7, s + 1.7, 75.6, 76.9, .014)
    quads(bs, "ENV_Alley", Q, U, "road", c)
    K = Kit(bs, "ENV_Alley_Kerbs", c, 40)
    for d in (73.14, 75.66):
        for s in np.arange(-104, 104, 2.0):
            a, b = xy(s, d), xy(s + 2, d)
            K.box(*(a + b) / 2, zf(*((a + b) / 2)) - .10, 2.0, .10, .125, "curb", r)
    K.done()
    for i, s in enumerate(S):
        K = Kit(bs, f"ENV_Alley_Bench_{i:02d}", c, 30)
        p = xy(s, 76.3)
        z = zf(*p)
        n = np.array(t16.STREET_N)
        for e in (-.72, .72):
            K.box(*xy(s + e, 76.3), z, .09, .50, .42, "dark", r)
            K.bar((*xy(s + e, 76.52), z + .40), (*xy(s + e, 76.66), z + .88), .028, "dark", 4)
        for k in range(4):
            K.box(*xy(s, 76.10 + .125 * k), z + .42, 1.9, .10, .035, "wood", r)
        for k in range(2):
            K.box(*(xy(s, 76.60 + .04 * k)), z + .60 + .15 * k, 1.9, .035, .10, "wood", r)
        K.done(mode="hull")
        if i % 2 == 0:
            K = Kit(bs, f"ENV_Alley_Lamp_{i:02d}", c, 40)
            p = xy(s + 3.4, 76.2)
            K.cone(*p, zf(*p), .055, 4.4, "black", 8, .042)
            K.cone(*p, zf(*p) + 4.4, .10, .34, "white", 10, .16), K.cone(*p, zf(*p) + 4.74, .24, .08, "black", 10, .10)
            K.done(mode="hull")


def fair(bs, t16, c):
    """The rides behind the park (ya_pano_01, ya_pano_02, v1_046, v1_196, v2_123, v2_198, fk_sajt_22 and 30): asphalt, the green rail, the wheel, stalls with
    pointed roofs, carousels, the hall with the striped roof."""
    import surround23 as s23
    from mathutils.geometry import tessellate_polygon
    zf = lambda x, y: float(t16.lawn_z(np.array([[x, y]]))[0])
    z, Kit = -.02, s23.Kit
    V, F, U = [], [], []
    for g in (FAIR, FAIR2, Polygon([(-27, -58), (10, -66), (12, -73), (-24, -66)])):
        P = np.array(g.buffer(2.0, quad_segs=6).exterior.coords)[:-1]
        P = P if Polygon(P).exterior.is_ccw else P[::-1]
        o = len(V)
        V += [(*p, zf(*p) + .02 + .004 * (g is FAIR) + .008 * (g is FAIR2)) for p in P]
        for a in tessellate_polygon([[(*p, 0.) for p in P]]):
            e, f = P[a[1]] - P[a[0]], P[a[2]] - P[a[0]]
            a = a if e[0] * f[1] - e[1] * f[0] > 0 else a[::-1]
            F.append(tuple(o + i for i in a))
            U += [(P[i] / 8.0).tolist() for i in a]
    bs.make_mesh("ENV_Fair_Asphalt", np.array(V), F, ["road"], collection=c, mode="none", uv=np.array(U), smooth_angle=30)
    K = Kit(bs, "ENV_Ferris_Wheel", c, 40)
    s23.wheel(K, 57.0, -85.0, z, math.atan2(16.4 + 85, 29.4 - 57))
    K.done()
    K = Kit(bs, "ENV_Rides", c, 38)
    s23.apple(K, 26.5, -66.5, z, -.25)
    s23.carousel(K, 43.5, -66.5, z, 4.0)
    s23.swings(K, 70.5, -70.0, z)
    s23.mast(K, 38.5, -92.0, z)
    s23.carousel(K, -48.0, -84.0, z, 4.4)
    s23.swings(K, -31.0, -80.0, z)
    s23.barrier(K, [(68, -49.2), (54, -48.6), (40, -48.4), (26, -48.6), (12, -49.4)], z)
    s23.barrier(K, [(-28, -53.2), (-42, -55.2), (-56, -57.6), (-69, -59.8)], z)
    # hall of the bumper cars: roof in white and green strips, blue posts, a dark floor (v2_198)
    cx, cy, a, L, W = -44.0, -67.5, .16, 24.0, 10.0
    ca, sa = math.cos(a), math.sin(a)
    R = lambda u, v: (cx + ca * u - sa * v, cy + sa * u + ca * v)
    for i in range(12):
        u0, u1 = L * (i / 12 - .5), L * ((i + 1) / 12 - .5)
        for sg in (-1, 1):
            K.add([(*R(u0, 0), z + 4.5), (*R(u1, 0), z + 4.5), (*R(u1, sg * W * .56), z + 3.3), (*R(u0, sg * W * .56), z + 3.3)], [(0, 1, 2, 3)], "green" if i % 2 else "white", (*R(0, 0), z + 1))
        if i % 3 == 0 or i == 11:
            for sg in (-1, 1):
                K.bar((*R(u0 if i < 11 else u1, sg * W * .5), z), (*R(u0 if i < 11 else u1, sg * W * .5), z + 3.4), .09, "blue", 6)
    for sg in (-1, 1):
        K.box(*R(0, sg * W * .56), z + 2.95, L, .10, .38, "yellow", a)
        K.box(*R(sg * L / 2, 0), z + 2.95, .10, W * 1.12, .38, "orange", a)
    K.box(cx, cy, z, L, W, .22, "dark", a)
    for i, (u, v) in enumerate(((-8, -2), (-4, 2), (0, -1.5), (4.5, 1.8), (8, -2.2), (-9.5, 2.6))):
        K.box(*R(u, v), z + .25, 1.7, 1.05, .55, ("red", "blue", "yellow", "orange", "lime", "purple")[i], a + i)
    K.done()
    K = Kit(bs, "ENV_Balloon_Ride", c, 40)
    s23.balloons(K, -8.5, -66.0, z)
    K.done()
    K = Kit(bs, "ENV_Stalls", c, 35)
    s23.stall_row(K, [(39.5, -80.5), (44.2, -77.8), (48.6, -79.6), (53.4, -76.4), (62.8, -78.8), (67.6, -76.4), (72.5, -80.2), (17.0, -79.0), (21.5, -80.5), (26.5, -79.5)], lambda x, y: z)
    s23.stall_row(K, [(-25.0, -66.0), (-59.5, -80.5), (-62.0, -75.0), (-36.0, -97.0), (-42.0, -98.5)], lambda x, y: z)
    K.done()
    K = Kit(bs, "ENV_Poles", c, 40)
    for x, y, h in ((14, -55, 8.0), (34, -54.5, 8.0), (62, -56, 8.0), (-30, -60, 8.0), (-56, -65, 8.0)):
        K.cone(x, y, z - .1, .14, h, "concrete", 8, .09)
        K.bar((x, y, h - .2), (x + .1, y + 1.3, h + .25), .04, "grey", 5), K.box(x + .12, y + 1.6, h + .18, .26, .7, .12, "grey", 0)
    K.done()


if __name__ == "__main__":
    plant()
