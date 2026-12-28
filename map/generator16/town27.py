"""QA27: the town round the park as solid houses.

On a screenshot of the game (28.12.2026) the round picture of the town of QA26 was black, and so were the leaves: both used the material kind
"Foliage" of the add-on, which gets about a tenth of the light of an ordinary wall in the shade. So the town is made of plain opaque walls now.

The houses stand where they stand in life. Their outlines are read from the satellite view foto_parka/sputnik/sat_yandex.jpg (1.805 m a pixel, turned
by the direction of the street), the number of floors from the length of the shadows and from fk_sajt_18, 20, 26 and ya_pano_03. The street, the
brick house, and the five-storey houses across the street were found from the photographs in QA23 and fall on their roofs in the satellite view.
Houses further than NEAR are moved towards the park and made smaller by the same factor: from the park they look as big as in life.
The walls are drawn here, no pixel is taken from a photograph or from the satellite view.

    python map/generator16/town27.py        draws textures/qa27_town.jpg and qa27_leaves.jpg again"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

HERE = Path(__file__).resolve().parent
TEX = HERE.parent / "textures"
PX, TURN, PIX0, PLAN0 = 1.805, -2.5, np.array([867.5, 558.5]), np.array([5.0, 8.85])      # metres a pixel; the middle of the court in the view and in the plan
NEAR, FAR = 250.0, 330.0                                          # houses beyond NEAR are drawn in; none ends up further than FAR
S, SIZE = 14, 2048                                                # pixels a metre of the drawn walls, side of the picture

# kind, floors, ends of the middle line in pixels of the satellite view, depth m, tone, roof
HOUSES = [
    # the quarter across the street (the four houses at the street itself stand in surround23.street)
    ("k", 5, 724, 567, 745, 545, 12, 0, "dark"), ("k", 5, 702, 604, 727, 578, 14, 2, "white"), ("k", 5, 668, 621, 688, 603, 13, 2, "white"),
    ("k", 5, 670, 628, 687, 646, 12, 1, "white"), ("k", 5, 724, 626, 750, 597, 12, 0, "dark"), ("k", 5, 737, 702, 796, 648, 12, 1, "dark"),
    ("k", 5, 701, 660, 729, 686, 11, 0, "dark"), ("k", 5, 657, 712, 687, 684, 12, 2, "white"), ("k", 5, 646, 640, 666, 660, 12, 1, "white"),
    ("k", 5, 661, 497, 695, 468, 13, 2, "white"),
    # the new building on the corner, the hall behind it, the house of culture by the pond
    ("m", 4, 833, 680, 876, 724, 88, 0, "dark"), ("m", 2, 783, 730, 810, 755, 58, 1, "dark"), ("d", 4, 940, 574, 966, 597, 70, 0, "dark"),
    # along the street to the north-west
    ("k", 5, 713, 456, 738, 430, 14, 2, "white"), ("k", 5, 742, 412, 760, 393, 13, 1, "white"), ("k", 5, 776, 395, 800, 367, 13, 2, "white"),
    ("k", 5, 735, 358, 766, 332, 13, 1, "white"), ("k", 5, 805, 338, 822, 356, 13, 2, "white"), ("k", 5, 828, 343, 858, 313, 14, 2, "white"),
    ("k", 5, 862, 310, 886, 286, 14, 1, "white"), ("k", 5, 858, 268, 886, 286, 13, 1, "white"), ("k", 5, 640, 375, 662, 402, 13, 0, "dark"),
    # the tall houses in the north and north-east
    ("p", 22, 800, 200, 842, 160, 17, 0, "dark"), ("p", 20, 855, 160, 894, 120, 17, 1, "dark"), ("p", 9, 885, 197, 907, 163, 13, 2, "dark"),
    ("p", 9, 937, 178, 957, 200, 13, 3, "dark"), ("p", 9, 1005, 165, 1032, 135, 13, 0, "dark"),
    ("p", 9, 1102, 430, 1146, 444, 13, 3, "dark"), ("p", 9, 1146, 444, 1168, 434, 13, 3, "dark"), ("p", 14, 1183, 450, 1199, 441, 16, 0, "dark"),
    ("p", 16, 1066, 505, 1103, 468, 15, 1, "dark"), ("p", 9, 1117, 492, 1135, 474, 14, 2, "dark"), ("p", 9, 1181, 345, 1183, 400, 13, 0, "dark"),
    ("p", 9, 1195, 405, 1240, 422, 13, 2, "dark"),
    # the tall houses in the south
    ("p", 22, 703, 878, 775, 806, 18, 1, "dark"), ("p", 9, 716, 745, 768, 793, 15, 3, "dark"), ("p", 9, 652, 832, 690, 874, 14, 0, "dark"),
    ("p", 12, 856, 822, 895, 819, 16, 2, "dark"), ("p", 12, 851, 828, 862, 872, 16, 2, "dark"), ("p", 12, 905, 850, 965, 905, 15, 0, "dark"),
    ("p", 14, 800, 880, 833, 860, 18, 3, "dark"),
]
FH = {"k": 2.95, "p": 2.8, "m": 3.9, "d": 4.0}
FOOT = {"k": 1.4, "p": 1.9, "m": .5, "d": .6}
TOP = {"k": .7, "p": 1.3, "m": 1.0, "d": 1.4}


def mid():
    import border26
    return border26.mid()


def plan(p):
    """Pixels of the satellite view -> metres of the plan."""
    import terrain16 as t16
    g = (np.atleast_2d(np.asarray(p, float)) - PIX0) * PX * [1, -1]
    r = math.radians(-TURN)
    g = np.column_stack([g[:, 0] * math.cos(r) - g[:, 1] * math.sin(r), g[:, 0] * math.sin(r) + g[:, 1] * math.cos(r)])
    q = -math.sqrt(.5)                                            # the street lies south-west of the park and runs north-west
    n, e = q * g[:, 0] + q * g[:, 1], q * g[:, 0] - q * g[:, 1]
    return PLAN0 + n[:, None] * t16.STREET_N + e[:, None] * t16.STREET_E


def houses():
    """[kind, floors, corners (4, 2) anticlockwise with the first side along the length, scale, tone, roof, distance in life]"""
    m, out = mid(), []
    for kind, fl, x0, y0, x1, y1, dep, tone, roof in HOUSES:
        a, b = plan([(x0, y0), (x1, y1)])
        u = (b - a) / np.linalg.norm(b - a)
        v = np.array([-u[1], u[0]]) * dep / 2
        P = np.array([a - v, b - v, b + v, a + v])
        d = float(np.linalg.norm(P.mean(0) - m))
        k = 1.0 if d < NEAR else (NEAR + (FAR - NEAR) * (1 - math.exp(-(d - NEAR) / 260))) / d
        out.append((kind, fl, m + (P - m) * k, k, tone, roof, d))
    return out


# ---- pictures ----------------------------------------------------------------------------------------------------------------
def cells():
    """name -> x, y, width, height in pixels of the picture (y from the top) and width in metres. Walls are drawn for the greatest number of floors."""
    C, x = {}, 8
    for i in range(4):                                             # panel house: 22 floors, a section 26.4 m and an end wall
        C[f"p{i}"] = (x, 8, round(26.4 * S), round((FOOT["p"] + 22 * FH["p"] + .1) * S), 26.4)
        x += round(26.4 * S) + 16
        if i < 2:
            C[f"pe{i}"] = (x, 8, 13 * S, round((FOOT["p"] + 22 * FH["p"] + .1) * S), 13.0)
            x += 13 * S + 16
    y, x = 8 + round((FOOT["p"] + 22 * FH["p"] + .1) * S) + 16, 8
    for i in range(3):
        C[f"k{i}"] = (x, y, 31 * S, round((FOOT["k"] + 5 * FH["k"] + .1) * S), 31.0)
        x += 31 * S + 16
        C[f"ke{i}"] = (x, y, 12 * S, C[f"k{i}"][3], 12.0)
        x += 12 * S + 16
    y, x = y + C["k0"][3] + 16, 8
    for i in range(2):
        C[f"m{i}"] = (x, y, 36 * S, round((FOOT["m"] + 4 * FH["m"] + .1) * S), 36.0)
        x += 36 * S + 16
    C["d0"] = (x, y, 36 * S, round((FOOT["d"] + 4 * FH["d"] + .1) * S), 36.0)
    y, x = y + C["m0"][3] + 40, 8
    for i, n in enumerate(("dark", "white", "wall", "shade")):       # roofs, plain edges
        C[n] = (8 + i * 150, y, 128, 128, 8.0)
    return C


def draw():
    """qa27_town.jpg. The walls are light: in the game dark colours in the shade fall to black."""
    from PIL import Image
    from surround23 import Wall, _noise
    im = np.full((SIZE, SIZE, 3), 200, np.float32)
    C = cells()

    def put(n, f):
        x, y, w, h, _ = C[n]
        a = np.clip(f, 0, 255)[-h:, :w]
        im[y - 6:y + h + 6, x - 6:x + w + 6] = np.pad(a, ((6 + h - a.shape[0], 6), (6, 6 + w - a.shape[1]), (0, 0)), "edge")
    panel = [((232, 232, 226), (150, 182, 210)), ((238, 228, 206), (214, 158, 118)), ((226, 230, 224), (150, 184, 158)), ((236, 222, 208), (200, 128, 104))]
    H = FOOT["p"] + 22 * FH["p"] + .1
    for i, (base, band) in enumerate(panel):
        r = np.random.default_rng(270 + i)
        f = Wall(26.4, H, S, base, r, 0)
        cols = ((3.6, 16.4), (.6, 13.2, 20.9), (6.8, 13.2), (3.6, 16.4))[i]
        for x in cols:
            f.rect(x - .4, 1.8, x + 5.3, H, band, .55)
        for k in range(22):
            y = FOOT["p"] - .1 + k * FH["p"]
            f.rect(0, y - .10, 26.4, y - .03, (0, 0, 0), .14)
            for x in np.arange(0, 26.4, 3.2):
                f.rect(x, y, x + .06, y + FH["p"], (0, 0, 0), .10)
            for x in cols:
                if k:
                    f.loggia(x, y + .12, 4.9, 2.42)
            for x in np.arange(.75, 24.8, 3.2):
                if all(x + 1.7 < c or x > c + 5.0 for c in cols):
                    f.window(x, y + .75, 1.65, 1.5)
        put(f"p{i}", f.done())
        if i < 2:
            f = Wall(13, H, S, base, r, 0)
            f.rect(5.2, 1.8, 7.8, H, band, .55)
            for k in range(22):
                y = FOOT["p"] - .1 + k * FH["p"]
                f.rect(0, y - .10, 13, y - .03, (0, 0, 0), .14)
                for x in (0, 3.25, 6.5, 9.75):
                    f.rect(x, y, x + .06, y + FH["p"], (0, 0, 0), .10)
                f.window(5.75, y + .75, 1.4, 1.5)
            put(f"pe{i}", f.done())
    H = FOOT["k"] + 5 * FH["k"] + .1
    for i, (base, seam) in enumerate((((214, 192, 160), 0), ((226, 222, 210), 1), ((232, 226, 206), 0))):
        for name, W in ((f"k{i}", 31.0), (f"ke{i}", 12.0)):
            r = np.random.default_rng(280 + i)
            f = Wall(W, H, S, base, r, 0)
            f.rect(0, 0, W, .9, (160, 156, 150))
            f.rect(0, H - .45, W, H, (236, 232, 222))
            for k in range(5):
                y = FOOT["k"] + k * FH["k"]
                if seam:
                    f.rect(0, y - .06, W, y + .02, (0, 0, 0), .16)
                    for x in np.arange(0, W, 3.1):
                        f.rect(x, y, x + .06, y + FH["k"], (0, 0, 0), .12)
                if W < 20:
                    f.window(3.0, y + .75, 1.3, 1.5), f.window(7.7, y + .75, 1.3, 1.5)
                    continue
                for j in range(10):
                    x = .8 + j * 3.1
                    if k and j in (1, 4, 6, 9):                     # balcony, half of them glazed
                        if r.random() < .5:
                            f.loggia(x - .55, y - .02, 2.75, 2.35)
                        else:
                            f.window(x - .1, y + .05, .85, 2.15, 1), f.window(x + .95, y + .75, 1.05, 1.45, 1)
                            f.rect(x - .5, y, x + 2.2, y + .95, [(218, 214, 204), (170, 188, 184), (210, 190, 156)][int(r.integers(3))])
                            f.rect(x - .55, y - .12, x + 2.25, y, (130, 126, 120))
                    elif j == 2 or j == 7:                          # staircase
                        f.window(x + .2, y + 1.6, 1.1, 1.1)
                    else:
                        f.window(x, y + .75, 1.45, 1.5)
            f.dirt(.5)
            put(name, f.done())
    H = FOOT["m"] + 4 * FH["m"] + .1
    for i, (base, dark) in enumerate((((232, 232, 230), (120, 134, 148)), ((222, 216, 204), (146, 150, 152)))):
        r = np.random.default_rng(290 + i)
        f = Wall(36, H, S, base, r, 0)
        for k in range(4):
            y = FOOT["m"] + k * FH["m"]
            f.rect(0, y + .7, 36, y + 3.1, dark)
            for x in np.arange(0, 36, 1.5):
                f.glass(x + .06, y + .78, x + 1.44, y + 3.02)
            for x in np.arange(0, 36, 6.0):
                f.rect(x - .35, y, x + .35, y + FH["m"], base)
        put(f"m{i}", f.done())
    H = FOOT["d"] + 4 * FH["d"] + .1
    r = np.random.default_rng(299)
    f = Wall(36, H, S, (232, 228, 218), r, 0)                      # house of culture: a high hall with narrow piers before the glass
    f.rect(0, .6, 36, H - 3.2, (128, 144, 158))
    for x in np.arange(0, 36, 1.8):
        for z in np.arange(.7, H - 4.0, 2.6):
            f.glass(x + .05, z, x + 1.75, z + 2.5)
    for x in np.arange(0, 36, 3.6):
        f.rect(x - .30, 0, x + .30, H, (238, 235, 226)), f.rect(x + .30, 0, x + .42, H, (0, 0, 0), .22)
    put("d0", f.done())
    rng = np.random.default_rng(5)
    for n, col in (("dark", (128, 130, 134)), ("white", (222, 226, 230)), ("wall", (226, 222, 212)), ("shade", (150, 148, 144))):
        q = np.array(col, np.float32) * (1 + _noise(rng, 128, 128, 14, .05) + _noise(rng, 128, 128, 1.5, .02))[..., None]
        if n == "white":
            q[:, ::16] *= .90
        put(n, q)
    Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).save(TEX / "qa27_town.jpg", quality=84, optimize=True)


def leaves():
    """qa27_leaves.jpg: a closed crown seen from the side, 6 m, repeats. For the far wood, which is solid."""
    import cv2
    from PIL import Image
    a = np.asarray(Image.open(TEX / "qa23_foliage.png").convert("RGBA")).astype(np.float32)
    n, r = 1024, np.random.default_rng(7)
    h = a.shape[0] // 4
    B = [a[i * h:(i + 1) * h, j * h:(j + 1) * h] for i in range(2) for j in range(4)]
    B = [np.dstack([b[..., :3] * b[..., 3:] / 255, b[..., 3]]) for b in B]                # premultiplied, no pale seams
    out = np.full((n, n, 3), (40, 54, 26), np.float32)
    N = 1500
    for i in range(N):
        s = int(r.uniform(70, 130))
        M = cv2.getRotationMatrix2D((h / 2, h / 2), float(r.uniform(-60, 60)), 1.0)
        q = cv2.resize(cv2.warpAffine(B[int(r.integers(len(B)))], M, (h, h)), (s, s), interpolation=cv2.INTER_AREA)
        x, y = r.integers(0, n, 2)
        lump = math.sin(x / n * 6.283 * 2 + 1) * math.sin(y / n * 6.283 * 3) * .5 + .5
        k = (.60 + .50 * i / N) * (.86 + .22 * lump) + r.uniform(-.05, .05)
        ix, iy = (np.arange(s) + x) % n, (np.arange(s) + y) % n
        d = out[np.ix_(iy, ix)]
        out[np.ix_(iy, ix)] = d * (1 - q[..., 3:] / 255) + q[..., :3] * k
    print("leaves: mean", out.mean((0, 1)).round())
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(TEX / "qa27_leaves.jpg", quality=84, optimize=True)


# ---- geometry ----------------------------------------------------------------------------------------------------------------
def build_houses(make_mesh, c, z0=-.45):
    C = cells()
    groups = {}

    def uv(n, u0, u1, v0, v1):
        x, y, w, h, _ = C[n]
        return [((x + a * w) / SIZE, 1 - (y + (1 - b) * h) / SIZE) for a, b in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))]
    for i, (kind, fl, P, k, tone, roof, d) in enumerate(houses()):
        a = math.degrees(math.atan2(*(P.mean(0) - mid())[::-1])) % 360
        V, F, U = groups.setdefault((kind if kind in "pk" else "m", int(a // 90)), ([], [], []))
        h, full = FOOT[kind] + fl * FH[kind], {"k": 5, "p": 22, "m": 4, "d": 4}[kind]
        vt = h / (FOOT[kind] + full * FH[kind] + .1)

        def quad(p, u):
            o = len(V)
            V.extend(p)
            F.append((o, o + 1, o + 2, o + 3))
            U.extend(u)

        def wall(p, q, z1, z2, name, sections, v0=0.0, v1=1.0):
            for g in range(sections):
                A, B = p + (q - p) * g / sections, p + (q - p) * (g + 1) / sections
                quad([(*A, z0 + z1), (*B, z0 + z1), (*B, z0 + z2), (*A, z0 + z2)], uv(name, 0, 1, v0, v1))

        def slab(Q, z1, z2, side, top):
            for j in range(4):
                wall(Q[j], Q[(j + 1) % 4], z1, z2, side, 1, .1, .2)
            quad([(*q, z0 + z2) for q in Q], uv(top, .05, .95, .05, .95))
        ctr, e = P.mean(0), P[1] - P[0]
        L, D = np.linalg.norm(P[1] - P[0]) / k, np.linalg.norm(P[2] - P[1]) / k
        e, n = e / np.linalg.norm(e), (P[2] - P[1]) / np.linalg.norm(P[2] - P[1])
        t = kind + str(tone)
        end = {"p": f"pe{tone % 2}", "k": f"ke{tone}", "m": t, "d": t}[kind]
        for j in range(4):
            p, q, l = P[j], P[(j + 1) % 4], (L, D)[j % 2]
            nm = t if j % 2 == 0 else end
            wall(p, q, 0, h * k, nm, max(1, round(l / C[nm][4])), 0, vt)
        o = {"p": .25, "k": .45, "m": .3, "d": .8}[kind]
        rect = lambda a, b, s=0.0, w=0.0: np.array([ctr + e * (s + x * a) * k + n * (w + y * b) * k for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        slab(rect(L / 2 + o, D / 2 + o), h * k, (h + TOP[kind]) * k, "wall", roof)
        if kind == "k" and roof == "white":                      # low pitched roof of pale sheet
            R0, R1 = rect(L / 2 + o, D / 2 + o), rect(L / 2 - D / 2, .01)
            z1, z2 = (h + TOP[kind]) * k, (h + TOP[kind] + 1.9) * k
            for j in range(4):
                A, B = R0[j], R0[(j + 1) % 4]
                quad([(*A, z0 + z1), (*B, z0 + z1), (*R1[(j + 1) % 4], z0 + z2), (*R1[j], z0 + z2)], uv("white", .05, .95, .05, .95))
        m = max(1, round(L / {"p": 26.4, "k": 15.5, "m": 30, "d": 40}[kind]))
        for g in range(m):                                       # houses of the lifts, chimneys, plant on the roof
            s = (g + .5) * L / m - L / 2
            a, b, u = {"p": (3.2, 2.4, 2.8), "k": (.6, .4, 1.5), "m": (4.5, 3.0, 2.2), "d": (9.0, 12.0, 4.5)}[kind]
            top = h + TOP[kind] + (1.0 if kind == "k" and roof == "white" else 0)
            slab(rect(a, b, s, D * .08), (top - .3) * k, (top + u) * k, "shade" if kind == "k" else "wall", "dark")
    for (kind, q), (V, F, U) in groups.items():
        make_mesh(f"ENV_Town_{kind}{q}", np.array(V), F, ["town"], collection=c, uv=np.array(U), mode="none")
    return len(HOUSES)


def ground(make_mesh, c, zf, hole):
    """Far lawn round the lawn of the park, with the street in it. hole: the part of the lawn that belongs to the park."""
    import terrain16 as t16
    from mathutils.geometry import tessellate_polygon
    E, N, m = t16.STREET_E, t16.STREET_N, mid()
    sm, dm = float(m @ E), float(m @ N)
    s = np.arange(-360, 361, 30.0) + round(sm)
    d = np.unique(np.r_[np.arange(-340, 60, 40.0), 60, 63, 66, 69, 72, 75, 85, 95.6, 118.2, np.arange(140, 401, 40.0)])
    V, F, M, U, known = [], [], [], [], {}

    def point(v, z):
        k = (round(v[0], 3), round(v[1], 3), round(float(z), 3))
        if k not in known:
            known[k] = len(V)
            V.append(k)
        return known[k]
    disc = Point(*m).buffer(345, quad_segs=20)
    q = hole.buffer(-1.0)
    for i in range(len(s) - 1):
        for j in range(len(d) - 1):
            cell = Polygon([t16.street_xy(s[i], d[j]), t16.street_xy(s[i + 1], d[j]), t16.street_xy(s[i + 1], d[j + 1]), t16.street_xy(s[i], d[j + 1])])
            road = d[j] >= 95.5 and d[j + 1] <= 118.3
            g = cell.intersection(disc).difference(q)
            for p in getattr(g, "geoms", [g]):
                if p.geom_type != "Polygon" or p.area < .05:
                    continue
                p = shapely.geometry.polygon.orient(p.simplify(.01))
                rings = [np.array(r.coords)[:-1] for r in (p.exterior, *p.interiors)]
                P = np.vstack(rings)
                T = tessellate_polygon([[(*v, 0.0) for v in r] for r in rings])
                z = zf(P) - (.12 if road else .02)
                o = [point(v, w) for v, w in zip(P, z)]
                for a in T:
                    k = P[list(a)]
                    e, g_ = k[1] - k[0], k[2] - k[0]
                    turn = e[0] * g_[1] - e[1] * g_[0]
                    if abs(turn) < 1e-3:
                        continue
                    a = a if turn > 0 else a[::-1]
                    F.append(tuple(o[x] for x in a))
                    M.append(int(road))
                    U += [(P[x] / (8.0 if road else 4.0)).tolist() for x in a]
    make_mesh("ENV_Far_Lawn", np.array(V), F, ["grass", "road"], M, c, mode="none", uv=np.array(U), smooth_angle=40)


def crown(rng, fine=3):
    """Closed crown of several lumps, radius about 1, height 0..1, leaves down to the ground."""
    import bmesh
    from mathutils import Vector, noise
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=fine, radius=1.0)
    off = Vector(rng.uniform(-50, 50, 3).tolist())
    V = []
    for v in bm.verts:
        p = v.co.copy()
        k = 1 + .30 * noise.noise(p * 1.3 + off) + .26 * noise.noise(p * 2.9 + off) + (.13 * noise.noise(p * 6.5 + off) if fine > 2 else 0)
        r = k * (1.06 - .20 * max(p.z, 0) ** 2)                     # broad below, narrower to the top
        V.append((p.x * r, p.y * r, p.z * k))
    V = np.array(V)
    z = np.clip(V[:, 2], -.45, None)
    V[:, 2] = (z - z.min()) / np.ptp(z)
    F = [tuple(v.index for v in f.verts) for f in bm.faces]
    F = [f for f in F if V[list(f), 2].max() > 1e-6]
    bm.free()
    return V, F


def upright(ob):
    """In a deep fold of a crown a smooth normal can look through its own face: such a corner takes the normal of the face."""
    N = [tuple(n.vector) for n in ob.data.corner_normals]
    for p in ob.data.polygons:
        for i in p.loop_indices:
            if sum(a * b for a, b in zip(N[i], p.normal)) < .12:
                N[i] = tuple(p.normal)
    ob.data.normals_split_custom_set(N)


def wood(make_mesh, c, zf, blocks):
    """The far wood. In the north, east and south the park goes on as a wood: groves with gaps, through which the town is seen. On the side of
    the street trees stand in the yards between the houses. The trees are pictures on crossed cards (trees23.wood), between and under
    them low solid crowns, so that the foot of the wood is closed."""
    import trees23
    import terrain16 as t16
    rng = np.random.default_rng(27)
    m = mid()
    grove = [crown(rng) for _ in range(7)]
    pts, cells_ = [], {}

    def free(x, y, d):
        return all((x - p) ** 2 + (y - q) ** 2 > d * d for p, q, *_ in pts)

    def ok(x, y, gap):
        d = float(np.dot((x, y), t16.STREET_N))
        return not 86 < d < 121 and blocks.distance(Point(x, y)) > gap and math.hypot(x - m[0], y - m[1]) < 338 and math.hypot(x - 57, y + 85) > 28
    for i in range(46):                                            # groves of the park
        a = 2 * math.pi * (i + rng.uniform(-.3, .3)) / 46
        r = (175, 235, 295)[i % 3] + rng.uniform(-16, 16)
        x0, y0 = m + r * np.array([math.cos(a), math.sin(a)])
        if float(np.dot((x0, y0), t16.STREET_N)) > 70:
            continue
        w, big = rng.uniform(13, 24), rng.uniform(.85, 1.15)
        for _ in range(int(rng.integers(9, 15))):
            s, q = rng.normal(0, w), rng.normal(0, 6.0)             # long across the view, not deep
            x, y = x0 - math.sin(a) * s + math.cos(a) * q, y0 + math.cos(a) * s + math.sin(a) * q
            if ok(x, y, 7) and free(x, y, 6.0):
                pts.append((x, y, float(rng.uniform(8.5, 14.5) * big * (1 - .25 * min(abs(s) / 2 / w, 1))), True))
    n = 0
    for _ in range(4000):                                          # yards
        a, r = rng.uniform(0, 2 * math.pi), math.sqrt(rng.uniform(110 ** 2, 335 ** 2))
        x, y = m + r * np.array([math.cos(a), math.sin(a)])
        if float(np.dot((x, y), t16.STREET_N)) > 128 and ok(x, y, 6.5) and free(x, y, 11):
            pts.append((x, y, float(rng.uniform(7, 12)), False))
            n += 1
            if n >= 95:
                break
    belt = [crown(rng, 2) for _ in range(5)]                 # low wood along the end of the ground: no bare edge against the sky
    for i in range(236):
        a, r = 2 * math.pi * (i + rng.uniform(-.25, .25)) / 236, rng.uniform(325, 339)
        x, y = m + r * np.array([math.cos(a), math.sin(a)])
        if blocks.distance(Point(x, y)) > 3:                        # the street ends in them too
            pts.append((x, y, float(rng.uniform(7.5, 11.5)), None))
    cards = {}
    for x, y, H, low in pts:
        for g in range(1 if low is False else 2):
            u = rng.random()
            sp = "S" if u < (.10 if low is False else .16) else "B" if u < .50 else "L"
            a, b = (x, y) if g == 0 else (x + rng.normal(0, 3.2), y + rng.normal(0, 3.2))
            h = H * (rng.uniform(1.2, 1.5) if low else rng.uniform(1.0, 1.15) if low is False else rng.uniform(1.15, 1.5))
            k = int((math.atan2(b - m[1], a - m[0]) % (2 * math.pi)) // (math.pi / 2))
            cards.setdefault(k, []).append((float(a), float(b), float(zf(np.array([[a, b]]))[0]) - .1, float(h), sp, float(rng.uniform(0, 6.28))))
    for k, L in cards.items():
        trees23.wood(make_mesh, f"ENV_Far_Trees_{k}", L, c)
    for x, y, H, low in pts:
        if low is False:
            continue
        H *= .48 if low else .60
        o = np.array([x, y]) - m
        x, y = m + o * (1 + 5.0 / np.hypot(*o))                    # behind the trunks
        a = math.atan2(y - m[1], x - m[0]) % (2 * math.pi)
        V, F, U = cells_.setdefault(int(a // (math.pi / 4)), ([], [], []))
        P, f = belt[int(rng.integers(5))] if low is None else grove[int(rng.integers(7))]
        w, t = H * (rng.uniform(.75, .95) if low is None else rng.uniform(.75, 1.0)), rng.uniform(0, 6.28)
        z = float(zf(np.array([[x, y]]))[0]) - .15
        Q = np.column_stack([x + (P[:, 0] * math.cos(t) - P[:, 1] * math.sin(t)) * w, y + (P[:, 0] * math.sin(t) + P[:, 1] * math.cos(t)) * w, z + P[:, 2] * H])
        o = len(V)
        V.extend(Q.tolist())
        F.extend(tuple(o + i for i in g) for g in f)
        ang, vv = np.arctan2(Q[:, 1] - y, Q[:, 0] - x) / (2 * math.pi), Q[:, 2] / 6.0
        k = max(2, round(2 * math.pi * w / 6.0))
        s = rng.uniform(0, 1)
        for g in f:
            u = ang[list(g)].copy()
            if np.ptp(u) > .5:
                u[u < 0] += 1
            U.extend((a_ * k + s, b + s) for a_, b in zip(u, vv[list(g)]))
    for k, (V, F, U) in cells_.items():
        upright(make_mesh(f"ENV_Far_Wood_{k}", np.array(V), F, ["leaves"], collection=c, uv=np.array(U), mode="none", smooth_angle=180))
    return len(pts)


def build(make_mesh, put, t16, c):
    """Everything behind the invisible wall except the street itself. Returns the numbers of houses and of far trees."""
    import border26
    n = build_houses(make_mesh, c)
    ground(make_mesh, c, t16.lawn_z, border26.lawn())
    street = [((-38, 138.5), (7, 156)), ((76, 139), (148, 151)), ((6, 174), (76, 186)), ((-70, 143), (-56.5, 205)), ((-150, 146), (-92, 158))]
    B = [Polygon([t16.street_xy(s, d) for s, d in ((a[0], a[1]), (b[0], a[1]), b, (a[0], b[1]))]) for a, b in street]
    blocks = shapely.union_all(B + [Polygon(h[2]) for h in houses()])
    rng = np.random.default_rng(31)
    for i, s in enumerate(np.arange(-104, 105, 13.0)):              # trees between the street and the houses (fk_sajt_18, 20, 26)
        p = t16.street_xy(s + rng.uniform(-3.5, 3.5), rng.uniform(122.5, 130.0))
        put(f"ENV_Street_Tree_{i:02d}", "LBLF"[i % 4], tuple(p), -.5, float(rng.uniform(7.0, 11.0)), float(rng.uniform(0, 6.28)), c, collide=False)
    return n + len(B), wood(make_mesh, c, t16.lawn_z, blocks)


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE.parent / "generator"))
    draw()
    leaves()
