"""QA27: the town round the park as solid houses.

On a screenshot of the game (28.12.2026) the round picture of the town of QA26 was black, and so were the leaves: both used the material kind
"Foliage" of the add-on, which gets about a tenth of the light of an ordinary wall in the shade. So the town is made of plain opaque walls now.

The houses stand where they stand in life. Their outlines are read from the satellite view foto_parka/sputnik/sat_yandex.jpg (1.805 m a pixel, turned
by the direction of the street), the number of floors from the length of the shadows and from fk_sajt_18, 20, 26 and ya_pano_03. The street, the
brick house, and the five-storey houses across the street were found from the photographs in QA23 and fall on their roofs in the satellite view.
Houses further than NEAR are moved towards the park and made smaller by the same factor: from the park they look as big as in life.
The walls are drawn here, no pixel is taken from a photograph or from the satellite view.

    python map/generator16/town27.py        draws textures/qa27_town.jpg again"""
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
# QA29: in life there is the pond, the wood and the railway on these two sides; the owner wants to see the town in every direction, so these are made up.
# floors, direction from the middle of the park in degrees, distance, length m, turn against the line of sight, scale, tone
MADE_UP = [(9, 99, 322, 54, 12, .74, 1), (9, 106, 328, 80, -8, .72, 0), (14, 113, 326, 28, 20, .72, 3), (9, 119, 320, 54, -15, .74, 2), (16, 126, 328, 28, 5, .70, 0), (9, 131, 324, 54, 18, .72, 1),
           (9, -157, 324, 54, -10, .74, 2), (12, -150, 328, 28, 12, .72, 0), (9, -144, 322, 80, 6, .72, 3), (16, -137, 328, 28, -14, .70, 1), (9, -131, 322, 54, 15, .74, 0)]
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
    for fl, a, d, L, turn, k, tone in MADE_UP:
        c, a = m + d * np.array([math.cos(math.radians(a)), math.sin(math.radians(a))]), math.radians(a + 90 + turn)
        u, v = np.array([math.cos(a), math.sin(a)]) * L * k / 2, np.array([-math.sin(a), math.cos(a)]) * 14 * k / 2
        out.append(("p", fl, np.array([c - u - v, c + u - v, c + u + v, c - u + v]), k, tone, "dark", d / k))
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
    return len(HOUSES) + len(MADE_UP)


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


def blocks():
    """Ground plans of all houses."""
    import terrain16 as t16
    street = [((-38, 138.5), (7, 156)), ((76, 139), (148, 151)), ((6, 174), (76, 186)), ((-70, 143), (-56.5, 205)), ((-150, 146), (-92, 158))]
    B = [Polygon([t16.street_xy(s, d) for s, d in ((a[0], a[1]), (b[0], a[1]), b, (a[0], b[1]))]) for a, b in street]
    return shapely.union_all(B + [Polygon(h[2]) for h in houses()])


def build(make_mesh, put, t16, c):
    """Houses, the far ground and the trees between the street and the houses. Returns the number of houses. The far trees: surround28.py."""
    import border26
    n = build_houses(make_mesh, c)
    ground(make_mesh, c, t16.lawn_z, border26.lawn())
    rng = np.random.default_rng(31)
    for i, s in enumerate(np.arange(-104, 105, 13.0)):              # fk_sajt_18, 20, 26
        p = t16.street_xy(s + rng.uniform(-3.5, 3.5), rng.uniform(122.5, 130.0))
        put(f"ENV_Street_Tree_{i:02d}", "tbtF"[i % 4], tuple(p), -.5, float(rng.uniform(8.0, 12.5)), float(rng.uniform(0, 6.28)), c, collide=False)
    return n + 5


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE.parent / "generator"))
    draw()
