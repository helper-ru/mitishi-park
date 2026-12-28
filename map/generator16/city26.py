"""QA26: picture of the town on the horizon (wish of the owner of 28.12.2026: behind the trees a town, not a wall of trees).

The houses are modelled here after the kinds that stand round the park (ya_pano_02 and 03, fk_sajt_18, 20, 26): brick nine-storey houses of two
sections, long five-storey ones, panel houses of 9 and 17 floors, new towers, the striped chimneys of the heating plant. Their places on the horizon
are free, only the brick house to the north-east stands in its true direction. The view round the middle of the map is drawn on four strips of 90
degrees, one under the other: textures/qa26_city.png, 4096 x 2048, transparent sky. No pixel comes from a photograph.

    python map/generator16/city26.py            draws the picture again (4 cores: about 4 minutes)
    python map/generator16/city26.py --tile 0   one strip only, into --tmp"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "generator"))
TEX = HERE.parent / "textures"
W, H = 4096, 512                                                 # one strip
LAT = (-1.5, 12.5)                                                # degrees over the horizon shown by a strip
EYE = 2.5                                                         # the picture is drawn from this height over the lawn, m
MID = [90.0 * k + 45.0 for k in range(4)]                         # direction of the middle of each strip, from +X to the left
HAZE = (0.70, 0.79, 0.90)


# ---- facades, 12 pixels per metre --------------------------------------------------------------------------------------------
def facade(kind, seed):
    """Picture of a wall and its size in metres."""
    from surround23 import Wall
    r, S = np.random.default_rng(seed), 12
    fh = 2.8
    if kind in ("p9", "p17"):                                     # panel house: seams, loggias in columns, a coloured stripe
        n = 9 if kind == "p9" else 17
        w, h = (26.4, 28.2) if n == 9 else (28.8, 51.0)
        base, band = [((222, 224, 222), (120, 156, 190)), ((226, 214, 190), (196, 122, 78)), ((214, 220, 212), (110, 150, 120)), ((232, 226, 210), (92, 120, 168))][seed % 4]
        f = Wall(w, h, S, base, r, 0)
        cols = (3.6, 16.4) if n == 9 else (3.2, 11.2, 21.0)
        for x in cols:
            f.rect(x - .5, 2.0, x + 5.4, h - 1.0, band, .38)
        for i in range(n):
            y = 1.7 + i * fh
            f.rect(0, y - .12, w, y - .04, (0, 0, 0), .14)
            for x in np.arange(0, w, 3.2 if n == 9 else 3.6):
                f.rect(x, y, x + .07, y + fh, (0, 0, 0), .10)
            for x in cols:
                if i:
                    f.loggia(x, y + .12, 4.9, 2.45)
            for x in np.arange(.75, w - 1.6, 3.2 if n == 9 else 3.6):
                if all(x + 1.7 < c or x > c + 5.0 for c in cols):
                    f.window(x, y + .75, 1.65, 1.5)
        f.rect(0, h - .7, w, h, tuple(.72 * np.array(base)))
    elif kind == "t":                                             # new tower: wide panes, dark ribbons, two colours
        w, h, fh = 27.0, 78.0, 3.0
        base, second = [((238, 238, 234), (96, 102, 110)), ((236, 226, 206), (176, 104, 72)), ((206, 212, 218), (62, 92, 128)), ((240, 238, 232), (190, 150, 96))][seed % 4]
        f = Wall(w, h, S, base, r, 0)
        for x0, x1 in ((0, 4.2), (11.6, 15.4), (22.8, 27.0)):
            f.rect(x0, 0, x1, h, second, .92)
        for i in range(25):
            y = 2.2 + i * fh
            f.rect(0, y - .10, w, y - .02, (0, 0, 0), .10)
            for x, d in ((.9, 2.4), (4.9, 2.6), (8.2, 2.8), (12.2, 2.4), (16.1, 2.8), (19.6, 2.6), (23.7, 2.4)):
                if x in (8.2, 16.1):
                    f.rect(x - .15, y + .1, x + d + .15, y + 2.6, (70, 78, 88), .9)
                f.window(x, y + .45, d, 1.95, 2, (226, 228, 230) if x not in (.9, 12.2, 23.7) else (70, 74, 80), False)
        f.rect(0, h - 1.2, w, h, second)
    else:
        raise KeyError(kind)
    f.dirt(.6)
    return np.clip(f.done(), 0, 255).astype(np.uint8), w, h


# ---- the town ----------------------------------------------------------------------------------------------------------------
def plan():
    """[kind, direction, distance, length, turn, colour]: kinds b9 brick, h5 five floors, p9, p17 panel, t tower, c chimney."""
    r = np.random.default_rng(2606)
    L = [("b9", 28, 160, 45, 8, 0), ("b9", 50, 225, 67, -14, 1)]
    taken = {0: [(19, 37), (41, 59)], 1: [], 2: []}

    def fits(band, a, half):
        if any(abs((a - (p + q) / 2 + 180) % 360 - 180) < half + (q - p) / 2 for p, q in taken[band]):
            return False
        taken[band].append((a - half, a + half))
        return True
    for band, N, dist, pad in ((0, 24, (165, 245), 2.4), (1, 30, (285, 420), .8), (2, 36, (440, 760), .3)):
        for _ in range(900):
            if N == 0:
                break
            a, d = float(r.uniform(0, 360)), float(r.uniform(*dist))
            if band == 0:
                k = str(r.choice(["h5", "b9", "p9"], p=[.44, .22, .34]))
                n = {"h5": r.integers(2, 4) * 31.0, "b9": r.integers(2, 5) * 22.5, "p9": r.integers(2, 5) * 26.4}[k]
            elif band == 1:
                k = str(r.choice(["p17", "p9", "b9", "t"], p=[.46, .22, .14, .18]))
                n = {"p17": r.integers(1, 4) * 28.8, "p9": r.integers(3, 6) * 26.4, "b9": r.integers(3, 5) * 22.5, "t": 27.0}[k]
            else:
                k = str(r.choice(["t", "p17"], p=[.62, .38]))
                n = {"t": 27.0, "p17": r.integers(1, 5) * 28.8}[k]
            turn = float(r.choice([0, 0, 90, 35, -28, 14]))
            d = max(d, 162 + n / 2 * abs(math.sin(math.radians(turn))))          # no house on the street
            half = math.degrees(math.atan2(abs(n * math.cos(math.radians(turn))) / 2 + 8, d)) + pad
            if fits(band, a, half):
                L.append((k, a, d, n, turn, int(r.integers(4))))
                N -= 1
    return L + [("c", 118.0, 860, 0, 0, 0), ("c", 121.5, 880, 0, 0, 0), ("c", 251.0, 930, 0, 0, 0)]


def scene():
    import bpy
    from PIL import Image
    from surround23 import H5, H9
    from trees23 import CELLS, CH, CW, SPAN
    sc = bpy.context.scene
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob)

    def mat(name, img=None, col=(1, 1, 1), flat=False, gain=1.0, alpha=False):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        N = lambda t: nt.nodes.new(t)
        out, mix, em, cam = N("ShaderNodeOutputMaterial"), N("ShaderNodeMixShader"), N("ShaderNodeEmission"), N("ShaderNodeCameraData")
        dif = N("ShaderNodeEmission" if flat else "ShaderNodeBsdfDiffuse")                # flat: the pictures of the trees have their light already
        em.inputs[0].default_value = (*[c ** 2.2 for c in HAZE], 1)
        k = N("ShaderNodeMath")
        k.operation = "MULTIPLY"
        k.inputs[1].default_value = -1 / 1400.0
        e = N("ShaderNodeMath")
        e.operation = "EXPONENT"
        nt.links.new(cam.outputs["View Distance"], k.inputs[0])
        nt.links.new(k.outputs[0], e.inputs[0])
        nt.links.new(e.outputs[0], mix.inputs[0])
        nt.links.new(em.outputs[0], mix.inputs[1])
        nt.links.new(dif.outputs[0], mix.inputs[2])
        dif.inputs[0].default_value = (*[c ** 2.2 for c in col], 1)
        last = mix
        if img is not None:
            t = N("ShaderNodeTexImage")
            t.image = img
            c = t.outputs[0]
            g = N("ShaderNodeVectorMath")
            g.operation = "MULTIPLY"
            g.inputs[1].default_value = tuple(gain * x ** 2.2 for x in col)
            nt.links.new(c, g.inputs[0])
            nt.links.new(g.outputs[0], dif.inputs[0])
            if alpha:
                tr, am = N("ShaderNodeBsdfTransparent"), N("ShaderNodeMixShader")
                nt.links.new(t.outputs[1], am.inputs[0])
                nt.links.new(tr.outputs[0], am.inputs[1])
                nt.links.new(mix.outputs[0], am.inputs[2])
                last = am
        nt.links.new(last.outputs[0], out.inputs[0])
        return m

    def image(name, a):
        im = bpy.data.images.new(name, a.shape[1], a.shape[0])
        q = np.ones((*a.shape[:2], 4), np.float32)
        q[..., :3] = a[::-1] / 255.0
        im.pixels.foreach_set(q.ravel())
        im.pack()
        return im

    def calm(f, k):
        """Picture with less colour: far houses are pale."""
        a = np.asarray(Image.open(f).convert("RGB")).astype(float)
        return image(f.stem, a.mean(2, keepdims=True) * (1 - k) + a * k)

    def mesh(name, V, F, UV, mats, M=None):
        me = bpy.data.meshes.new(name)
        me.from_pydata([tuple(map(float, v)) for v in V], [], F)
        for m in mats:
            me.materials.append(m)
        if M is not None:
            me.polygons.foreach_set("material_index", M)
        me.uv_layers.new().data.foreach_set("uv", np.array(UV, np.float32).ravel())
        ob = bpy.data.objects.new(name, me)
        sc.collection.objects.link(ob)
        return ob

    old = {"b9": ("qa23_house9.jpg", 2 * H9["w"], H9["h"], 2 * H9["w"] / (2 * H9["w"] + H9["side"])), "h5": ("qa23_house5.jpg", H5["w"], H5["h"], 1.0)}
    walls = {}

    def wall(kind, tone):
        if (kind, tone) not in walls:
            if kind in old:
                f, w, h, u = old[kind]
                tint = [(1.0, .97, .94), (.92, .84, .78), (1.0, 1.0, .96), (.98, .92, .84)][tone] if kind == "h5" else [(1, 1, 1), (.93, .90, .88), (1, .95, .88), (.88, .84, .82)][tone]
                walls[kind, tone] = (mat(f"{kind}{tone}", calm(TEX / f, .62 if kind == "b9" else .55), tint, gain=1.12), w, h, u)
            else:
                a, w, h = facade(kind, tone)
                walls[kind, tone] = (mat(f"{kind}{tone}", image(f"{kind}{tone}", a), gain=1.05), w, h, 1.0)
        return walls[kind, tone]
    roof, plain = mat("roof", None, (.42, .43, .45)), mat("plain", None, (.74, .72, .69))
    red, white = mat("red", None, (.74, .22, .18)), mat("white", None, (.90, .90, .88))
    for i, (kind, a, d, L, turn, tone) in enumerate(plan()):
        ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a))
        x, y = d * ca, d * sa
        if kind == "c":
            V, F, M, n, R0, R1, h = [], [], [], 20, 4.6, 2.9, 118.0
            for j in range(13):
                z, r = h * j / 12, R0 + (R1 - R0) * j / 12
                V += [(x + r * math.cos(t), y + r * math.sin(t), z) for t in np.arange(n) * 2 * math.pi / n]
            for j in range(12):
                F += [(j * n + k, j * n + (k + 1) % n, (j + 1) * n + (k + 1) % n, (j + 1) * n + k) for k in range(n)]
                M += [1 if j >= 6 and j % 2 else 0] * n
            mesh(f"C{i}", V, F, [(0, 0)] * sum(map(len, F)), [white, red], M)
            continue
        m, w, h, u = wall(kind, tone)
        dep = {"b9": 14.0, "h5": 12.5, "p9": 13.0, "p17": 15.0, "t": 23.0}[kind]
        if kind == "t":
            h *= [1.0, .88, .80, .94][int(a) % 4] if d > 430 else .72
        t = math.radians(a + 90 + turn)                          # turn 0: the long wall looks at the park
        e, n_ = np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)])
        c = np.array([x, y])
        P = [c - e * L / 2 - n_ * dep / 2, c + e * L / 2 - n_ * dep / 2, c + e * L / 2 + n_ * dep / 2, c - e * L / 2 + n_ * dep / 2]
        V, F, UV, M = [], [], [], []
        vtop = 1.0 if kind != "t" else h / 78.0
        for q, (p, s) in enumerate(((0, 1), (1, 2), (2, 3), (3, 0))):
            l = float(np.linalg.norm(P[s] - P[p]))
            parts = max(1, int(round(l / w)))                    # sections side by side
            for g in range(parts):
                A, B = P[p] + (P[s] - P[p]) * g / parts, P[p] + (P[s] - P[p]) * (g + 1) / parts
                o = len(V)
                V += [(*A, 0), (*B, 0), (*B, h), (*A, h)]
                F.append((o, o + 1, o + 2, o + 3))
                if q % 2 and kind != "t":                          # end wall: a part of the picture with few windows
                    u0, u1 = (.0, .13) if kind == "b9" else (.86, .995)
                    if kind == "h5":
                        u0, u1 = .02, .30
                else:
                    u0, u1 = 0.0, u * min(1.0, l / parts / w)
                UV += [(u0, 1 - vtop), (u1, 1 - vtop), (u1, 1), (u0, 1)]
                M.append(0)
        o = len(V)
        V += [(*p, h - .3) for p in P]
        F.append((o, o + 1, o + 2, o + 3))
        UV += [(0, 0)] * 4
        M.append(1)
        for g in np.arange(-L / 2 + w / 2 if L > w else 0, L / 2, w):      # lift houses on the roof
            q = c + e * g
            bx = [q + e * sx * (3.0 if kind != "t" else 6.0) + n_ * sy * 2.6 for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            z1 = h + (2.4 if kind != "t" else 4.2)
            o = len(V)
            V += [(*p, h - .4) for p in bx] + [(*p, z1) for p in bx]
            for f in ((0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)):
                F.append(tuple(o + k for k in f))
                UV += [(0, 0)] * 4
                M.append(2)
        mesh(f"H{i}", V, F, UV, [m, roof, plain], M)
    # crowns at the foot of the houses: the pictures of the trees of the park
    fo = bpy.data.images.load(str(TEX / "qa23_forest.png"))
    greens = [mat(f"tree{k}", fo, c, True, g, True) for k, (c, g) in enumerate((((1.0, .98, .94), 1.45), ((.98, 1.0, .88), 1.65), ((1.0, .96, .82), 1.70)))]
    r = np.random.default_rng(77)
    cells = {}
    for i, sp, _ in CELLS:
        cells.setdefault(sp, []).append(i)
    V, F, UV, M = [], [], [], []

    def tree(a, d, hgt, sp):
        x, y = d * math.cos(a), d * math.sin(a)
        i = cells[sp][int(r.integers(len(cells[sp])))]
        h = hgt * SPAN[sp] / {"L": 14.0, "B": 14.0, "S": 8.0, "U": 2.6}[sp]
        e = np.array([-math.sin(a), math.cos(a)]) * h * CW / CH / 2
        o, k = len(V), int(r.integers(2))
        V.extend([(x + e[0], y + e[1], -.05), (x - e[0], y - e[1], -.05), (x - e[0], y - e[1], h), (x + e[0], y + e[1], h)])      # seen from the middle the left end comes first
        F.append((o, o + 1, o + 2, o + 3))
        u0, u1 = (i + .02) / 8, (i + .98) / 8
        if r.random() < .5:
            u0, u1 = u1, u0
        UV.extend([(u0, k / 2 + .003), (u1, k / 2 + .003), (u1, k / 2 + .497), (u0, k / 2 + .497)])
        M.append(int(r.integers(3)))
    wave = lambda a: .5 + .28 * math.sin(3 * a + 1.0) + .22 * math.sin(7 * a + 2.2)      # where the crowns stand close and where they leave the houses open
    for d0, d1, n, big, lim in ((138, 158, 230, (5.0, 8.0), .55), (170, 215, 320, (6.5, 10.5), .70), (250, 280, 420, (9.0, 13.0), 1.1), (425, 440, 420, (11.0, 16.0), 1.1)):
        for _ in range(n):
            a = float(r.uniform(0, 2 * math.pi))
            if r.random() < wave(a) * lim + .12:
                sp = str(r.choice(["L", "B", "S"], p=[.52, .30, .18]))
                tree(a, float(r.uniform(d0, d1)), float(r.uniform(*big)) * (.8 if sp == "S" else 1), sp)
    for _ in range(70):                                            # a few shrubs between the houses, no row of them (wish of the owner of 28.12.2026)
        tree(float(r.uniform(0, 2 * math.pi)), float(r.uniform(150, 240)), float(r.uniform(1.6, 3.0)), "U")
    mesh("Trees", V, F, UV, greens, M)
    # the street in front of the houses: road, light kerb, parked cars, lamps
    n = 180
    for nm, r0, r1, z, col in (("Road", 134.0, 142.5, .02, (.50, .51, .53)), ("Kerb0", 133.2, 134.0, .10, (.74, .74, .72)), ("Kerb1", 142.5, 145.5, .10, (.70, .69, .67))):
        P = [(q * math.cos(t), q * math.sin(t), z) for q in (r0, r1) for t in np.arange(n) * 2 * math.pi / n]
        mesh(nm, P, [(k, n + k, n + (k + 1) % n, (k + 1) % n) for k in range(n)], [(0, 0)] * 4 * n, [mat(nm, None, col)])
    paints = [mat(f"car{k}", None, c) for k, c in enumerate(((.90, .90, .90), (.72, .74, .76), (.16, .17, .19), (.46, .48, .51), (.62, .12, .12), (.14, .24, .44), (.80, .76, .68)))]
    dark = [mat("glass", None, (.20, .24, .28)), mat("tyre", None, (.10, .10, .11)), mat("lamp", None, (.34, .35, .37))]
    V, F, M = [], [], []

    def block(a, d, L, D, z0, z1, m, top=1.0):
        """Box across the line of sight, its upper side shorter by top."""
        e, n_ = np.array([-math.sin(a), math.cos(a)]), np.array([math.cos(a), math.sin(a)])
        o = len(V)
        for z, k in ((z0, 1.0), (z1, top)):
            V.extend([(*(n_ * d + e * sx * L / 2 * k + n_ * sy * D / 2 * k), z) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        F.extend([tuple(o + q for q in f) for f in ((0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7))])
        M.extend([m] * 5)
    a = 0.0
    while a < 2 * math.pi - .05:
        a += float(r.choice([5.6, 6.2, 9.0, 24.0], p=[.45, .25, .18, .12])) / 141.0
        k, van = int(r.choice(7, p=[.25, .2, .17, .15, .08, .08, .07])), r.random() < .10
        block(a, 141.3, 4.4, 1.8, .32, .92 if not van else 1.95, k, .98)
        if not van:
            block(a + .10 / 141, 141.3, 2.7, 1.6, .92, 1.46, 7, .74)
        for w in (-1.35, 1.35):
            block(a + w / 141.3, 140.6, .62, .3, .02, .62, 8, .7)
    for q in range(60):
        t = 2 * math.pi * (q + .3) / 60
        block(t, 143.6, .16, .16, 0, 8.6, 9), block(t, 142.6, .30, 2.2, 8.5, 8.7, 9)
    mesh("Cars", V, F, [(0, 0)] * (4 * len(F)), paints + dark, M)
    n = 96
    mesh("Lawn", [(0, 0, 0)] + [(1500 * math.cos(t), 1500 * math.sin(t), 0) for t in np.arange(n) * 2 * math.pi / n], [(0, 1 + k, 1 + (k + 1) % n) for k in range(n)],
         [(0, 0)] * (3 * n), [mat("lawn", None, (.37, .41, .24))])
    # light: high sun and a bright sky, so that no house turns its dark side to the park
    w = bpy.data.worlds.new("sky")
    sc.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (.86, .93, 1.0, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = 1.25
    l = bpy.data.lights.new("sun", "SUN")
    l.energy, l.angle, l.color = 2.0, math.radians(3), (1, .95, .86)
    ob = bpy.data.objects.new("sun", l)
    ob.rotation_euler = (math.radians(38), 0, math.radians(125))
    sc.collection.objects.link(ob)
    cam = bpy.data.cameras.new("c")
    cam.type, cam.panorama_type = "PANO", "EQUIRECTANGULAR"
    cam.latitude_min, cam.latitude_max = (math.radians(v) for v in LAT)
    cam.longitude_min, cam.longitude_max = math.radians(-45), math.radians(45)
    cam.clip_end = 3000
    co = bpy.data.objects.new("c", cam)
    co.location = (0, 0, EYE)
    sc.collection.objects.link(co)
    sc.camera = co
    return sc, co


def draw(tiles, tmp, samples, scale=1.0):
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc, co = scene()
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples, sc.cycles.use_denoising = samples, True
    sc.cycles.max_bounces, sc.cycles.diffuse_bounces, sc.cycles.transparent_max_bounces = 2, 1, 64
    sc.render.film_transparent = True
    sc.view_settings.view_transform = "Standard"
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = int(W * scale), int(H * scale), 100
    sc.render.image_settings.file_format, sc.render.image_settings.color_mode = "PNG", "RGBA"
    for k in tiles:
        co.rotation_euler = (math.pi / 2, 0, math.radians(MID[k] - 90))
        sc.render.filepath = str(Path(tmp) / f"city_{k}.png")
        bpy.ops.render.render(write_still=True)
        print("strip", k, flush=True)


def pack(tmp):
    """The four strips in one picture; next to an edge the clear sky takes the colour of the house, so no light seam shows in the game."""
    from PIL import Image
    from scipy import ndimage
    out = np.zeros((4 * H, W, 4), np.uint8)
    for k in range(4):
        a = np.asarray(Image.open(Path(tmp) / f"city_{k}.png").convert("RGBA")).copy()
        full = a[..., 3] > 250
        d, ix = ndimage.distance_transform_edt(~full, return_indices=True)
        rgb = a[..., :3][tuple(ix)]
        rgb[d > 24] = tuple(int(255 * c) for c in HAZE)
        a[..., :3] = np.where(full[..., None], a[..., :3], rgb)
        a[..., 3] = np.where(a[..., 3] > 118, 255, 0)
        a[:3, :, 3] = 0
        out[k * H:(k + 1) * H] = a
    out[..., :3] = (out[..., :3].astype(int) + 1) // 3 * 3                 # a third of the steps: not visible, packs much better
    Image.fromarray(out).save(TEX / "qa26_city.png", optimize=True)
    print("qa26_city.png", (TEX / "qa26_city.png").stat().st_size // 1000, "kB")


if __name__ == "__main__":
    import tempfile
    a = sys.argv[1:]
    opt = lambda n, d: a[a.index(n) + 1] if n in a else d
    tmp = opt("--tmp", tempfile.gettempdir())
    tiles = [int(opt("--tile", -1))] if "--tile" in a else range(4)
    if "--pack" not in a:
        draw(tiles, tmp, int(opt("--samples", 16)), float(opt("--scale", 1)))
    if "--tile" not in a:
        pack(tmp)
