"""QA18: trees of the park with full crowns, bushes and the far wood.

The photographs of 2023 (v1_184, v2_123, v2_153, v2_165) show a closed wood with undergrowth round the park, dark limes and white birches on
the lawn, firs down to the ground. Near trees are built from a trunk, limbs and sprays of leaves whose normals point out of the crown, so the
light rolls over them softly. The far wood uses pictures of the same trees on crossed cards (qa18_forest.png, rendered by render_atlas)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "generator"))
from trees import MeshBuf, tapered_tube  # noqa: E402

BASE = {"B": 14.0, "L": 14.0, "S": 8.0, "U": 2.6}                # height of the modelled tree
VARIANTS = {"B": 3, "L": 3, "S": 2, "U": 3}
MATS = {"B": ("bark_birch", "leaves_birch18"), "L": ("bark_lime", "leaves_lime"), "S": ("bark_lime", "spruce18"), "U": ("bark_lime", "leaves_bush")}


class Tree(MeshBuf):
    def __init__(self):
        super().__init__()
        self.N = []                                              # one normal per corner, None = flat

    def tube(self, path, radii, sides, mat=0):
        # bark: 1 texture length per 1.2 m of trunk; one turn of the texture round the stem
        v, f, uv = tapered_tube(path, radii, sides, 1.2)
        r = max(float(np.mean(radii)), 0.02)
        self.add(v, f, [(a, b * max(1.0, round(2 * math.pi * r / 0.8))) for a, b in uv], mat)
        self.N += [None] * sum(len(q) for q in f)

    def spray(self, root, d, up, w, h, soft, uv=((0, 0), (1, 0), (1, 1), (0, 1)), mat=1):
        """Card that grows from root along d; soft = normals of the four corners."""
        d = d / np.linalg.norm(d)
        s = np.cross(d, up)
        s = s / max(np.linalg.norm(s), 1e-6) * w / 2
        self.card([root - s, root + s, root + s + d * h, root - s + d * h], uv, mat, soft)

    def card(self, P, uv, mat, soft):
        """Quad whose front looks the way of the soft normal: seen from behind the normal is turned over and the card goes dark."""
        if np.cross(P[1] - P[0], P[3] - P[0]) @ soft < 0:
            P, uv = P[::-1], tuple(uv)[::-1]
        self.quad(P, uv, mat)
        self.N += [soft] * 4


def unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


def broad(sp, seed):
    """Birch or lime, 14 m."""
    rng = np.random.default_rng(seed)
    H = BASE[sp]
    T, C = Tree(), Tree()
    birch = sp == "B"
    z = np.linspace(-0.25, (0.93 if birch else 0.80) * H, 12)
    bend = np.cumsum(rng.normal(0, 0.055 if birch else 0.075, (12, 2)), axis=0)
    path = np.column_stack([bend - bend[1], z])
    r0 = 0.15 if birch else 0.20
    rad = r0 * (1 - 0.86 * np.clip(z / z[-1], 0, 1) ** 1.15) + 0.012
    rad[0] *= 1.35
    T.tube(path, rad, 9)
    at = lambda t: np.array([np.interp(t, z, path[:, k]) for k in range(3)])
    lo, hi = (0.34, 0.90) if birch else (0.26, 0.78)
    R = 2.1 if birch else 3.0
    ctr = np.array([0, 0, 0.62 * H])
    tips = []
    n = 36 if birch else 28
    for k in range(n):
        f = lo + (hi - lo) * (k + rng.uniform(0, .9)) / n
        p0 = at(f * H)
        a = k * 2.399 + rng.normal(0, .35)
        e = (f - lo) / (hi - lo)
        L = R * (0.55 + 0.75 * math.sin(math.pi * min(1, 0.22 + e * 0.78))) * rng.uniform(.75, 1.1)
        rise = rng.uniform(.5, .9) + .5 * e
        d = unit(np.array([math.cos(a), math.sin(a), rise]))
        P = [p0]
        for j in range(4):
            d = unit(d + np.array([0, 0, (-.20 if birch else -.10) * j]) + rng.normal(0, .10, 3))
            P.append(P[-1] + d * L / 4)
        P = np.array(P)
        rb = max(.02, .32 * np.interp(p0[2], z, rad))
        C.tube(P, np.linspace(rb, .008, 5), 4)
        tips += [(P[j] + (P[j + 1] - P[j]) * rng.random(), unit(P[j + 1] - P[j])) for j in (1, 2, 2, 3, 3, 3)] + [(P[-1], unit(P[-1] - P[-2]))]
    tips += [(at(q * z[-1]), np.array([math.cos(q * 40), math.sin(q * 40), 1.2])) for q in np.linspace(.80, .99, 9)]
    for p, d in tips:                                            # sprays
        out = unit((p - ctr) * np.array([1, 1, .62]) + np.array([0, 0, .5]))
        d = unit(d * .55 + out * .6 + rng.normal(0, .34, 3) + np.array([0, 0, -.42 if birch else -.05]))
        s = rng.uniform(1.0, 1.5) if birch else rng.uniform(1.25, 1.85)
        soft = unit(out + np.array([0, 0, .25]))
        up = unit(rng.normal(0, 1, 3))
        C.spray(p - d * s * .12, d, up, s * 1.05, s, soft)
    return T, C


def fir(seed):
    """Norway spruce, 8 m, branches down to the ground."""
    rng = np.random.default_rng(seed)
    H = BASE["S"]
    T, C = Tree(), Tree()
    z = np.linspace(-0.2, .985 * H, 7)
    T.tube(np.column_stack([z * 0, z * 0, z]), .15 * (1 - .93 * np.clip(z / H, 0, 1)) + .008, 7)
    zz = 0.25
    while zz < .97 * H:
        L = 2.45 * (1 - zz / H) ** .74 * (1 - .22 * math.exp(-zz / .5)) + .16     # broad and full (v1_086, v2_129)
        nb = 12 if L > 1.2 else 8 if L > .5 else 5
        o = rng.uniform(0, 6.28)
        for k in range(nb):
            a = o + 2 * math.pi * k / nb + rng.normal(0, .15)
            r = np.array([math.cos(a), math.sin(a), 0])
            dr = math.radians(rng.uniform(4, 24) - 14 * zz / H)
            d = r * math.cos(dr) - np.array([0, 0, math.sin(dr)])
            l = L * rng.uniform(.70, 1.12)
            soft = unit(r * .8 + np.array([0, 0, .75]))
            p = np.array([0, 0, zz + rng.uniform(-.07, .07)])
            q = unit(np.array([0, 0, 1.0]) + rng.normal(0, .45, 3))
            sd = unit(np.cross(d, q)) * l * .27
            C.card([p - sd, p + d * l - sd, p + d * l + sd, p + sd], ((0, 0), (1, 0), (1, 1), (0, 1)), 1, soft)
            if L > .7:                                           # second card, steeper: thickness of the branch
                w2 = unit(np.array([0, 0, 1.0]) + rng.normal(0, .3, 3)) * l * .24
                C.card([p - w2, p + d * l * .92 - w2, p + d * l * .92 + w2 * .4, p + w2 * .4], ((0, 0), (.95, 0), (.95, 1), (0, 1)), 1, soft)
        zz += max(.15, .25 * (1 - .5 * zz / H))
    for a in (0.0, 1.57):
        r = np.array([math.cos(a), math.sin(a), 0]) * .20
        b, t = np.array([0, 0, .90 * H]), np.array([0, 0, 1.01 * H])
        C.card([b - r, t - r * .3, t + r * .3, b + r], ((.45, 0), (1, 0), (1, 1), (.45, 1)), 1, unit(np.array([r[1], -r[0], 0]) * 2 + np.array([0, 0, 1.0])))
    return T, C


def bush(seed):
    """Shrub with many stems, 2.6 m."""
    rng = np.random.default_rng(seed)
    T, C = Tree(), Tree()
    for k in range(8):
        a, q = k * 2.4 + rng.normal(0, .3), rng.uniform(.25, .75)
        d = unit(np.array([math.cos(a) * q, math.sin(a) * q, 1]))
        L = rng.uniform(1.3, 2.1)
        P = np.array([d * .05, d * L * .5 + rng.normal(0, .05, 3), d * L + rng.normal(0, .08, 3)])
        P[0, 2] = -.1
        T.tube(P, [.028, .018, .007], 4)
        for j in range(7):
            t = rng.uniform(.18, 1)
            p = P[0] + (P[2] - P[0]) * t
            o = unit(p * np.array([1, 1, .5]) + rng.normal(0, .3, 3) + np.array([0, 0, .1]))
            s = rng.uniform(.75, 1.15)
            C.spray(p - o * .1, unit(o + d * .5), unit(rng.normal(0, 1, 3)), s, s, unit(o + np.array([0, 0, .5])))
    return T, C


_cache = {}


def parts(sp, k):
    return fir(700 + k) if sp == "S" else bush(800 + 7 * k) if sp == "U" else broad(sp, (500 if sp == "B" else 600) + 13 * k)


def place(make_mesh, set_sk8, name, sp, xy, z, H, rot, c, collide=True, variant=None, wide=1.0):
    """Pair of objects (trunk, crown) that share the meshes of a variant."""
    import bpy
    k = (variant if variant is not None else int(abs(xy[0] * 7.3 + xy[1] * 3.1))) % VARIANTS[sp]
    out = []
    if (sp, k) not in _cache:
        bark, leaf = MATS[sp]
        me = []
        for part, b in zip(("Trunk", "Crown"), parts(sp, k)):
            ob = make_mesh(f"{name}_{part}", np.array(b.V), b.F, [bark, leaf] if part == "Crown" else [bark], b.M, c, uv=np.array(b.UV),
                           mode="hull" if collide and part == "Trunk" else "none", smooth_angle=60)
            if part == "Crown":
                m = ob.data
                m.shade_smooth()
                cur = [tuple(l.vector) for l in m.corner_normals]
                m.normals_split_custom_set([tuple(n) if n is not None else cur[i] for i, n in enumerate(b.N)])
            me.append(ob.data)
            out.append(ob)
        _cache[sp, k] = me
    else:
        for part, me in zip(("Trunk", "Crown"), _cache[sp, k]):
            ob = bpy.data.objects.new(f"{name}_{part}", me)
            c.objects.link(ob)
            set_sk8(ob, "hull" if collide and part == "Trunk" else "none")
            out.append(ob)
    s = H / BASE[sp]
    for ob in out:
        ob.location = (float(xy[0]), float(xy[1]), float(z))
        ob.rotation_euler = (0, 0, float(rot))
        ob.scale = (s * wide, s * wide, s)
        ob["mt_tree"] = sp
    return out


# ---- pictures of whole trees for the far wood ---------------------------------------------------------------------------------
# column, species, variant, height of the picture in metres, width in metres
CELLS = [(0, "L", 0), (1, "L", 1), (2, "L", 2), (3, "B", 0), (4, "B", 1), (5, "S", 0), (6, "S", 1), (7, "U", 0)]
CW, CH = 256, 512                                                # pixels of one picture; two rows: seen from two sides
SPAN = {"L": 17.2, "B": 14.6, "S": 8.4, "U": 5.4}                # height shown


def render_atlas(threads=4, samples=10):
    """Orthographic pictures of the trees above, in even light."""
    import bpy
    import cv2
    import build_scene16 as b16
    import nature18
    bs = b16.bs
    bs.reset_scene()
    sc = bpy.context.scene
    col = b16.coll("trees")
    sc.render.engine = "CYCLES"
    sc.cycles.samples, sc.cycles.use_denoising = samples, False
    sc.cycles.transparent_max_bounces, sc.cycles.max_bounces, sc.cycles.diffuse_bounces = 32, 2, 1
    sc.render.threads_mode, sc.render.threads = "FIXED", threads
    sc.render.film_transparent = True
    sc.view_settings.view_transform = "Standard"
    w = bpy.data.worlds.new("w")
    sc.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = 0.78
    l = bpy.data.lights.new("s", "SUN")
    l.energy, l.angle = 1.5, .6
    lo = bpy.data.objects.new("s", l)
    lo.rotation_euler = (math.radians(32), 0, math.radians(25))
    sc.collection.objects.link(lo)
    cam = bpy.data.cameras.new("c")
    cam.type = "ORTHO"
    co = bpy.data.objects.new("c", cam)
    sc.collection.objects.link(co)
    sc.camera = co
    sc.render.image_settings.file_format, sc.render.image_settings.color_mode = "PNG", "RGBA"
    sc.render.resolution_x, sc.render.resolution_y = CW * 2, CH * 2
    out = np.zeros((CH * 2, CW * 8, 4), np.uint8)
    tmp = Path(bpy.app.tempdir) / "tree.png"
    for i, sp, k in CELLS:
        for ob in col.objects:                                   # one tree at a time, the side view would see the others
            ob.hide_render = True
        place(b16.make_mesh, b16.set_sk8, f"T{i}", sp, (i * 100.0, 0), 0, BASE[sp], 0, col, False, k)
        for im in bpy.data.images:                               # the scene is not saved: relative paths lead nowhere
            if im.filepath:
                q = nature18.OUT / Path(im.filepath.replace("\\", "/")).name
                if im.filepath != str(q):
                    im.filepath = str(q)
                    im.reload()
        h = SPAN[sp]
        cam.ortho_scale = h
        for r, a in enumerate((0.0, math.pi / 2)):
            co.location = (i * 100 + 60 * math.sin(a), -60 * math.cos(a), h / 2 - .02)
            co.rotation_euler = (math.pi / 2, 0, a)
            sc.render.filepath = str(tmp)
            bpy.ops.render.render(write_still=True)
            im = cv2.imread(str(tmp), -1).astype(np.float32)
            al = im[..., 3:] / 255
            p = cv2.resize(im[..., :3] * al, (CW, CH), interpolation=cv2.INTER_AREA)
            al = cv2.resize(al, (CW, CH), interpolation=cv2.INTER_AREA)
            al2 = np.clip(al * 1.5, 0, 1)                        # the small twigs must survive the cut at 0.5
            al2[:, :3] = al2[:, -3:] = al2[:3] = 0
            c = nature18.bleed(p / np.maximum(al, .1)[..., None], al2)
            c = 255 * np.clip(c / 255, 0, 1) ** .85 * 1.08       # the game lights the picture again
            out[r * CH:(r + 1) * CH, i * CW:(i + 1) * CW] = np.dstack([np.clip(c, 0, 255), al2 * 255])
        print(sp, k, "alpha", round(float((al2 > .5).mean()), 2), flush=True)
    out[..., :3] = cv2.GaussianBlur(out[..., :3], (0, 0), .7)      # the grain of the render; the file is half the size without it
    nature18.save_rgba("qa18_forest.png", out, 48, 3)


def wood(make_mesh, name, L, c, mat="forest"):
    """Far trees on two crossed cards each. L: (x, y, z, height, species, turn). One mesh."""
    V, F, uv, N = [], [], [], []
    cells = {}
    for i, sp, k in CELLS:
        cells.setdefault(sp, []).append(i)
    for q, (x, y, z, H, sp, rot) in enumerate(L):
        i = cells[sp][int(abs(x * 5.1 + y * 3.7)) % len(cells[sp])]
        h = H * SPAN[sp] / BASE[sp]
        w = h * CW / CH
        flip = q % 2
        for r in (0, 1):
            a = rot + r * math.pi / 2
            d = np.array([math.cos(a), math.sin(a), 0])
            u0, u1 = i / 8 + .002, (i + 1) / 8 - .002
            u0, u1 = (u1, u0) if flip else (u0, u1)
            v0, v1 = (.5 if r == 0 else 0.) + .003, (1. if r == 0 else .5) - .003
            for sg in (1, -1):                                    # a card for each side: a normal turned over would make the back black
                out = np.array([d[1], -d[0], 0]) * sg
                p = np.array([x, y, z - .02]) + out * .04
                e = d * w / 2
                P = [p - e, p + e, p + e + [0, 0, h], p - e + [0, 0, h]]
                U = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
                S = [-1, 1, 1, -1]
                if sg < 0:
                    P, U, S = P[::-1], U[::-1], S[::-1]
                n = len(V)
                V += P
                F.append((n, n + 1, n + 2, n + 3))
                uv += U
                N += [tuple(unit(np.array([0, 0, .9]) + out * .55 + d * q_ * .5)) for q_ in S]
    ob = make_mesh(name, np.array(V), F, [mat], collection=c, uv=np.array(uv), mode="none")
    ob.data.shade_smooth()
    ob.data.normals_split_custom_set(N)
    return ob
