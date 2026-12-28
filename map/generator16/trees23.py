"""QA23: trees of the park, built from trunk, limbs and bunches of leaves (pictures of modelled twigs, foliage23.py).

What stands where is read off the photographs: tall limes with dark trunks, birches with hanging ends, spruces down to the ground, three
pines by the path to the pond, multi-stem willows. Each bunch is two crossed cards; one of them always looks out of the crown, and the
normals follow the crown and the bunch, so light rolls over the tree in soft clumps. The far wood uses pictures of the same trees on
crossed cards (qa23_forest.png) and a closed strip of them on the horizon (qa23_treeline.png), both drawn by render_atlas."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "generator"))
from trees import MeshBuf, tapered_tube  # noqa: E402
from foliage23 import UV  # noqa: E402

BASE = {"B": 14.0, "L": 14.0, "S": 8.0, "P": 9.0, "U": 2.6, "W": 9.5, "O": 7.0, "F": 8.0}     # height of the modelled tree; W = fountain willow, O = round one, F = fir of the edge of the map
VARIANTS = {"B": 3, "L": 4, "S": 2, "P": 2, "U": 3, "W": 2, "O": 1, "F": 3}
MATS = {k: (b, "foliage") for k, b in {"B": "bark_birch", "L": "bark_lime", "S": "bark_lime", "P": "bark_pine", "U": "bark_lime", "W": "bark_willow", "O": "bark_willow", "F": "bark_lime"}.items()}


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


def bunch(C, rng, p, d, out, s, kind, ctr, squash=.7, cards=2, pick=None):
    """Leaves at p: cards whose foot is at p and which grow along d; the first looks along out, the others stand across it."""
    d = unit(d)
    n = unit(out + rng.normal(0, .38, 3))
    n = unit(n - (n @ d) * d)
    mid = p + d * s * .42
    for k in range(cards):
        a = k * math.pi / cards + rng.normal(0, .25) * (k > 0)
        m = n * math.cos(a) + np.cross(d, n) * math.sin(a)
        r = unit(np.cross(m, d))
        u0, v0, u1, v1 = UV[kind][pick[rng.integers(len(pick))] if pick else rng.integers(len(UV[kind]))]
        if rng.random() < .5:
            u0, u1 = u1, u0
        f = p - d * s * .10
        P = [f - r * s / 2, f + r * s / 2, f + r * s / 2 + d * s, f - r * s / 2 + d * s]
        N = [unit(unit((q - ctr) * [1, 1, squash]) + .55 * unit(q - mid) + np.array([0, 0, .38])) for q in P]
        uv = ((u0, v0), (u1, v0), (u1, v1), (u0, v1))
        if np.cross(P[1] - P[0], P[3] - P[0]) @ (N[0] + N[1] + N[2] + N[3]) < 0:
            P, uv, N = P[::-1], uv[::-1], N[::-1]
        C.quad(P, uv, 1)
        C.N += N


def in_front(b, N):
    """No normal may look through its own leaf: turned up to the plane of the card where it does."""
    N, V, o = np.array(N, float), np.array(b.V, float), 0
    for f in b.F:
        k = len(f)
        for t in ([(0, 1, 2), (0, 2, 3), (1, 2, 3), (0, 1, 3)] if k == 4 else [(0, 1, 2)]):
            n = unit(np.cross(V[f[t[1]]] - V[f[t[0]]], V[f[t[2]]] - V[f[t[0]]]))
            for j in t:
                e = N[o + j] @ n
                if e < .10:
                    N[o + j] = unit(N[o + j] + n * (.12 - e))
        o += k
    N = np.round(N * 10) / 10
    return [tuple(q) for q in N / np.linalg.norm(N, axis=1)[:, None]]


def egg(rng, n, z0, z1, R, low=.42, hollow=.45, lumps=1.0, peak=.72):
    """n points in a crown between z0 and z1, widest at the share low of its height, few in the middle. Even on a spiral, not in heaps."""
    out = []
    for k in range(n):
        f = (k + .5) / n
        f = .04 + .96 * (f + rng.uniform(-.4, .4) / n)
        w = math.sin(math.pi * min(1, f / low) / 2) ** .8 if f < low else math.cos(math.pi / 2 * (f - low) / (1 - low) * .96) ** peak
        a = k * 2.39996 + rng.normal(0, .3)
        r = R * w * (hollow + (1 - hollow) * rng.random() ** .45) * (1 + lumps * (.13 * math.sin(3 * a + 5 * f) + .08 * math.sin(7 * f * 6.28 + a)))
        out.append(np.array([r * math.cos(a), r * math.sin(a), z0 + (z1 - z0) * f]))
    return out


def stem(T, rng, H, top, r0, sway, sides=9, n=12, foot=1.45):
    z = np.concatenate([[-.25, .02, .25], np.linspace(.9, top * H, n - 3)])
    bend = np.cumsum(rng.normal(0, sway, (n, 2)) * np.clip(z, 0, 1)[:, None], axis=0)
    path = np.column_stack([bend, z])
    rad = r0 * (1 - .88 * np.clip(z / z[-1], 0, 1) ** 1.1) + .012
    rad[:3] *= foot, foot * .92, 1.14
    T.tube(path, rad, sides)
    return (lambda t: np.array([np.interp(t, z, path[:, k]) for k in range(3)])), (lambda t: float(np.interp(t, z, rad)))


def limb(C, rng, a, b, r, sag=.0, sides=4, n=3):
    t = np.linspace(0, 1, n + 1)[:, None]
    m = (a + b) / 2 + np.array([0, 0, -.10 - sag]) * np.linalg.norm(b - a) + rng.normal(0, .05, 3) * np.linalg.norm(b - a)
    C.tube((1 - t) ** 2 * a + 2 * t * (1 - t) * m + t * t * b, np.linspace(r, .007, n + 1), sides)


def broad(sp, seed):
    """Lime (dark, closed crown on a clean trunk) or birch (white, narrower, hanging ends), 14 m."""
    rng = np.random.default_rng(seed)
    H, T, C = BASE[sp], Tree(), Tree()
    birch = sp == "B"
    at, rad = stem(T, rng, H, .95 if birch else .86, .145 if birch else .19, .05 if birch else .07)
    z0, z1, R = (.27 * H, .985 * H, 2.15) if birch else (.21 * H, .97 * H, 2.95)
    R *= rng.uniform(.92, 1.10)
    ctr = np.array([0, 0, z0 + (z1 - z0) * .45])
    pts = egg(rng, 165 if birch else 185, z0, z1, R, .40 if birch else rng.uniform(.44, .58), lumps=1.0 if birch else 1.35, peak=.62 if birch else .46)
    pick = [k0 := seed % 4, k0, (k0 + 1) % 4]           # each tree has its own tint of leaves
    for k, q in enumerate(pts):
        q = q + at(min(q[2], H * .9)) * [1, 1, 0]
        if k % (4 if birch else 4) == 0:
            h = max(q[2] - np.hypot(q[0], q[1]) * (1.25 if birch else .8) - .2, .16 * H)
            a = at(h)
            limb(C, rng, a, q, max(.016, rad(h) * .34), -.10 if birch else 0)
        out = unit((q - ctr) * [1, 1, .8] + rng.normal(0, .15, 3))
        if birch and rng.random() < .62:                          # hanging ends
            d = np.array([0, 0, -1.]) + out * .35 + rng.normal(0, .18, 3)
            s = rng.uniform(1.05, 1.45)
        else:
            d = np.array([0, 0, .75]) + out * .55 + rng.normal(0, .38, 3)
            s = rng.uniform(1.0, 1.35) if birch else rng.uniform(1.25, 1.75)
        bunch(C, rng, q - unit(d) * s * .35, d, out, s, "birch" if birch else "lime", ctr, pick=pick)
    return T, C


def fir(seed, light=False):
    """Norway spruce, 8 m, branches down to the ground. A branch is a card folded along its middle, it sinks and lifts again at the end.
    light: a third of the triangles, for the rows at the edge of the map (QA24): fewer, wider branches without the bend."""
    rng = np.random.default_rng(seed)
    H, T, C = BASE["S"], Tree(), Tree()
    z = np.linspace(-.2, .985 * H, 7)
    T.tube(np.column_stack([z * 0, z * 0, z]), .14 * (1 - .93 * np.clip(z / H, 0, 1)) + .008, 5 if light else 7)
    u0, v0, u1, v1 = UV["spruce"][0]
    vm, up = (v0 + v1) / 2, np.array([0, 0, 1.0])
    zz, o = .22, 0.
    while zz < .965 * H:
        f = zz / H
        L = 2.05 * (1 - f) ** .82 * (1 - .20 * math.exp(-zz / .45)) + .20
        nb = 12 if L > 1.5 else 11 if L > 1.0 else 8 if L > .5 else 5
        if light:
            nb = 10 if L > 1.5 else 8 if L > .8 else 6
        o += 2.4
        for k in range(nb):
            a = o + 2 * math.pi * k / nb + rng.normal(0, .16)
            r, side = np.array([math.cos(a), math.sin(a), 0]), np.array([-math.sin(a), math.cos(a), 0])
            l = L * rng.uniform(.74, 1.16)
            sink = rng.uniform(.18, .42) - .50 * f                # low branches hang, those at the top rise
            p0 = np.array([0, 0, zz + rng.uniform(-.09, .09)])
            p1 = p0 + r * l * .56 - up * l * .56 * sink
            p2 = p1 + r * l * .44 - up * l * .44 * (sink - .30)
            w, lay = l * (.40 if light else .32), rng.uniform(.45, .95)               # half width; the twigs hang from the middle
            tilt = rng.normal(0, .20)
            for sg in (-1, 1):
                e = (side * sg * math.cos(lay) - up * math.sin(lay) + up * sg * tilt * .4) * w
                rows = [(p0, p0 + e * .8, 0), (p2, p2 + e * .9, 1)] if light else [(p0, p0 + e * .8, 0), (p1, p1 + e, .56), (p2, p2 + e * .75, 1)]
                for (m0, e0, t0), (m1, e1, t1) in zip(rows, rows[1:]):
                    P = [m0, m1, e1, e0]
                    vv = v0 if sg > 0 else v1
                    q = [(u0 + (u1 - u0) * t0, vm), (u0 + (u1 - u0) * t1, vm), (u0 + (u1 - u0) * t1, vv), (u0 + (u1 - u0) * t0, vv)]
                    N = [unit(r * (.55 + .5 * t_) + up * .85 + side * sg * h) for t_, h in ((t0, 0), (t1, 0), (t1, .45), (t0, .45))]
                    if np.cross(P[1] - P[0], P[3] - P[0]) @ up < 0:
                        P, q, N = P[::-1], q[::-1], N[::-1]
                    C.quad(P, q, 1)
                    C.N += N
        if L > .55:                                               # hanging twigs near the trunk, they close the tree
            for k in range(4 if light else 6):
                a = o + (1.571 if light else 1.047) * k + rng.normal(0, .2)
                r, side = np.array([math.cos(a), math.sin(a), 0]), np.array([-math.sin(a), math.cos(a), 0])
                m, h = np.array([0, 0, zz + .10]) + r * L * rng.uniform(.30, .52), .50 + .10 * L
                w = side * (.34 + .16 * L) + r * rng.normal(0, .15)
                C.card([m - w, m + w, m + w - up * h - r * .06, m - w - up * h - r * .06],
                       ((.02, v0 + .05), (.42, v0 + .05), (.42, vm), (.02, vm)) if k % 2 else ((.42, vm), (.02, vm), (.02, v1 - .05), (.42, v1 - .05)), 1, unit(r + up * .45))
        zz += max(.15, .270 * (1 - .52 * f)) * (1.32 if light else 1)
    for a in (0., 1.05, 2.1):                                     # leader
        r = np.array([math.cos(a), math.sin(a), 0]) * .17
        b, t = np.array([0, 0, .90 * H]), np.array([0, 0, 1.015 * H])
        n = unit(np.array([r[1], -r[0], 0]) * 3 + up * .6)
        C.card([b - r, b + r, t + r * .2, t - r * .2], ((.55 * u1, v0), (.55 * u1, v1), (u1, v1), (u1, v0)), 1, n)
    return T, C


def pine(seed):
    """Young Scots pine, 9 m: whorls of rising branches, tufts of long needles (fk_sajt_28, fk_sajt_05)."""
    rng = np.random.default_rng(seed)
    H, T, C = BASE["P"], Tree(), Tree()
    at, rad = stem(T, rng, H, .96, .15, .035)
    ctr = np.array([0, 0, .50 * H])
    f = .15
    while f < .97:
        L = 2.55 * math.sin(math.pi * min(1, .30 + .74 * f)) ** .8 * (1 - .45 * max(0, f - .6) / .4) + .15
        for k in range(6 if f < .8 else 5):
            a = 2 * math.pi * k / 6 + f * 40 + rng.normal(0, .22)
            r = np.array([math.cos(a), math.sin(a), 0])
            l = L * rng.uniform(.72, 1.10)
            p0 = at(f * H)
            p1 = p0 + r * l + np.array([0, 0, l * rng.uniform(.10, .38)])
            limb(C, rng, p0, p1, .028 * (1.2 - f) + .008, .04)
            for t in ((.36, .58, .80, 1.0) if l > 1.2 else (.5, 1.0) if l > .6 else (1.0,)):
                q = p0 + (p1 - p0) * t + rng.normal(0, .10, 3)
                out = unit((q - ctr) * [1, 1, .7])
                bunch(C, rng, q - r * .28, r * .75 + np.array([0, 0, .65]) + rng.normal(0, .3, 3), out, rng.uniform(.72, .98), "pine", ctr)
        f += .072
    bunch(C, rng, at(.93 * H), np.array([0, 0, 1.]), np.array([1., 0, 0]), .95, "pine", ctr, cards=3)
    return T, C


def willow(kind, seed):
    """W: seven to nine stems that lean apart from one stool, leaves in the upper two thirds (v2_168, fk_sajt_16). O: closed ball down to the
    lawn (ya_pano_02)."""
    rng = np.random.default_rng(seed)
    H, T, C = BASE[kind], Tree(), Tree()
    ball = kind == "O"
    m = 11 if ball else 8
    ctr = np.array([0, 0, (.42 if ball else .60) * H])
    for k in range(m):
        a = 2 * math.pi * k / m + rng.normal(0, .2)
        r = np.array([math.cos(a), math.sin(a), 0])
        lean = rng.uniform(.10, .62) if ball else rng.uniform(.12, .34)
        h = H * rng.uniform(.80, .95) * (1 - (.45 * lean if ball else 0))
        z = np.linspace(0, 1, 9)
        P = np.array([r * (.14 + .06 * rng.random()) + r * lean * h * (q ** 1.25) + np.array([0, 0, -.12 + h * q]) for q in z]) + np.cumsum(rng.normal(0, .035, (9, 3)) * [1, 1, 0], axis=0)
        T.tube(P, np.linspace(rng.uniform(.055, .10), .014, 9), 7)
        if ball:
            continue
        for j in range(19):                                       # bunches along the stem, more to the top
            t = .28 + .72 * ((j + rng.random()) / 19) ** .85
            p = np.array([np.interp(t, z, P[:, i]) for i in range(3)])
            side = unit(rng.normal(0, 1, 3) * [1, 1, .25] + r * .35)
            q = p + side * rng.uniform(.25, 1.45) * (1.2 - .5 * t)
            if j % 3 == 0 or np.linalg.norm(q - p) > .75:
                limb(C, rng, p, q, .016, 0, 3, 2)
            out = unit((q - ctr) * [1, 1, .6])
            d = np.array([0, 0, .9]) + out * .4 + rng.normal(0, .35, 3) if rng.random() < .6 else np.array([0, 0, -.9]) + out * .5 + rng.normal(0, .25, 3)
            s = rng.uniform(.95, 1.35)
            bunch(C, rng, q - unit(d) * s * .3, d, out, s, "willow", ctr)
    if ball:
        for q in egg(rng, 270, .04 * H, .97 * H, 3.7, .40, .74, .35):
            out = unit((q - ctr) * [1, 1, .9] + rng.normal(0, .12, 3))
            d = out * .6 + np.array([0, 0, .6]) + rng.normal(0, .4, 3)
            s = rng.uniform(1.1, 1.5)
            bunch(C, rng, q - unit(d) * s * .35, d, out, s, "willow", ctr)
    return T, C


def bush(seed):
    """Shrub with many stems, 2.6 m."""
    rng = np.random.default_rng(seed)
    T, C = Tree(), Tree()
    ctr = np.array([0, 0, .9])
    for k in range(7):
        a, q = k * 2.4 + rng.normal(0, .3), rng.uniform(.2, .7)
        d = unit(np.array([math.cos(a) * q, math.sin(a) * q, 1]))
        L = rng.uniform(1.3, 2.0)
        P = np.array([d * .05, d * L * .5 + rng.normal(0, .05, 3), d * L + rng.normal(0, .08, 3)])
        P[0, 2] = -.1
        T.tube(P, [.026, .017, .007], 4)
    for q in egg(rng, 34, .18, 2.35, 1.25, .38, .5):
        out = unit((q - ctr) * [1, 1, .8] + rng.normal(0, .15, 3))
        d = out * .5 + np.array([0, 0, .7]) + rng.normal(0, .35, 3)
        s = rng.uniform(.85, 1.2)
        bunch(C, rng, q - unit(d) * s * .35, d, out, s, "shrub", ctr)
    return T, C


_cache = {}


def parts(sp, k):
    if sp in "WO":
        return willow(sp, 900 + 5 * k)
    return fir(700 + k) if sp == "S" else fir(720 + k, True) if sp == "F" else pine(750 + k) if sp == "P" else bush(800 + 7 * k) if sp == "U" else broad(sp, (500 if sp == "B" else 600) + 13 * k)


def place(make_mesh, set_sk8, name, sp, xy, z, H, rot, c, collide=True, variant=None, wide=1.0):
    """Pair of objects (trunk, crown) that share the meshes of a variant."""
    import bpy
    k = (variant if variant is not None else int(abs(xy[0] * 7.3 + xy[1] * 3.1))) % VARIANTS[sp]
    out = []
    if (sp, k) not in _cache:
        bark, leaf = MATS[sp]
        me = []
        for part, b in zip(("Trunk", "Crown"), parts(sp, k)):
            b.V = np.round(np.array(b.V, float) * 512) / 512              # steps of 2 mm: round numbers pack well, the file is a third smaller
            ob = make_mesh(f"{name}_{part}", b.V, b.F, [bark, leaf] if part == "Crown" else [bark], b.M, c, uv=np.round(np.array(b.UV) * 2048) / 2048,
                           mode="hull" if collide and part == "Trunk" else "none", smooth_angle=60)
            if part == "Crown":
                m = ob.data
                m.shade_smooth()
                cur = [tuple(l.vector) for l in m.corner_normals]
                m.normals_split_custom_set(in_front(b, [n if n is not None else cur[i] for i, n in enumerate(b.N)]))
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
SPAN = {"L": 18.0, "B": 14.8, "S": 10.6, "U": 7.4}                # height shown


ATLAS = "qa23_forest.png"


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
    nature18.save_rgba(ATLAS, out, 28, 3)
    if ATLAS == "qa23_forest.png":                                # the closed edge of a wood is only used by --env full
        treeline(out)


def treeline(atlas, name="qa23_treeline.png"):
    """Closed edge of a wood, seamless, 150 x 18.75 m: three rows of the trees above, undergrowth at their feet."""
    import cv2
    import nature18
    W, H, S = 2048, 256, 2048 / 150.0
    rng = np.random.default_rng(23)
    im, al = np.zeros((H, W, 3), np.float32), np.zeros((H, W), np.float32)
    cols = {}
    for i, sp, k in CELLS:
        cols.setdefault(sp, []).append(i)

    def put(sp, x, h, gain, haze):
        i = cols[sp][rng.integers(len(cols[sp]))]
        r = int(rng.integers(2))
        a = atlas[r * CH:(r + 1) * CH, i * CW:(i + 1) * CW].astype(np.float32)
        q = h * SPAN[sp] / BASE[sp] * S
        a = cv2.resize(a, (max(4, int(q / 2)), max(8, int(q))), interpolation=cv2.INTER_AREA)
        a = a[:, ::-1] if rng.random() < .5 else a
        a = a[max(0, a.shape[0] - H):]
        hh, ww = a.shape[:2]
        X = (int(x * S) + np.arange(ww)) % W
        m = a[..., 3:] / 255
        c = a[..., :3] * gain * (1 - haze) + np.array([176, 170, 160]) * haze
        im[H - hh:, X] = im[H - hh:, X] * (1 - m) + c * m
        al[H - hh:, X] = np.maximum(al[H - hh:, X], m[..., 0])
    for row, (step, lo, hi, gain, haze) in enumerate(((2.6, 13.5, 17.5, .80, .16), (3.1, 12, 16.5, .90, .08), (4.4, 10, 15.5, 1.0, .03))):
        for x in np.arange(0, 150, step):
            u = rng.random()
            sp = "S" if u < (.24, .28, .34)[row] else "B" if u < .52 else "L"
            put(sp, x + rng.uniform(-1, 1), rng.uniform(lo, hi) * (.82 if sp == "S" else 1), gain * rng.uniform(.92, 1.08), haze)
        for x in np.arange(0, 150, 1.5):
            put("U", x + rng.uniform(-.8, .8), rng.uniform(2.4, 4.6) * (1.5 if row == 0 else 1), gain * .92, haze)
    al[-int(2.2 * S):] = np.maximum(al[-int(2.2 * S):], 1.0)      # nothing shines through at the feet
    dark = np.array([38, 58, 48], np.float32)
    im = np.where(al[..., None] > .05, im / np.maximum(al, .05)[..., None], dark)
    base = np.repeat(dark[None, None], W, 1).repeat(H, 0)
    k = np.clip((np.arange(H) - (H - 2.4 * S)) / (1.0 * S), 0, 1)[:, None, None]
    hole = (cv2.GaussianBlur(al, (0, 0), 1) < .4)[..., None]
    im = np.where(hole & (k > 0), base, im)
    al[:2] = 0
    nature18.save_rgba(name, np.dstack([np.clip(nature18.bleed(im, al), 0, 255), al * 255]).astype(np.uint8), 28, 3)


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
            a = math.atan2(y - 10, x - 15) + math.pi / 4 + .32 * math.sin(rot * 5) + r * math.pi / 2             # seen from the park never edge-on
            d = np.array([math.cos(a), math.sin(a), 0])
            u0, u1 = i / 8 + .002, (i + 1) / 8 - .002
            u0, u1 = (u1, u0) if flip else (u0, u1)
            v0, v1 = (.5 if r == 0 else 0.) + .003, (1. if r == 0 else .5) - .003
            for sg in (1, -1):                                    # a card for each side: a normal turned over would make the back black
                out = np.array([d[1], -d[0], 0]) * sg
                p = np.array([x, y, z - .02]) + out * .012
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
    ob = make_mesh(name, np.round(np.array(V) * 256) / 256, F, [mat], collection=c, uv=np.array(uv), mode="none")
    ob.data.shade_smooth()
    ob.data.normals_split_custom_set(N)
    return ob


if __name__ == "__main__":
    render_atlas()
