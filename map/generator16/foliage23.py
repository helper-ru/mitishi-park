"""QA23: pictures of leafy and needled twigs for the trees of the park -> map/textures/qa23_foliage.png (2048 x 2048, alpha).

Every leaf and needle is modelled (heart-shaped lime, small birch, narrow willow, shrub; spruce and pine needles), hung on forked twigs and
photographed from the front in even light, so leaves lie over each other and shade each other like on a real branch.

    python map/generator16/foliage23.py            all cells, about a minute with four processes
    python map/generator16/foliage23.py --cell lime 0 OUT.png

Layout, cells of 512 px: row 0 lime, row 1 birch, row 2 willow x 2 and shrub x 2, row 3 spruce branch (1024 px, trunk on the left) and pine x 2."""
from __future__ import annotations

import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "textures" / "qa23_foliage.png"
CELL = 512
# kind -> (leaf length m, width, tooth of the outline, colours linear rgb, twigs, leaves per twig, droop, size of the picture m)
KINDS = {
    "lime":   dict(leaf=.082, wide=.80, base=.34, col=[(.060, .135, .022), (.075, .160, .028), (.050, .115, .020), (.105, .190, .040)], twigs=22, per=17, droop=.10, size=.95),
    "birch":  dict(leaf=.056, wide=.72, base=.30, col=[(.085, .165, .030), (.100, .190, .036), (.070, .140, .026), (.135, .220, .050)], twigs=26, per=21, droop=.75, size=.95),
    "willow": dict(leaf=.090, wide=.24, base=.45, col=[(.120, .190, .050), (.100, .165, .045), (.145, .215, .070), (.085, .145, .040)], twigs=24, per=24, droop=.45, size=.95),
    "shrub":  dict(leaf=.060, wide=.66, base=.42, col=[(.060, .125, .024), (.080, .155, .030), (.050, .105, .020), (.110, .180, .040)], twigs=26, per=20, droop=.05, size=.95),
}
GAIN = {"lime": (1.42, 1.40, 1.30), "birch": (1.38, 1.36, 1.25), "willow": (1.42, 1.42, 1.30), "shrub": (1.36, 1.36, 1.28), "spruce": (1.52, 1.52, 1.42), "pine": (1.72, 1.58, 1.35)}   # r, g, b: sunlit colours of the photographs
TINT = [(1.0, 1.0, 1.0), (1.10, 1.05, .92), (.90, .95, .98), (1.03, .97, .86)]     # the four pictures of a kind differ a little: no two trees alike
CELLS = [("lime", i, i, 0, 1) for i in range(4)] + [("birch", i, i, 1, 1) for i in range(4)] + [("willow", 0, 0, 2, 1), ("willow", 1, 1, 2, 1), ("shrub", 0, 2, 2, 1), ("shrub", 1, 3, 2, 1),
         ("spruce", 0, 0, 3, 2), ("pine", 0, 2, 3, 1), ("pine", 1, 3, 3, 1)]           # kind, variant, column, row, width in cells
UV = {}
for _k, _v, _c, _r, _w in CELLS:
    UV.setdefault(_k, []).append((_c / 4 + .002, 1 - (_r + 1) / 4 + .002, (_c + _w) / 4 - .002, 1 - _r / 4 - .002))       # u0, v0, u1, v1


def unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-9)


class Buf:
    def __init__(self):
        self.V, self.F, self.C = [], [], []

    def add(self, v, f, c):
        n = len(self.V)
        self.V += [tuple(p) for p in v]
        self.F += [tuple(i + n for i in q) for q in f]
        self.C += [c] * len(f)

    def rod(self, P, r0, r1, c, sides=5):
        P = np.asarray(P, float)
        T = np.gradient(P, axis=0)
        v, f = [], []
        for i, p in enumerate(P):
            t = unit(T[i])
            a = unit(np.cross(t, [.3, .2, .93]))
            b = np.cross(t, a)
            r = r0 + (r1 - r0) * i / (len(P) - 1)
            v += [p + r * (math.cos(2 * math.pi * k / sides) * a + math.sin(2 * math.pi * k / sides) * b) for k in range(sides)]
        for i in range(len(P) - 1):
            f += [(i * sides + k, i * sides + (k + 1) % sides, (i + 1) * sides + (k + 1) % sides, (i + 1) * sides + k) for k in range(sides)]
        self.add(v, f, c)

    def leaf(self, p, d, n, K, L, c, rng):
        """Blade with a fold along the midrib and a bend towards the tip. p = foot, d = direction, n = upper side."""
        d = unit(d)
        s = unit(np.cross(n, d))
        n = np.cross(d, s)
        w, b = K["wide"] / 2, K["base"]
        t = np.array([0, .10, b, .62, .84, 1.0])
        q = np.array([.25, .72, 1.0, .72, .30, 0]) * w if K["wide"] > .4 else np.array([.1, .55, 1., .85, .5, 0]) * w
        curl, fold = rng.uniform(-.05, .28), rng.uniform(.10, .45)
        mid = [p + d * L * a - n * L * curl * a * a for a in t]
        le = [m + (s * e + n * e * fold) * L for m, e in zip(mid, q)]
        ri = [m + (-s * e + n * e * fold) * L for m, e in zip(mid, q)]
        v = mid + le[:-1] + ri[:-1]
        f = []
        for i in range(4):
            f += [(i, i + 1, 7 + i, 6 + i), (i + 1, i, 11 + i, 12 + i)]
        f += [(4, 5, 10), (5, 4, 15)]
        c2 = tuple(x * .90 for x in c)
        n0 = len(self.F)
        self.add(v, f, c)
        for i in range(1, len(f), 2):                             # one half of the blade a little darker: the midrib reads
            self.C[n0 + i] = c2


def leafy(kind, var):
    K = KINDS[kind]
    rng = np.random.default_rng(230 + 17 * var + 1000 * list(KINDS).index(kind))
    B, S = Buf(), K["size"]
    wood = (.060, .046, .032)
    foot = np.array([0, 0, .05 * S])
    for i in range(K["twigs"]):                                      # twig ends spread evenly over a disc: a round, closed bunch
        a, r = i * 2.39996 + rng.normal(0, .2), .43 * math.sqrt((i + .6) / K["twigs"])
        end = np.array([r * math.sin(a), rng.normal(0, .12), .535 + r * math.cos(a)]) * S
        t = np.linspace(0, 1, 11)[:, None]
        m = (foot + end) / 2 + np.array([end[0] * .15, 0, (.10 + .10 * K["droop"]) * S]) + rng.normal(0, .03, 3) * S
        P = list((1 - t) ** 2 * foot + 2 * t * (1 - t) * m + t * t * end + np.cumsum(rng.normal(0, .003, (11, 3)), axis=0))
        P = np.array(P)
        B.rod(P, .0042, .0011, wood)
        side = 1
        for j in range(K["per"]):
            u = (.24 + .76 * (j + rng.random()) / K["per"]) * 9.99
            k = int(u)
            p = P[k] + (P[k + 1] - P[k]) * (u - k)
            t = unit(P[k + 1] - P[k])
            side = -side
            o = unit(np.cross(t, [0, 1, 0]) * side + rng.normal(0, .35, 3))
            e = unit(t * rng.uniform(.3, .9) + o - np.array([0, 0, .55 + K["droop"] * .4]) * rng.uniform(.2, 1))
            stalk = rng.uniform(.25, .75) * K["leaf"] * (1.6 if rng.random() < .3 else 1)
            q = p + e * stalk
            c0 = q - np.array([0, q[1], .5 * S])
            if np.linalg.norm(c0) > .46 * S - K["leaf"] * .6:            # nothing is cut off by the edge of the picture
                e = unit(e - unit(c0) * 1.6)
                q = p + e * stalk
            B.rod([p, (p + q) / 2 + rng.normal(0, .002, 3), q], .0010, .0008, (.06, .09, .02), 3)
            n = unit(np.array([0, -1.0, .45]) + rng.normal(0, .50, 3))                       # the blades turn to the light and to the viewer
            col = np.array(K["col"][rng.integers(4)]) * rng.uniform(.80, 1.22) * (.72 + .38 * (p[1] < 0) + .15 * p[2] / S)
            B.leaf(q, e + rng.normal(0, .3, 3), n, K, K["leaf"] * rng.uniform(.68, 1.12), tuple(col), rng)
    return B, S, S


def spruce(var):
    """Branch seen from above, 1.0 x 0.5; the trunk is on the left. Young tips lighter."""
    rng = np.random.default_rng(77 + var)
    B = Buf()
    bark, W, H = (.045, .030, .020), 1.0, .5

    def twig(p, d, L, lv):
        d = unit(d)
        q = p + d * L
        q[2] = np.clip(q[2], .018, H - .018)
        q[0] = min(q[0], W - .012)
        P = np.array([p, (p + q) / 2 + rng.normal(0, .004, 3), q])
        B.rod(P, .0035 if lv == 0 else .0018, .0008, bark, 4)
        L = float(np.linalg.norm(q - p))
        d = unit(q - p)
        s = unit(np.cross(d, [0, 1, 0]))
        m = int(L / .0021)
        for i in range(m):
            t = i / m
            a = rng.uniform(0, 2 * math.pi)
            o = s * math.cos(a) + np.array([0, 1, 0]) * math.sin(a)
            r = P[0] + (P[1] - P[0]) * 2 * t if t < .5 else P[1] + (P[2] - P[1]) * (2 * t - 1)
            e = unit(d * .85 + o)
            l = rng.uniform(.012, .019) * (1 - .25 * t)
            w = np.cross(e, [0, 1, 0]) * .0011
            tip = max(0, (t - .55) / .45) * (lv > 0)
            c = np.array([.030, .078, .032]) * (1 - tip) + np.array([.075, .150, .045]) * tip
            c = c * rng.uniform(.7, 1.3) * (1.12 if o[1] < 0 else .80)
            B.add([r - w, r + w, r + e * l + w * .35, r + e * l - w * .35], [(0, 1, 2, 3)], tuple(c))
    o = np.array([.0, 0, H / 2])
    twig(o, np.array([1., 0, 0]), .985, 0)
    x = .02
    while x < .95:
        env = .235 * min(1, (x + .10) / .28) * (1 - max(0, x - .30) / .70 * .80)
        for sg in (-1, 1):
            p = o + np.array([x + rng.uniform(-.006, .006), rng.uniform(-.01, .01), 0])
            a = rng.uniform(.80, 1.10)
            d = np.array([math.cos(a), rng.normal(0, .12), sg * math.sin(a)])
            L = env * rng.uniform(.82, 1.05) / math.sin(a)
            twig(p, d, L, 1)
            for t in np.arange(.22, .95, .19 if L > .14 else .35):              # third order, forward
                for s2 in (-1, 1):
                    b = a * sg + s2 * rng.uniform(.55, .85)
                    twig(p + unit(d) * L * t, np.array([math.cos(b), rng.normal(0, .15), math.sin(b)]), L * (1 - t) * .55 + .018, 2)
        x += .042
    return B, W, H


def pine(var):
    """End of a pine branch: shoots with tufts of long needles."""
    rng = np.random.default_rng(99 + var)
    B, S = Buf(), .95
    foot = np.array([0, 0, .02])
    ends = []
    for i in range(9):
        a = (i + rng.uniform(.25, .75)) / 9 * 2.5 - 1.25
        P, d = [foot], unit(np.array([math.sin(a), rng.normal(0, .3), math.cos(a)]))
        L = rng.uniform(.52, .80) * S
        for j in range(5):
            d = unit(d + rng.normal(0, .08, 3) + np.array([0, 0, .05]))
            P.append(P[-1] + d * L / 5)
        B.rod(P, .007, .003, (.09, .05, .025), 5)
        for j in (2, 3, 4, 5):
            ends.append((np.array(P[j]), unit(P[j] - P[j - 1])))
            for _ in range(2 if j < 5 else 1):
                d2 = unit(d + rng.normal(0, .55, 3))
                q = P[j] + d2 * rng.uniform(.06, .13)
                B.rod([P[j], q], .003, .002, (.10, .06, .03), 4)
                ends.append((q, d2))
    for p, d in ends:
        for i in range(175):
            r = p - d * rng.uniform(-.01, .075)
            e = unit(d * rng.uniform(.25, 1.2) + rng.normal(0, .55, 3))
            l = rng.uniform(.045, .072)
            w = unit(np.cross(e, [0, 1, 0]) + 1e-6) * .0012
            c = np.array([[.042, .098, .040], [.055, .120, .046], [.070, .140, .050]][rng.integers(3)]) * rng.uniform(.7, 1.3) * (1.1 if e[1] < 0 else .75)
            m = r + e * l * .5 - np.array([0, 0, .003])
            B.add([r - w, r + w, m + w, m - w, r + e * l], [(0, 1, 2, 3), (3, 2, 4)], tuple(c))
    V = np.array(B.V)
    V[:, 0] = np.clip(V[:, 0], -.465, .465)
    V[:, 2] = np.clip(V[:, 2], .0, .93)
    B.V = [tuple(v) for v in V]
    return B, S, S


def render(kind, var, path):
    import bpy
    B, W, H = spruce(var) if kind == "spruce" else pine(var) if kind == "pine" else leafy(kind, var)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    me = bpy.data.meshes.new("t")
    me.from_pydata(B.V, [], B.F)
    at = me.attributes.new("c", "FLOAT_COLOR", "FACE")
    at.data.foreach_set("color", np.column_stack([np.clip(np.array(B.C), 0, 1), np.ones(len(B.C))]).astype(np.float32).ravel())
    ob = bpy.data.objects.new("t", me)
    sc = bpy.context.scene
    sc.collection.objects.link(ob)
    m = bpy.data.materials.new("t")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    a, d, t, x, o = [nt.nodes.new(n) for n in ("ShaderNodeAttribute", "ShaderNodeBsdfDiffuse", "ShaderNodeBsdfTranslucent", "ShaderNodeMixShader", "ShaderNodeOutputMaterial")]
    a.attribute_name = "c"
    x.inputs[0].default_value = .35
    nt.links.new(a.outputs["Color"], d.inputs[0])
    nt.links.new(a.outputs["Color"], t.inputs[0])
    nt.links.new(d.outputs[0], x.inputs[1])
    nt.links.new(t.outputs[0], x.inputs[2])
    nt.links.new(x.outputs[0], o.inputs[0])
    me.materials.append(m)
    w = bpy.data.worlds.new("w")
    sc.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = 1.05
    l = bpy.data.lights.new("s", "SUN")
    l.energy, l.angle = 1.6, .5
    lo = bpy.data.objects.new("s", l)
    lo.rotation_euler = (math.radians(48), 0, math.radians(-20))
    sc.collection.objects.link(lo)
    cam = bpy.data.cameras.new("c")
    cam.type, cam.ortho_scale = "ORTHO", max(W, H)
    co = bpy.data.objects.new("c", cam)
    co.location, co.rotation_euler = ((W / 2 if kind == "spruce" else 0), -3, H / 2), (math.pi / 2, 0, 0)
    sc.collection.objects.link(co)
    sc.camera = co
    sc.render.engine = "CYCLES"
    sc.cycles.samples, sc.cycles.use_denoising, sc.cycles.max_bounces = 20, False, 3
    sc.render.threads_mode, sc.render.threads = "FIXED", 1
    sc.render.film_transparent = True
    sc.view_settings.view_transform = "Standard"
    sc.render.image_settings.file_format, sc.render.image_settings.color_mode = "PNG", "RGBA"
    sc.render.resolution_x, sc.render.resolution_y = CELL * (2 if kind == "spruce" else 1) * 2, CELL * 2
    sc.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def main():
    import cv2
    import nature18
    T = Path(tempfile.mkdtemp())
    jobs = [(k, v) for k, v, *_ in CELLS]
    run = []
    while jobs or run:
        while jobs and len(run) < 4:
            k, v = jobs.pop(0)
            run.append(subprocess.Popen([sys.executable, __file__, "--cell", k, str(v), str(T / f"{k}{v}.png")], stdout=subprocess.DEVNULL))
        run[0].wait()
        run = [p for p in run if p.poll() is None]
    im = np.zeros((4 * CELL, 4 * CELL, 4), np.float32)
    for k, v, c, r, w in CELLS:
        a = cv2.imread(str(T / f"{k}{v}.png"), -1).astype(np.float32)
        al = a[..., 3:] / 255
        p = cv2.resize(a[..., :3] * al, (w * CELL, CELL), interpolation=cv2.INTER_AREA)
        al = cv2.resize(al, (w * CELL, CELL), interpolation=cv2.INTER_AREA)
        rgb = np.minimum(p / np.maximum(al, .08)[..., None] * np.array(GAIN[k][::-1]) * np.array(TINT[v % 4 if k in ("lime", "birch") else 0][::-1]), 238)
        al = np.clip(al * (1.7 if k in ("spruce", "pine") else 1.25), 0, 1)                   # thin needles must survive the cut at 0.5
        al[:3], al[-1:], al[:, -3:] = 0, 0, 0
        if k != "spruce":
            al[:, :3] = 0
        print(k, v, "cover", round(float((al > .5).mean()), 2), "colour", (rgb[al > .5].mean(0)[::-1]).round().tolist())
        im[r * CELL:(r + 1) * CELL, c * CELL:(c + w) * CELL] = np.dstack([nature18.bleed(rgb, al), al * 255])
    nature18.OUT = OUT.parent
    nature18.save_rgba(OUT.name, np.clip(im, 0, 255).astype(np.uint8), 32, 3)


if __name__ == "__main__":
    if "--cell" in sys.argv:
        i = sys.argv.index("--cell")
        render(sys.argv[i + 1], int(sys.argv[i + 2]), Path(sys.argv[i + 3]))
    else:
        main()
