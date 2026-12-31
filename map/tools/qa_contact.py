"""Is the visible surface where the collision is? (QA30, after the owner saw the rails through the board)

    python map/tools/qa_contact.py [map/Mytishchi_QA30.blend]      -> map/qa/QA30_contact.json

Every upward facing visible face inside the park is sampled; a ray down from 0.6 m above it finds the highest collision. Reported are the
places where the visible thing stands out of the collision (a board would sink into it) and where the collision hangs above it. Grind curves
count with the prism that ReSkate Studio builds under them: 8 sides, one corner on the curve (the same rule as in its add-on)."""
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[2]
SKIP = ("ENV_", "SCALE_", "Bounds", "Tree", "Grass", "Joints", "Lawn", "Lamp", "Sign", "Paths", "F1_Fence", "F1D_Fence", "F2_Fence", "F3_Fence", "G4_", "H2_", "H3_",
        "H4_", "H5_Canopy", "H5_Bin")        # nobody rides on trees, fences, the hoop, the canopy and the bins
BOX = (-3.4, -12.0, 49.0, 37.0)
LOW, HIGH = 0.006, 0.030                          # m; tolerated height of the visible thing over the collision, and of the collision over it


def prism(P, r, sides=8):
    """Collision under a grind curve."""
    P = np.asarray(P, float)
    d = np.diff(P, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    a, b = np.vstack([d[:1], d]), np.vstack([d, d[-1:]])
    t = a + b
    t /= np.linalg.norm(t, axis=1)[:, None]
    up = np.array([0, 0, 1.0]) - t * t[:, 2:]
    up /= np.linalg.norm(up, axis=1)[:, None]
    side = np.cross(t, up)
    k = 2 * np.pi * np.arange(sides) / sides
    R = (up[:, None] * np.cos(k)[None, :, None] + side[:, None] * np.sin(k)[None, :, None]) * r
    V = (P - up * r)[:, None] + R
    n = len(P)
    F = [(i * sides + j, i * sides + (j + 1) % sides, (i + 1) * sides + (j + 1) % sides, (i + 1) * sides + j) for i in range(n - 1) for j in range(sides)]
    return V.reshape(-1, 3), F


def main(blend):
    bpy.ops.wm.open_mainfile(filepath=str(blend), use_scripts=False)
    V, F = [], []
    base = 0
    vis = []
    for o in bpy.data.objects:
        if o.name.startswith(("ENV_", "SCALE_")):
            continue
        mode = o.get("mt_collision", "none")
        M = np.array(o.matrix_world)
        if o.type == "CURVE" and mode == "grind":
            r = float(o.bl_system_properties_get()["sk8_grind_curve"]["radius"])
            for sp in o.data.splines:
                P = np.array([p.co[:3] for p in sp.points]) @ M[:3, :3].T + M[:3, 3]
                u = np.diff(P, axis=0)
                u /= np.linalg.norm(u, axis=1)[:, None]
                cut = [0, *(np.nonzero(np.einsum("ij,ij->i", u[:-1], u[1:]) < np.cos(np.radians(75)))[0] + 1), len(P) - 1]      # the exporter starts a new prism there
                for i0, i1 in zip(cut[:-1], cut[1:]):
                    v, f = prism(P[i0:i1 + 1], r)
                    V.append(v)
                    F += [tuple(base + i for i in q) for q in f]
                    base += len(v)
        elif o.type == "MESH" and len(o.data.polygons):
            me = o.data
            v = np.empty(len(me.vertices) * 3)
            me.vertices.foreach_get("co", v)
            v = v.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
            if mode != "none":
                V.append(v)
                F += [tuple(base + i for i in p.vertices) for p in me.polygons]
                base += len(v)
            mats = [m.name if m else "" for m in me.materials]
            if mats and all(m == "invisible" for m in mats) or o.name.startswith(SKIP):
                continue
            me.calc_loop_triangles()
            t = np.array([l.vertices[:] for l in me.loop_triangles])
            p = v[t]
            n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
            ar = np.linalg.norm(n, axis=1)
            ok = (ar > 1e-7) & (n[:, 2] / np.maximum(ar, 1e-12) > .55)
            c = p.mean(axis=1)
            ok &= (c[:, 0] > BOX[0]) & (c[:, 1] > BOX[1]) & (c[:, 0] < BOX[2]) & (c[:, 1] < BOX[3])
            if ok.any():
                p, ar = p[ok], ar[ok]
                if len(p) > 2500:                                    # enough samples of the big surfaces
                    k = np.random.default_rng(1).permutation(len(p))[:2500]
                    p, ar = p[k], ar[k]
                w = np.array([[1 / 3, 1 / 3, 1 / 3], [.8, .1, .1], [.1, .8, .1], [.1, .1, .8]])
                vis.append((o.name, np.einsum("kj,ijl->ikl", w, p).reshape(-1, 3)))
    tree = BVHTree.FromPolygons([Vector(q) for q in np.vstack(V)], F)
    rep = {}
    for name, P in vis:
        up, down, where = [], [], []
        for q in P:
            hit = tree.ray_cast(Vector((q[0], q[1], q[2] + .6)), Vector((0, 0, -1)), 1.6)
            d = q[2] - hit[0].z if hit[0] is not None else 1.0
            up.append(d)
        up = np.array(up)
        i = int(np.argmax(up))
        rep[name] = {"samples": len(up), "stands_out_max": round(float(up.max()), 4), "share_out": round(float((up > LOW).mean()), 3), "at": np.round(P[i], 2).tolist(),
                     "collision_above_max": round(float(-up.min()), 4)}
    bad = {k: v for k, v in rep.items() if v["stands_out_max"] > LOW and v["share_out"] > .01}
    rails = {k: v for k, v in rep.items() if k.endswith("_Grind")}
    tag = next((p for p in Path(blend).stem.split("_") if p.startswith("QA")), "QA30")
    (ROOT / "map" / "qa" / f"{tag}_contact.json").write_text(json.dumps({"tolerance_m": LOW, "pipes": rails, "stands_out": bad, "objects_checked": len(rep)}, indent=1, ensure_ascii=False), encoding="utf-8")
    for k, v in rails.items():
        print("pipe", k, v["stands_out_max"], "above", v["collision_above_max"])
    for k, v in sorted(bad.items(), key=lambda q: -q[1]["stands_out_max"]):
        print("OUT ", k, v)
    print(len(rep), "objects,", len(bad), "stand out of the collision")


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("-")]
    main(Path(a[0]).resolve() if a else ROOT / "map" / "Mytishchi_QA30.blend")
