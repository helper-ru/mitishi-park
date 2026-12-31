"""Ride checks of the QA16 scene (geometry only, not a game test), frame W = metres, origin F1.

    python map/tools/qa16_routes.py [map/Mytishchi_QA30.blend]   -> map/qa/QA30_routes.json, QA30_routes.png

Same method as qa_routes.py (5 cm samples, steps refined to 1 mm, obstacles 0.05-1.6 m over the surface) on routes in
the measured layout; plus grind lines against their pipes, headroom over them, and the spawn points.
"""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from qa_routes import bvh_of, densify, mode_of  # noqa: E402

circle = [(30.34 + 3.4 * math.cos(a), 16.44 + 3.4 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 73)]
# name: (polyline, intended steps (x, y, tolerance), text)
ROUTES = {
    "Q1_from_deck_D": ([(2.5, 32.5), (9.5, 32.5), (16.0, 32.0)], [], "с деки D через короткий коупинг Q1 на флэт"),
    "A_rollin": ([(5.0, 27.0), (8.6, 27.0), (15.0, 27.0)], [], "разгонка A с деки"),
    "spine": ([(15.0, 23.6), (26.0, 23.6)], [], "переезд через спайн S1-S2"),
    "funbox_Q2_B": ([(14.5, 19.6), (22.8, 11.4)], [], "Q2, стол, B"),
    "ridge_volcano": ([(23.5, 18.1), (25.5, 17.88), (28.05, 17.35), (30.34, 16.44), (35.5, 16.4)], [], "по гребню на вулкан"),
    "volcano_over": ([(30.34, 21.5), (30.34, 11.0)], [], "поперёк вулкана"),
    "volcano_around": (circle, [], "объезд вулкана, радиус 3,4 м"),
    "L_radius": ([(42.0, 20.5), (39.2, 20.5), (33.0, 20.5)], [], "с площадки через верх L в чашу"),
    "L_top_drop": ([(39.2, 23.5), (39.27, 9.5)], [(39.27, 11.78, 0.15)], "по верху L со снижением и дропом"),
    "eurogap_centre": ([(43.5, 23.5), (43.5, 9.5)], [(43.5, 15.19, 0.15), (43.5, 17.42, 0.15)], "центральный вылет гэпа"),
    "eurogap_west": ([(41.2, 23.5), (41.2, 9.5)], [], "объезд гэпа со стороны L"),
    "eurogap_east": ([(45.9, 23.5), (45.9, 9.5)], [], "объезд гэпа со стороны E1"),
    "plaza_C1": ([(41.0, 26.0), (45.92, 32.45)], [], "угловой радиус C1 до площадки под оградой F3"),
    "plaza_from_flat": ([(24.0, 31.7), (44.0, 31.7)], [], "с флэта на площадку"),
    "Q3": ([(31.0, 13.0), (31.0, 1.3)], [], "радиус Q3 с дна до проезда под оградой"),
    "shelf_Q3": ([(19.9, 8.8), (22.6, 4.5), (24.6, 2.4), (28.0, 2.3), (30.5, 3.6), (33.5, 2.4), (46.5, 1.6)], [],
                 "проезд по верху Q3 вдоль F1"),
    "Q4_quarter": ([(33.0, -5.2), (33.0, -0.1)], [], "нижний квотер Q4"),
    "N4_bank": ([(38.0, -8.0), (46.6, -8.0)], [], "бэнк N4 до верхней площадки"),
    "street_R4_R5": ([(22.5, -7.7), (38.0, -7.7)], [], "между R4 и R5"),
    "street_M6_planter": ([(7.0, -11.6), (22.0, -11.6)], [], "между M6 и клумбой"),
    "street_to_court": ([(12.0, -3.4), (2.0, -2.5), (-3.0, 4.0), (0.0, 12.0)], [], "с улицы на корт"),
    "court_K": ([(-9.0, 21.5), (-9.0, 13.5), (-8.4, 8.5), (-6.4, 4.0), (-5.0, 0.0), (-3.2, -4.8)], [], "мимо K2 и K1 к велопарковке"),
    "court_K3": ([(10.5, -9.2), (5.4, -9.4), (4.0, -6.8), (6.0, -4.4), (11.5, -4.4)], [], "объезд K3 у нижнего края корта"),
    "court_K4": ([(15.5, -4.0), (9.0, -4.2), (6.2, -2.0), (8.0, 1.5), (11.5, 5.0)], [], "объезд K4 на углу корта"),
    "north_R1_M2": ([(12.0, 31.5), (28.0, 31.5)], [], "между M2 и R1"),
    "street_to_path": ([(42.0, 6.0), (49.5, 6.0)], [], "с бетона на дорожку"),
}


def main(blend):
    tag = next((p for p in Path(blend).stem.split("_") if p.startswith("QA")), "QA30")
    bpy.ops.wm.open_mainfile(filepath=str(blend), use_scripts=False)
    objs = list(bpy.context.scene.objects)
    coll = [o for o in objs if o.type == "MESH" and not o.hide_render and mode_of(o) != "none"]
    ground = [o for o in coll if o.name.endswith("_Ground")]
    others = [o for o in coll if not o.name.endswith("_Ground") and not o.name.startswith("Bounds")]
    tg, to = bvh_of(ground), bvh_of(others)
    owner = {o.name: bvh_of([o]) for o in others}
    dn, up = Vector((0, 0, -1)), Vector((0, 0, 1))

    def zg(x, y):
        h = tg.ray_cast(Vector((x, y, 20)), dn)
        return h[0].z if h[0] is not None else float("nan")

    def who(p, L):
        best = ("?", 9)
        for n, t in owner.items():
            h = t.ray_cast(p, up, L)
            if h[0] is not None and h[3] < best[1]:
                best = (n, h[3])
        return best[0]

    rep, prof, bad = {"routes": {}, "grinds": {}, "spawns": {}}, {}, 0
    for name, (pl, steps, text) in ROUTES.items():
        P = densify(pl, 0.05)
        z = np.array([zg(*p) for p in P])
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        un = []
        for i in np.nonzero(np.abs(np.diff(z)) > 0.03)[0]:
            f = np.linspace(0, 1, 51)[:, None]
            zf = np.array([zg(*q) for q in P[i] + (P[i + 1] - P[i]) * f])
            j = float(np.nanmax(np.abs(np.diff(zf))))
            q = (P[i] + P[i + 1]) / 2
            if j > 0.015 and not any(math.hypot(q[0] - a, q[1] - b) <= t for a, b, t in steps):
                un.append([round(float(q[0]), 2), round(float(q[1]), 2), round(j, 3)])
        hits = {}
        for p, zz in zip(P[::3], z[::3]):
            if np.isfinite(zz):
                h = to.ray_cast(Vector((*p, zz + 0.05)), up, 1.55)
                if h[0] is not None:
                    hits.setdefault(who(Vector((*p, zz + 0.05)), 1.55), [round(float(p[0]), 2), round(float(p[1]), 2)])
        # kinks of the smooth surface: change of slope between neighbouring 5 cm samples
        g = np.degrees(np.arctan2(np.diff(z), np.diff(s)))
        ok = not un and not hits and bool(np.isfinite(z).all())
        bad += not ok
        rep["routes"][name] = {"text": text, "ok": ok, "length_m": round(float(s[-1]), 2), "z": [round(float(np.nanmin(z)), 3), round(float(np.nanmax(z)), 3)],
                               "max_slope_deg": round(float(np.nanmax(np.abs(g))), 1), "steps": un[:8], "obstacles": hits}
        prof[name] = (s, z)
        print("OK " if ok else "CHK", name, "slope", rep["routes"][name]["max_slope_deg"], "steps", un[:3], "obst", hits)
    for o in objs:
        if not o.name.startswith("Line_"):
            continue
        pipe = bpy.data.objects.get(o.name[5:])
        L = np.array([(o.matrix_world @ Vector(p.co[:3]))[:] for sp in o.data.splines for p in sp.points])
        D = densify(L, 0.1)
        t = bvh_of([pipe])
        gap = max(t.find_nearest(Vector(p))[3] for p in D)
        over = np.array([p[2] - zg(p[0], p[1]) for p in D])
        head = {}
        for p in D:
            h = to.ray_cast(Vector((p[0], p[1], p[2] + 0.12)), up, 1.4)
            if h[0] is not None:
                head[who(Vector((p[0], p[1], p[2] + 0.12)), 1.4)] = [round(float(v), 2) for v in p[:2]]
        rep["grinds"][o.name] = {"length_m": round(float(np.linalg.norm(np.diff(L, axis=0), axis=1).sum()), 2), "line_to_pipe_surface_max": round(float(gap), 4),     # QA30: the line lies on top of the pipe
                                 "line_above_ground": [round(float(np.nanmin(over)), 3), round(float(np.nanmax(over)), 3)], "over_it": head}
        bad += gap > 0.008                                       # some mm in the sharp bends at the feet of the rails
        print("grind" if gap <= 0.008 else "CHK grind", o.name, rep["grinds"][o.name])
    for o in objs:
        if o.name == "spawn" or o.name.startswith("TravelPoint"):
            x, y, z0 = o.matrix_world.translation
            free = [to.ray_cast(Vector((x, y, z0 + 0.9)), Vector((math.cos(a), math.sin(a), 0)), 6)[3] or 6 for a in np.linspace(0, 6.28, 24, endpoint=False)]
            top = to.ray_cast(Vector((x, y, z0 + 0.1)), up, 3)[0]
            rep["spawns"][o.name] = {"xy": [round(x, 2), round(y, 2)], "above_ground": round(z0 - zg(x, y), 3), "free_radius_m": round(min(free), 2), "roof": top is not None}
            print(o.name, rep["spawns"][o.name])
    rep["not_ok"] = bad
    out = ROOT / "map" / "qa"
    (out / f"{tag}_routes.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        n = (len(prof) + 2) // 3
        fig, ax = plt.subplots(n, 3, figsize=(15, 1.9 * n))
        for a, (k, (s, z)) in zip(ax.ravel(), prof.items()):
            a.plot(s, z, "k-", lw=1)
            a.set_title(k, fontsize=8)
            a.set_aspect("equal", "datalim")
            a.grid(lw=0.3)
        fig.tight_layout()
        fig.savefig(out / f"{tag}_routes.png", dpi=70)
    except ImportError:
        pass


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if x.endswith(".blend")]
    main(Path(a[0]).resolve() if a else ROOT / "map" / "Mytishchi_QA30.blend")
