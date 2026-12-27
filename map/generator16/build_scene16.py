"""Build map/Mytishchi_QA22.blend: the Mytishchi skatepark measured from the real photographs.

    python map/generator16/build_scene16.py [--out map/Mytishchi_QA22.blend] [--paint 2026|2023] [--wall 2023|2026] [--env park|full]          (bpy 5.x module)
    blender --background --factory-startup --python map/generator16/build_scene16.py -- [--out ...]

Shapes come from measure.json (lines traced on ten aerial photos, see README.md in this folder), the state of the
paint and the murals from the later video frames. Low-level mesh helpers are shared with map/generator.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import shapely
import shapely.affinity

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "map" / "generator")]

import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402
import shapely  # noqa: E402
from shapely.geometry import LineString, Point, Polygon  # noqa: E402

import build_scene as bs  # noqa: E402
import terrain16 as t16  # noqa: E402
import mural22_q3  # noqa: E402
import mural26_q2  # noqa: E402
import tags26  # noqa: E402
import wall16  # noqa: E402
import trees18  # noqa: E402
from build_scene import box, merge, prism, tube  # noqa: E402

M = t16.M
MODES = ("triangle_mesh", "convex_parts", "hull", "none", "water")
PAINT = sys.argv[sys.argv.index("--paint") + 1] if "--paint" in sys.argv else "2026"      # year of the murals
WALL = sys.argv[sys.argv.index("--wall") + 1] if "--wall" in sys.argv else "2023"         # the court wall keeps the old paint with МЫТИЩИ (wish of the owner)
# clean (default, the owner's wish of 26.12.2026): the big pieces fresh and bright, no scribbles, no puddles and dirt on the concrete;
# worn: the state of the photographs with every tag, stain and leaf
LOOK = sys.argv[sys.argv.index("--look") + 1] if "--look" in sys.argv else ("clean" if PAINT == "2026" else "worn")
CLEAN = LOOK == "clean"
# park (default): the park on its lawn inside a ring of firs (wish of the owner of 27.12.2026), no houses and rides; full: with the wood, the street with its houses and the rides
ENV = sys.argv[sys.argv.index("--env") + 1] if "--env" in sys.argv else "park"
t16.SURROUND = ENV == "full"
WALL_TEX = {"2023": "qa21_mural_F1.jpg" if CLEAN else "qa18_mural_F1.jpg", "2026": "qa17_mural_F1.jpg"}[WALL]
BOWL_TEX = "qa19_mural_bowl.jpg" if CLEAN else {"2026": "qa18_mural_bowl.jpg", "2023": "qa16_mural_bowl.jpg"}[PAINT]
TILE = 8.0                       # metres per repeat of the ground concrete

# name -> (texture, metres per repeat, roughness, metallic, collision surface, invisible)
bs.MATS.update({
    "concrete":        ("qa18_concrete.jpg", TILE, 0.82, 0.0, "concrete", False),
    "concrete_wall":   ("qa18_wall.jpg", 3.0, 0.9, 0.0, "concrete", False),
    "grass":           ("qa18_grass.jpg", 4.0, 1.0, 0.0, "grass", False),
    "leaves_birch":    ("qa16_leaves_birch.png", 1.0, 0.8, 0.0, "default", False),
    "wall_dark":       ("qa16_black.jpg", 1.5, 0.85, 0.0, "concrete", False),
    "wall_cap":        (WALL_TEX, None, 0.6, 0.0, "concrete", False),
    "mural_F1":        (WALL_TEX, None, 0.75, 0.0, "concrete", False),
    "mural_bowl":      (BOWL_TEX, None, 0.75, 0.0, "concrete", False),
    "mural_q2":        ("qa19_mural_Q2.jpg" if CLEAN else "qa17_mural_Q2.jpg", None, 0.75, 0.0, "concrete", False),
    "mural_q3":        ("qa22_mural_Q3.jpg", None, 0.75, 0.0, "concrete", False),
    "ledges26":        ("qa17_ledges.jpg", None, 0.6, 0.0, "concrete", False),
    "tags":            ("qa17_tags.jpg", None, 0.7, 0.0, "concrete", False),
    "roof_beige":      ("qa18_roof.jpg", None, 0.6, 0.0, "metal", False),
    "bin_bag":         ("qa16_black.jpg", 0.6, 0.35, 0.0, "default", False),
    "wood_red":        ("qa17_wood_red.jpg", 1.0, 0.7, 0.0, "wood", False),
    "stains":          ("qa18_stains.jpg", None, 0.82, 0.0, "concrete", False),
    "court":           ("qa18_court.jpg", None, 0.8, 0.0, "asphalt", False),
    "path":            ("qa18_path.jpg", 2.0, 0.9, 0.0, "concrete_rough", False),
    "path_border":     ("qa16_path_edge.jpg", 2.0, 0.9, 0.0, "concrete_rough", False),
    "joint":           ("qa16_joint.jpg", 1.0, 1.0, 0.0, "concrete", False),
    "steel_yellow":    ("qa18_yellow.jpg", 1.0, 0.5, 0.2, "metal", False),
    "steel_worn":      ("qa19_edge.jpg", 1.0, 0.45, 0.6, "metal", False),
    "ledge_black":     ("qa16_black.jpg", 1.0, 0.6, 0.0, "concrete", False),
    "ledge_logo":      ("qa16_logo.png", None, 0.6, 0.0, "concrete", False),
    "k_top":           ("qa22_ktop.jpg", 1.0, 0.85, 0.0, "concrete", False),
    "rail_orange":     ("qa16_rail.jpg", 1.0, 0.5, 0.35, "metal_rail", False),
    "rail_dark":       ("qa16_rail_dark.jpg", 1.0, 0.45, 0.6, "metal_rail", False),
    "coping_red":      ({"2026": "qa17_coping.jpg", "2023": "qa16_coping.jpg"}[PAINT], 1.0, 0.5, 0.35, "metal_rail", False),
    "rail_paint":      ("qa16_railpaint.jpg", 1.0, 0.5, 0.2, "metal_rail", False),
    "rail_worn":       ("qa17_railpaint.jpg", 1.0, 0.55, 0.3, "metal_rail", False),
    "ride":            ("qa17_ride.jpg", None, 0.4, 0.0, "metal", False),
    "board_rules":     ("qa16_board_rules.png", None, 0.5, 0.0, "metal", False),
    "board_back":      ("metal_dark.png", 1.0, 0.5, 0.5, "metal", False),
    "ring_red":        ("qa16_red.jpg", 1.0, 0.4, 0.3, "metal", False),
    "wood_dark":       ("qa16_wood_dark.jpg", 1.0, 0.8, 0.0, "wood", False),
    "wood":            ("qa19_wood_grey.jpg", 1.0, 0.75, 0.0, "wood", False),
    "wood_deck":       ("qa19_wood_deck.jpg", 1.0, 0.8, 0.0, "wood", False),
    "bench_grey":      ("qa18_bench.jpg", 1.0, 0.9, 0.0, "concrete", False),
    "roof":            ("metal_galv.png", 1.0, 0.4, 0.5, "metal", False),
    "house9":          ("qa16_house9.jpg", None, 0.9, 0.0, "default", False),
    "house5":          ("qa16_house5.jpg", None, 0.9, 0.0, "default", False),
    "road":            ("qa16_road.jpg", 8.0, 0.95, 0.0, "asphalt", False),
    "hedge":           ("qa16_hedge.jpg", 1.6, 1.0, 0.0, "default", False),
    "paint_white":     ("white.png", 1.0, 0.7, 0.0, "concrete", False),
    "far_fence":       ("qa16_far_fence.png", None, 0.6, 0.0, "default", False),
})
bs.MATS.update({
    "gravel":          ("qa18_gravel.jpg", 2.0, 1.0, 0.0, "earth", False),
    "soil":            ("qa16_soil.jpg", 2.0, 1.0, 0.0, "earth", False),
    "leaves_willow":   ("qa16_leaves_willow.png", 1.0, 0.8, 0.0, "default", False),
    "bark_willow":     ("qa16_bark_willow.jpg", 1.0, 0.95, 0.0, "wood", False),
    "wood_light":      ("qa16_wood_light.jpg", 1.0, 0.85, 0.0, "wood", False),
    "kiosk":           ("qa16_kiosk.jpg", 2.4, 0.8, 0.0, "wood", False),
    "funfair":         ("qa16_funfair.jpg", None, 0.8, 0.0, "default", False),
})
bs.MATS.update({
    "leaves_birch18":  ("qa18_leaves_birch.png", 1.0, 0.7, 0.0, "default", False),
    "leaves_lime":     ("qa18_leaves_lime.png", 1.0, 0.7, 0.0, "default", False),
    "leaves_bush":     ("qa18_leaves_bush.png", 1.0, 0.75, 0.0, "default", False),
    "spruce18":        ("qa21_spruce.png", 1.0, 0.8, 0.0, "default", False),
    "grass_tuft":      ("qa18_tuft.png", 1.0, 0.9, 0.0, "default", False),
    "trail":           ("qa18_trail.png", None, 1.0, 0.0, "earth", False),
    "bare_ground":     ("qa18_bare.png", None, 1.0, 0.0, "earth", False),
    "sign_sheet":      ("qa18_sign.jpg", None, 0.6, 0.0, "metal", False),
    "coping_steel":    ("qa18_steel.jpg", 1.0, 0.42, 0.6, "metal_rail", False),
    "forest":          ("qa21_forest.png", None, 0.9, 0.0, "default", False),
    "bark_lime":       ("qa18_bark.jpg", 1.0, 0.95, 0.0, "wood", False),
})
bs.FOLIAGE.update({"trail", "bare_ground", "leaves_birch18", "leaves_lime", "leaves_bush", "spruce18", "grass_tuft", "forest"})
bs.FOLIAGE.add("leaves_willow")
bs.MATS["spray_teal"] = ("qa16_spray_teal.png", None, 0.9, 0.0, "concrete", False)
bs.FOLIAGE.add("spray_teal")
bs.MATS["litter"] = ("qa16_litter.png", None, 0.95, 0.0, "concrete", False)
bs.FOLIAGE.add("litter")
bs.MATS["notice"] = ("qa16_notice.jpg", None, 0.9, 0.0, "concrete", False)
bs.MATS["fk_mark"] = ("qa16_fk_mark.jpg", None, 0.9, 0.0, "concrete", False)
bs.MATS["paint_teal"] = ("qa16_teal.jpg", 1.0, 0.6, 0.0, "wood", False)
bs.FOLIAGE.add("far_fence")                                      # alpha-tested, both sides visible
bs.NORMAL_STRENGTH.update({"grass": 0.8, "path_border": 1.0, "concrete": 0.5, "concrete_wall": 0.8})


# ---- ReSkate settings: Blender 5 keeps add-on settings as system properties --------------------------------------------
def sysprop(idb, group, values):
    g = idb.bl_system_properties_get(do_create=True)
    g[group] = dict(values)


def set_sk8(obj, mode="triangle_mesh", round_rail=False, hide_pause=False):
    d = {"collision_mode": MODES.index(mode)}
    if round_rail:
        d["round_rail"] = 1
    if hide_pause:
        d["hide_from_pause_map"] = 1
    sysprop(obj, "sk8_object", d)
    obj["mt_collision"] = mode


bs.set_sk8 = set_sk8
_mat = bs.material


def material(name):
    new = name not in bs._materials
    m = _mat(name)
    if new:
        d = dict(m["sk8_material"])
        del m["sk8_material"]
        sysprop(m, "sk8_material", d)
        relief_jpg(name, m)
    return m


def relief_jpg(name, m):
    """The base generator links <stem>_n.png and <stem>_r.png; the large QA16 maps are JPEG to keep the
    download under the 25 MB upload limit of the GitHub site."""
    nt = m.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    for suffix, y in (("_r", -150), ("_n", -450)):
        fp = bs.TEX_DIR / (bs.MATS[name][0][:-4] + suffix + ".jpg")
        if not fp.exists():
            continue
        im = bpy.data.images.get(fp.name) or bpy.data.images.load(str(fp), check_existing=True)
        im.filepath = "//textures/" + fp.name
        im.colorspace_settings.name = "Non-Color"
        tn = nt.nodes.new("ShaderNodeTexImage")
        tn.image, tn.location = im, (-400, y)
        if suffix == "_r":
            nt.links.new(tn.outputs["Color"], bsdf.inputs["Roughness"])
        else:
            nm = nt.nodes.new("ShaderNodeNormalMap")
            nm.location = (-150, y)
            nm.inputs["Strength"].default_value = bs.NORMAL_STRENGTH.get(name, 1.0)
            nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
            nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])


bs.material = material
make_mesh, coll, place_tree = bs.make_mesh, bs.coll, bs.place_tree


def lin(a, b, step=0.25):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(2, int(np.ceil(np.linalg.norm(b[:2] - a[:2]) / step)) + 1)
    return a + (b - a) * np.linspace(0, 1, n)[:, None]


def dens(P, step):
    P = np.asarray(P, float)
    out = [P[0]]
    for a, b in zip(P[:-1], P[1:]):
        out += list(lin(a, b, step)[1:])
    return np.array(out)


def smooth_line(P, step=0.08, r=0.45):
    """Traced polyline -> even points with the small corners rounded (moving average along the length)."""
    Q = dens(P, 0.02)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q[:, :2], axis=0), axis=1))])
    S = np.linspace(0, s[-1], max(3, int(s[-1] / step) + 1))
    out = np.zeros((len(S), Q.shape[1]))
    for i, t in enumerate(S):
        w = min(r, t, s[-1] - t)
        m = np.abs(s - t) <= w + 1e-9
        out[i] = Q[m].mean(axis=0) if m.sum() > 1 else [np.interp(t, s, Q[:, k]) for k in range(Q.shape[1])]
    return out


def planks(name, items, mat, c, mode="hull", tile=1.0):
    """Wooden boards. items: (box arguments, axis): 0 = the board runs along sx, 1 = along sy, 2 = upright. The fibres follow
    the length of every board, and every board shows its own piece of the texture."""
    V, F, UV = [], [], []
    for n, (a, ax) in enumerate(items):
        v, f = box(*a)
        v = np.asarray(v, float)
        rot = a[6] if len(a) > 6 else 0.0
        d = np.array([math.cos(rot), math.sin(rot), 0.0])
        e = np.array([-d[1], d[0], 0.0])
        if ax == 1:
            d, e = e, d
        o = np.array([(n * 0.6180) % 1.0, (n * 0.3819) % 1.0])
        base = sum(len(x) for x in V)
        for q in f:
            p = v[list(q)]
            m = np.cross(p[1] - p[0], p[2] - p[0])
            m = m / max(np.linalg.norm(m), 1e-12)
            if ax == 2 and abs(m[2]) < 0.7:
                uv = np.column_stack([p[:, 2], p @ (d if abs(m @ e) > 0.5 else e)])
            elif ax == 2:
                uv = np.column_stack([p @ d * 0.3, p @ e])
            elif abs(m @ d) > 0.7:                                    # sawn end
                uv = np.column_stack([p[:, 2] * 0.3, p @ e])
            else:
                uv = np.column_stack([p @ d, p[:, 2] if abs(m[2]) < 0.7 else p @ e])
            UV.append(uv / tile + o)
            F.append(tuple(int(i) + base for i in q))
        V.append(v)
    return make_mesh(name, np.vstack(V), F, [mat], collection=c, uv=np.vstack(UV), mode=mode)


def finish(ob):
    bs.fix_normals(ob)
    return ob


# ---- ground ------------------------------------------------------------------------------------------------------------
GROUPS = {"Bowl": ("bowl", "bowlS", "bowlE", "hump"), "Deck_West": ("deckW",), "Deck_D": ("deckD",),
          "L_Wall": ("Ldeck",), "Plaza_NE": ("ne", "skirt", "gapK", "gapL"),
          "Street": ("street", "streetS", "shelf", "f2bank", "plbank", "pltop", "pit"), "Court": ("court",),
          "Paths": ("path", "pathb"), "Lawn": ("lawn", "walk", "alley", "road", "asph", "gravel")}


def wall_kind(label, low, c):
    """Material of a vertical face from the region above, the region below and its centre."""
    if label in ("gapK", "gapL") or (label == "ne" and low in ("gapL", "gapK")):
        return "ledge_black"
    if label == "Ldeck":
        return "ledge_black"
    if low == "bowlS" and 34.5 < c[0] < 39.9 and abs(c[1] - M["top"]["L"][-1][1]) < 0.06:
        return "ledge_black"                       # the whole south end of the L wall (v2_015)
    if label == "deckW" and low == "deckD":
        return "wall_dark"                         # v1_118, v2_045: the step left of the boards is black
    if label == "deckW" and low == "hump":
        return "ledge_black"
    if label == "deckW" and low in ("street", "court", "shelf", "f2bank", "lawn", "path", "pathb") and c[0] > -0.6:
        return "mural_F1"
    if label == "deckD" and c[1] > 34.6:
        return "mural_F1"                          # the wall along the walkway is painted too
    if label.startswith("bowl") and c[1] > 34.7 and 8.9 < c[0] < 12.3:
        return "mural_F1"                          # and so is the side of the quarter next to it
    if label in ("bowl",) and low == "hump":
        return "ledge_black"
    return "concrete_wall"


def build_ground(res):
    X, T, lab, low, wall = res["xyz"], res["tris"], res["label"], res["low"], res["is_wall"]
    mats = res["material"]
    mur = json.loads((HERE / "murals.json").read_text(encoding="utf-8")) if (HERE / "murals.json").exists() else {}
    patches = {k: (Polygon(v["outline"]), v) for k, v in mur.get("bowl", {}).items() if not (CLEAN and k in ("Q1", "Q3E"))}
    st = json.loads((HERE / "stains.json").read_text(encoding="utf-8")) if (HERE / "stains.json").exists() and not CLEAN else {}
    marks = {k: (Polygon(v["outline"]), v) for k, v in st.items()}
    lost = {}
    wl, ws = wall16.full_line()
    fl = LineString(wl[:, :2])
    misfit = 0
    court = np.array(M["court"])[:, :2]
    cA, cB_, cD = court[2], court[3], court[1]                 # A..B along the F1 wall, A..D away from the wall
    uB, uD = (cB_ - cA) / np.linalg.norm(cB_ - cA), (cD - cA) / np.linalg.norm(cD - cA)
    LB, LD = np.linalg.norm(cB_ - cA), np.linalg.norm(cD - cA)
    off = t16.COURT_TO_WALL
    zone = coll("10_Terrain")
    out = {}
    q2 = mural26_q2.Chart(res, t16.M["top"]) if PAINT == "2026" else None
    q3 = mural22_q3.Chart(res, t16.M["top"]) if CLEAN else None
    use = np.unique(T[np.isin(lab, ("bowl", "bowlS", "bowlE", "hump", "street", "streetS")) & ~wall])
    X0 = X[:, :2].copy()                       # where the picture of a point was taken: the radii of the photographs are a little longer
    X0[use] = res["model"].plan0(X[use])
    for gname, regs in GROUPS.items():
        f = np.nonzero(np.isin(lab, regs))[0]
        if len(f) == 0:
            continue
        tri = T[f]
        names, fm, uv = [], [], np.zeros((len(f), 3, 2))
        cen = X[tri].mean(axis=1)
        for i, (k, t, c) in enumerate(zip(f, tri, cen)):
            P = X[t]
            if wall[k]:
                mn = wall_kind(lab[k], low[k], c)
                n = np.cross(P[1] - P[0], P[2] - P[0])
                a = P[:, 1] if abs(n[0]) > abs(n[1]) else P[:, 0]
                h = np.array([-n[1], n[0]]) / max(np.hypot(n[0], n[1]), 1e-12)
                a = P[:, :2] @ h
                if mn == "mural_F1":
                    s = np.array([fl.project(Point(p[:2])) for p in P]) + ws[0]
                    uv[i], ok = wall16.wall_uv(s, P[:, 2])
                    misfit += not ok
                elif PAINT == "2026" and not CLEAN and mn == "ledge_black" and tags26.face_uv(P, c) is not None:
                    mn, uv[i] = "ledges26", tags26.face_uv(P, c)
                else:
                    uv[i] = np.column_stack([a, P[:, 2]]) / (bs.MATS[mn][1] or 1.0)
            else:
                mn = mats[k]
                if mn == "court":
                    q = P[:, :2] - cA
                    uv[i] = np.column_stack([q @ uB / LB, (q @ uD + off) / (LD + off)])
                else:
                    uv[i] = P[:, :2] / (bs.MATS[mn][1] or 1.0)
                    if q2 and mn == "concrete" and gname == "Bowl" and (5.5 < c[0] < 17.5 and 12.5 < c[1] < 23.5 or 16.5 < c[0] < 20.6 and 19.6 < c[1] < 25.5):
                        q = q2.face(q2.aw(P))
                        if q is not None:
                            mn, uv[i] = "mural_q2", q
                    if q3 and mn == "concrete" and gname == "Bowl" and c[0] > 26.0 and c[1] < 12.5:
                        q = q3.face(P)
                        if q is not None:
                            mn, uv[i] = "mural_q3", q
                    if mn == "concrete" and gname == "Bowl":
                        O = X0[t]
                        for nm, (pg, v) in patches.items():
                            if pg.contains(Point(O.mean(axis=0))):
                                x0, y0, w, h = v["rect"]
                                au, av, aw, ah = v["atlas"]
                                mn = "mural_bowl"
                                uv[i] = np.column_stack([au + (O[:, 0] - x0) / w * aw, av + (O[:, 1] - y0) / h * ah])
                                break
                    if mn == "concrete":                           # small marks: the same concrete with stains baked in
                        O = X0[t]
                        tp = Polygon(O)
                        for nm, (pg, v) in marks.items():
                            if tp.is_valid and pg.intersects(tp) and pg.intersection(tp).area > 1e-6:
                                x0, y0, w, h = v["rect"]
                                q = (O - [x0, y0]) / [w, h]
                                if (q < 0).any() or (q > 1).any():
                                    lost[nm] = lost.get(nm, 0) + pg.intersection(tp).area
                                    continue
                                au, av, aw, ah = v["atlas"]
                                mn = "stains"
                                uv[i] = np.column_stack([au + q[:, 0] * aw, av + q[:, 1] * ah])
                                break
            if mn not in names:
                names.append(mn)
            fm.append(names.index(mn))
        used, inv = np.unique(tri, return_inverse=True)
        ob = make_mesh(f"{gname}_Ground", X[used], inv.reshape(-1, 3), names, fm, zone, uv=uv.reshape(-1, 2),
                       mode="triangle_mesh", smooth_angle=24)
        out[gname] = ob
    print("  F1 wall faces outside their texture strip:", misfit, " marks cut by large triangles, m2:", {k: round(v, 2) for k, v in lost.items()})
    return out


def ground_tree(prefix=""):
    """Ray target made of the finished terrain meshes (collection 10_Terrain)."""
    from mathutils.bvhtree import BVHTree
    vv, ff = [], []
    for ob in bpy.data.collections["10_Terrain"].all_objects:
        if ob.name.endswith("_Ground") and ob.name.startswith(prefix):
            k = len(vv)
            vv += [ob.matrix_world @ v.co for v in ob.data.vertices]
            ff += [[k + i for i in p.vertices] for p in ob.data.polygons]
    return BVHTree.FromPolygons(vv, ff)


def build_joints(res, G, c):
    """Saw cuts and slab edges visible in the photos: thin dark strips on the concrete."""
    parts = []
    w = 0.007
    tree = ground_tree()
    fn = res["fn"]
    core = shapely.union_all([res["polys"][n] for n in ("bowl", "hump", "bowlS", "bowlE", "street", "streetS", "ne", "deckW")])
    # round slab under the volcano (v1_154, v1_078): the part east of the ridge
    vc = np.array(M["volcano"]["c"])
    ring = [vc + 3.25 * np.array([math.cos(t), math.sin(t)]) for t in np.radians(np.arange(-172, 151, 7))]
    # round slab of the mound at the spine: circle measured in v1_114, v1_092, v2_060
    hx, hy = res["model"].tip
    r2 = [np.array([hx + 2.26 * math.cos(t), hy + 1.05 + 2.26 * math.sin(t)]) for t in np.linspace(-0.106, math.pi + 0.40, 40)]
    # slab edge at the foot of the transitions, seen as a change of tone in the unrolled aerial photos and in v1_038, v1_064, v1_022
    feet = []
    m = res["model"]
    for lip, sd, (s0, s1), k in ((m.lipW, 1, (m.sA + 0.3, m.lipW.s0[-1] - 5.6), 0.86), (m.lipL, -1, (2.8, m.lipL.s0[-1] - 0.3), 0.90),
                                 (m.lipE, 1, (m.sB + 1.5, m.lipE.s0[-1] - 0.3), 0.92), (m.lipQ4, -1, (1.6, m.sQ4), 0.95)):
        ln = LineString(lip.xy)
        S = np.arange(s0, s1, 0.2)
        p, q = [np.array([ln.interpolate(s + e).coords[0] for s in S]) for e in (-0.12, 0.12)]
        d = (q - p) / np.linalg.norm(q - p, axis=1)[:, None]
        H = np.interp(S, lip.s0, lip.p[:, 2])
        w_ = k * t16.width(H, t16.R0)
        F = (p + q) / 2 + sd * w_[:, None] * np.column_stack([-d[:, 1], d[:, 0]])
        F = np.array([f for f, w0 in zip(F, w_) if abs(ln.distance(Point(f)) - w0) < 0.05])       # valley lines cut the rest
        feet += [(a, b) for a, b in zip(F[:-1], F[1:]) if np.linalg.norm(b - a) < 0.9]
    auto, seen = list(zip(ring[:-1], ring[1:])) + list(zip(r2[:-1], r2[1:])) + feet, [LineString([a[:2], b[:2]]) for a, b in M.get("joints", [])]
    n0 = len(auto)

    def double(a, b):                                             # a calculated line beside a measured joint would show the same cut twice
        d = np.subtract(b, a)[:2] / np.linalg.norm(np.subtract(b, a)[:2])
        for l in seen:
            e = np.subtract(l.coords[1], l.coords[0]) / l.length
            if abs(d @ e) > .94 and max(l.distance(Point(a[:2])), l.distance(Point(b[:2]))) < .45:
                return True
        return False
    auto = [k for k in auto if not double(*k)]
    print("  joints:", len(seen), "measured,", len(auto), "pieces calculated,", n0 - len(auto), "doubles left out")
    for a, b in list(M.get("joints", [])) + auto:
        P = lin(np.asarray(a, float)[:2], np.asarray(b, float)[:2], 0.06)
        d = (P[-1] - P[0]) / np.linalg.norm(P[-1] - P[0])
        nrm = np.array([-d[1], d[0]]) * w / 2
        # height of the real mesh, the highest of the two sides and the middle; then only the points that matter
        h = [[tree.ray_cast(Vector((*(p + e * nrm), 9.0)), Vector((0, 0, -1)))[0] for e in (-1, 0, 1)] for p in P]
        ok = shapely.contains_xy(core, P[:, 0], P[:, 1]) & np.array([None not in q for q in h])
        z = np.array([max((v.z for v in q if v is not None), default=0.0) for q in h]) + 0.003
        ok &= np.r_[True, np.abs(np.diff(z)) < 0.1]                         # not up the side of a wall
        for run in np.split(np.arange(len(P)), np.nonzero(~ok)[0]):
            run = run[ok[run]]
            if len(run) < 2:
                continue
            sz = np.column_stack([run * np.linalg.norm(P[1] - P[0]), z[run] * 4])
            t = np.array(LineString(sz).simplify(0.003).coords)[:, 0] / np.linalg.norm(P[1] - P[0])
            k = np.round(t).astype(int)
            for i, j in zip(k[:-1], k[1:]):
                v = np.array([[*(P[i] - nrm), z[i]], [*(P[j] - nrm), z[j]], [*(P[j] + nrm), z[j]], [*(P[i] + nrm), z[i]]])
                parts.append((v, [(0, 1, 2, 3)], 0))
    if parts:
        V, F, MM = merge(parts)
        make_mesh("Joints_Render", V, F, ["joint"], MM, c, mode="none")


# ---- steel: copings, rails ----------------------------------------------------------------------------------------------
def grind_curve(name, P, radius, c):
    cu = bpy.data.curves.new("Line_" + name, "CURVE")
    cu.dimensions = "3D"
    sp = cu.splines.new("POLY")
    sp.points.add(len(P) - 1)
    for i, q in enumerate(P):
        sp.points[i].co = (*[float(v) for v in q], 1.0)
    ob = bpy.data.objects.new("Line_" + name, cu)
    c.objects.link(ob)
    sysprop(ob, "sk8_grind_curve", {"enabled": 1, "radius": float(radius)})
    ob["mt_collision"] = "grind"
    return ob


def mitre(P, e=0.035, lim=12.0):
    """Extra points close to a sharp corner, so that the pipe keeps its diameter up to the weld."""
    out = [P[0]]
    for a, b, c_ in zip(P[:-2], P[1:-1], P[2:]):
        u, w = b - a, c_ - b
        lu, lw = np.linalg.norm(u), np.linalg.norm(w)
        if np.degrees(np.arccos(np.clip(u @ w / (lu * lw), -1, 1))) > lim and min(lu, lw) > 3 * e:
            out += [b - u / lu * e, b, b + w / lw * e]
        else:
            out.append(b)
    return np.array(out + [P[-1]])


def pipe(name, P, r, mat, c, sides=16, curve=True, tile=1.0):
    P = mitre(np.asarray(P, float))
    v, f, uv = tube(P, r, sides, return_uv=True, tile=tile)
    if mat in ("rail_worn", "rail_paint"):                       # square pictures of paint: the same scale round the pipe as along it
        uv = np.array(uv, float) * [1.0, 2 * math.pi * r * 1.5] + [len(name) * 0.37 % 1, len(name) * 0.21 % 1]
    ob = make_mesh(name, v, f, [mat], collection=c, mode="none", round_rail=True, smooth_angle=50, uv=uv)
    if curve:
        keep = [0]
        for i in range(1, len(P) - 1):            # drop points on straight runs
            a, b = P[i] - P[keep[-1]], P[i + 1] - P[i]
            if np.linalg.norm(a) > 0.45 or np.linalg.norm(np.cross(a, b)) > 0.02 * np.linalg.norm(a) * np.linalg.norm(b):
                keep.append(i)
        keep.append(len(P) - 1)
        grind_curve(name, P[keep], r, c)
    return ob


def let_in(P, r, G, proud=0.009):
    """Axis of a pipe let into the lip P: `proud` over the deck and the same over the transition, measured across its slope there."""
    P = np.asarray(P, float).copy()
    d = np.diff(P[:, :2], axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    n = np.column_stack([-d[:, 1], d[:, 0]])
    m = (P[:-1, :2] + P[1:, :2]) / 2
    if np.median(G.z(m + n * 0.06)) < np.median(G.z(m - n * 0.06)):      # to the deck
        n = -n
    a, b = np.vstack([n[:1], n]), np.vstack([n, n[-1:]])
    w = a + b
    w /= np.einsum("ij,ij->i", w, a)[:, None]                             # mitre of the two sides
    fall = np.clip(P[:, 2] - G.z(P[:, :2] - w * 0.05), 0.02, 0.15) / 0.05
    fall = np.convolve(np.pad(fall, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    P[:, :2] += w * ((r - proud) * np.tan(np.arctan(fall) / 2))[:, None]
    P[:, 2] += proud - r
    return P


def build_copings(c, G):
    """Bent steel pipes let into the lips: 9 mm proud of the deck and as much over the transition. The lips are straight
    runs and mitred corners already (terrain16.smooth_lips); red-brown paint worn on the top (v1_038, v1_006, v2_153), Q1 and the
    L wall are bare dark steel (v1_114, v1_022, v1_100)."""
    T = M["top"]
    r = 0.030
    for name, key, mat in (("Q1_Coping_Grind", "Q1", "coping_steel"), ("Q2_Coping_Grind", "Q2", "coping_red"),
                           ("Q3_Coping_Grind", "Q3", "coping_red"), ("Q4_Coping_Grind", "Q4", "coping_red"),
                           ("L_Coping_Grind", "L", "coping_steel")):
        P = np.array(T[key], float)
        if key == "Q4":                            # the pipe also runs along the short west side of the shelf
            W = let_in(P, r, G)
            pipe("Q4W_Coping_Grind", dens(W[:2], 0.16), r, mat, c, tile=4.0)
            pipe(name, W[1:], r, mat, c, tile=4.0)
            continue
        P = let_in(P, r, G)
        pipe(name, dens(P, 0.16) if key in ("Q1", "L") else P, r, mat, c, tile=4.0)
    r = 0.025                                      # spine: two pipes with 50 mm of concrete between them
    for name, key in (("S1_Coping_Grind", "S1"), ("S2_Coping_Grind", "S2")):
        P = let_in(T[key], r, G)
        pipe(name, P, r, "coping_red", c, tile=4.0)
        e = P[-1] if P[-1][1] > P[0][1] else P[0]  # the black paint of the end wall covers the ends of both pipes (hd_188)
        k = np.arange(16) * np.pi / 8
        V = np.column_stack([e[0] - (r + 0.001) * np.cos(k), np.full(16, e[1] + 0.003), e[2] + (r + 0.001) * np.sin(k)])
        make_mesh(name.replace("Coping_Grind", "Pipe_End"), V, [tuple(range(16))], ["ledge_black"], collection=c, mode="none")


def posts(name, items, c, mat="rail_paint", flange=True):
    parts, along = [], []
    for a, b, r in items:
        v, f, t = tube([a, b], r, 10, return_uv=True)
        along += list(t)
        parts.append((v, f, 0))
        if flange:
            v, f = tube([[a[0], a[1], a[2]], [a[0], a[1], a[2] + 0.055]], r + 0.018, 12)
            parts.append((v, f, 0))
    V, F, MM = merge(parts)
    return make_mesh(name, V, F, [mat], MM, c, mode="convex_parts", smooth_angle=50,
                     uv=np.array(along) if mat == "rail_dark" and len(along) == sum(len(q) for q in F) else None)


def build_rails(G, c):
    R = M["rails"]
    gz = lambda x, y: float(G.z([[x, y]])[0])
    at = lambda A, B, s: A + (B - A) * s / np.linalg.norm((B - A)[:2])
    # R1: two pipes, posts at 0.1, 1.55, 3.05, 4.47, slanted east end down to the concrete; the posts go into the concrete without collars
    # and by 2026 the top is worn black (video of 25.08.2026, one metre away)
    top1, low1 = ("rail_dark", "rail_paint" if CLEAN else "rail_worn") if PAINT == "2026" else ("rail_orange", "rail_paint")
    r = 0.024
    A, B = np.array(R["R1"][0]), np.array(R["R1"][1])
    foot = np.array([*(B[:2] + (B - A)[:2] / np.linalg.norm((B - A)[:2]) * 0.34), 0])
    foot[2] = gz(*foot[:2])
    a, b = A - [0, 0, r], B - [0, 0, r]
    pipe("R1_Grind", np.vstack([lin(a, b, 0.4), foot + [0, 0, 0.0]]), r, top1, c)
    k = 0.2 / (b[2] - foot[2])
    pipe("R1_Lower_Grind", lin(a - [0, 0, 0.2], b + (foot - b) * k, 0.4), r, low1, c)
    items = []
    for s in (0.024, 1.55, 3.05, 4.47):
        p = at(a, b, s)
        items.append(([p[0], p[1], gz(*p[:2])], p, 0.024))
    items.append((list(foot), list(foot + (b - foot) * 0.02 + [0, 0, 0.001]), 0.024))
    posts("R1_Posts", items, c, low1, flange=False)
    # R2: climbs the west bank of the plaza; slanted west end
    A, B = np.array(R["R2"][0]), np.array(R["R2"][1])
    a, b = A - [0, 0, r], B - [0, 0, r]
    d = (b - a)[:2] / np.linalg.norm((b - a)[:2])
    foot = np.array([*(a[:2] - d * 0.22), 0])                    # a leaning end post, not a brace (v1_184, v1_092, v2_060)
    foot[2] = gz(*foot[:2])
    L = np.linalg.norm((b - a)[:2])
    # the pipe follows the bank and then runs level with the plaza (break above the top of the bank)
    xk = t16.arr("plaza_toe_W")[:, 0].mean() + 2.45
    sk = (xk - a[0]) / d[0]
    kz = b[2] - 0.02
    kn = np.array([*(a[:2] + d * sk), kz])
    top = np.vstack([lin(a, kn, 0.4), lin(kn, b, 0.4)[1:]])
    pipe("R2_Grind", np.vstack([foot, top]), r, "rail_dark", c)          # the top pipe is worn dark, the lower one is red (v2_060)
    k = 0.2 / max(a[2] - foot[2], 0.3)
    pipe("R2_Lower_Grind", np.vstack([a + (foot - a) * k, top[1:] - [0, 0, 0.2]]), 0.018, "rail_paint", c)
    items = []
    tl = LineString(top)
    for s in (1.84, 3.74, L - 0.024):                           # the bent end of the pipe is the first post
        x, y = a[:2] + d * s
        z = float(np.interp(s, np.linalg.norm(top[:, :2] - a[:2], axis=1), top[:, 2]))
        items.append(([x, y, gz(x, y)], [x, y, z], 0.024))
    posts("R2_Posts", items, c)
    # R3: one pipe on the plaza, the south end bends down into the concrete
    A, B = np.array(R["R3"][0]), np.array(R["R3"][1])
    r3 = 0.024
    za, zb = gz(*A[:2]) + A[2] - r3, gz(*B[:2]) + B[2] - r3
    a, b = np.array([*A[:2], za]), np.array([*B[:2], zb])
    d = (b - a)[:2] / np.linalg.norm((b - a)[:2])
    foot = np.array([*R["R3_foot"][0][:2], 0])
    foot[2] = gz(*foot[:2])
    pipe("R3_Grind", np.vstack([lin(a, b, 0.4), foot]), r3, "rail_dark", c)      # paint gone: v1_086, v1_100
    L = np.linalg.norm((b - a)[:2])
    items = [([*at(a, b, s)[:2], gz(*at(a, b, s)[:2])], at(a, b, s), 0.022) for s in R["R3_posts"]]
    posts("R3_Posts", items, c, mat="rail_dark", flange=False)
    # R4 and R5 on the street, four posts each
    for nm, rr, hh in (("R4", 0.021, None), ("R5", 0.030, None)):
        A, B = np.array(R[nm][0]), np.array(R[nm][1])
        a = np.array([*A[:2], gz(*A[:2]) + A[2] - rr])
        b = np.array([*B[:2], gz(*B[:2]) + B[2] - rr])
        pipe(f"{nm}_Grind", lin(a, b, 0.4), rr, "rail_dark", c)                     # v2_024, v2_144
        L = np.linalg.norm((b - a)[:2])
        items = [([*at(a, b, s)[:2], gz(*at(a, b, s)[:2])], at(a, b, s), rr) for s in (rr, L / 3, 2 * L / 3, L - rr)]
        posts(f"{nm}_Posts", items, c)                                                # posts keep their paint (v2_024)


# ---- ledges ----------------------------------------------------------------------------------------------------------------
def slab(name, a, b, c, G=None, edge="steel_yellow", ends=("e0", "e1"), sides=("a", "b"), side_mat="ledge_black",
         base=0.06, leg=0.055, end_mat=None, logo=None, end_tops=(), end_edge=None, bright=None):
    """Ledge between two top edge polylines a and b (n, 3); vertical sides down to the ground, steel angles on edges.

    logo: (side, s0, s1) puts the lettering texture on a part of a side."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    ga = G.z(a[:, :2]) - base
    gb = G.z(b[:, :2]) - base
    lo = min(np.nanmin(ga), np.nanmin(gb))
    ga, gb = np.where(np.isfinite(ga), ga, lo), np.where(np.isfinite(gb), gb, lo)
    ga, gb = np.minimum(ga, a[:, 2] - 0.02), np.minimum(gb, b[:, 2] - 0.02)
    V = np.vstack([a, b, np.column_stack([a[:, :2], ga]), np.column_stack([b[:, :2], gb])])
    A, B, C, D = 0, n, 2 * n, 3 * n
    F, MM = [], []
    mats = [side_mat, "concrete", "ledge_logo", end_mat or side_mat]
    sa = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(a[:, :2], axis=0), axis=1))])
    for i in range(n - 1):
        F.append((A + i, A + i + 1, B + i + 1, B + i)); MM.append(1)
        F.append((C + i, C + i + 1, A + i + 1, A + i)); MM.append(0)
        F.append((D + i + 1, D + i, B + i, B + i + 1)); MM.append(0)
    F.append((C, A, B, D)); MM.append(3)
    F.append((C + n - 1, D + n - 1, B + n - 1, A + n - 1)); MM.append(3)
    ob = make_mesh(f"{name}_Ledge", V, F, mats, MM, c, mode="triangle_mesh")
    finish(ob)
    parts = []
    ctr = (a[:, :2].mean(axis=0) + b[:, :2].mean(axis=0)) / 2

    def edge_strip(P, mt=0):
        d = (P[-1] - P[0])[:2]
        d /= np.linalg.norm(d)
        nr = np.array([d[1], -d[0]])
        if (P[:, :2].mean(axis=0) - ctr) @ nr < 0:
            nr = -nr
        v, f = bs.angle_profile(np.asarray(P, float) + [nr[0] * 0.001, nr[1] * 0.001, 0.0015], nr, leg=leg, th=0.006)
        parts.append((v, f, mt))
    if "a" in sides:
        edge_strip(a)
    if "b" in sides:
        edge_strip(b)
    if "e0" in ends:
        edge_strip(np.array([a[0], b[0]]) + [0, 0, 0.0015], 1)        # clear of the side strips: equal planes give a black square at the corner
    if "e1" in ends:
        edge_strip(np.array([a[-1], b[-1]]) + [0, 0, 0.0015], 1)
    if parts:
        V2, F2, M2 = merge(parts)
        if bright:                                                       # paint kept on a part of the length
            M2 = [1 if bright(np.mean([V2[i] for i in f], axis=0)) else m for f, m in zip(F2, M2)]
        e = make_mesh(f"{name}_Edge_Steel", V2, F2, [edge, end_edge or edge], M2, c, mode="none")
        finish(e)
    if logo:
        side, s0, s1, h = logo
        E = a if side == "a" else b
        se = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(E[:, :2], axis=0), axis=1))])
        p0 = np.array([np.interp(s0, se, E[:, k]) for k in range(3)])
        p1 = np.array([np.interp(s1, se, E[:, k]) for k in range(3)])
        d = (p1 - p0)[:2] / np.linalg.norm((p1 - p0)[:2])
        nr = np.array([d[1], -d[0]])
        if (p0[:2] - ctr) @ nr < 0:
            nr = -nr
        lettering(f"{name}_Logo", p0, p1, nr, 0.10, h, c)
    return ob


def lettering(name, p0, p1, nr, drop, h, c):
    """FK-RAMPS.RU lettering: a thin plate 2 mm in front of the black side, read from outside."""
    o = np.array([*nr, 0.0]) * 0.003
    V = np.array([p0 - [0, 0, drop + h] + o, p1 - [0, 0, drop + h] + o, p1 - [0, 0, drop] + o, p0 - [0, 0, drop] + o])
    d = (p1 - p0)[:2]
    flip = d[0] * nr[1] - d[1] * nr[0] > 0            # reading direction seen from outside
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    f = (0, 1, 2, 3)
    if flip:
        uv[:, 0] = 1 - uv[:, 0]
        f = (3, 2, 1, 0)
        uv = uv[::-1]
    make_mesh(name, V, [f], ["ledge_logo"], [0], c, uv=uv, mode="none")


FK_MARK = [[(452, 361), (430, 364), (410, 373), (394, 388), (384, 406), (380, 428)],
           [(381, 478), (386, 456), (398, 436), (416, 421), (440, 412), (468, 409), (494, 401), (515, 384), (528, 363), (534, 343)],
           [(466, 410), (494, 416), (517, 431), (531, 452), (537, 474)]]
FK_BOX = (355, 335, 565, 487)                                     # mm: left, top, right, bottom; x from 450 mm left of the middle, y from 50 mm above the edge


def spine_mark(c):
    """The worn FK mark on the black end of the spine, traced from hd_188 laid straight onto that wall (1 px = 1 mm)."""
    a, b = np.array(M["top"]["S1"][-1], float), np.array(M["top"]["S2"][0], float)
    q = shapely.unary_union([shapely.LineString(l).buffer(17.5, cap_style="flat") for l in FK_MARK]).simplify(0.6)
    V, F, uv = [], [], []
    x0, y0, x1, y1 = FK_BOX
    for t in shapely.constrained_delaunay_triangles(q).geoms:
        i = len(V)
        xy = np.array(t.exterior.coords)[:3]
        (ux, uy), (vx, vy) = xy[1] - xy[0], xy[2] - xy[0]
        if ux * vy - uy * vx < 0:
            xy = xy[::-1]
        V += [((a[0] + b[0]) / 2 - (x - 450) / 1000, a[1] + 0.004, a[2] + 0.05 - y / 1000) for x, y in xy]
        uv += [((x - x0) / (x1 - x0), (y1 - y) / (y1 - y0)) for x, y in xy]
        F.append((i, i + 1, i + 2))
    V, uv = np.array(V), np.array(uv)
    n = np.cross(V[1] - V[0], V[2] - V[0])
    if n[1] < 0:
        F = [f[::-1] for f in F]
    make_mesh("S3_FK_Mark", V, F, ["fk_mark"], collection=c, uv=uv[np.array(F).ravel()], mode="none")


GLYPH = {"F": [[(0, 0), (0, 10), (6, 10)], [(0, 5.4), (5, 5.4)]], "K": [[(0, 0), (0, 10)], [(6, 10), (0.4, 4.6)], [(2.2, 6.2), (6.2, 0)]],
         "-": [[(0.6, 5), (4.4, 5)]], "R": [[(0, 0), (0, 10), (4.6, 10), (6, 8.8), (6, 6.2), (4.6, 5), (0, 5)], [(3, 5), (6.2, 0)]],
         "A": [[(0, 0), (3.2, 10), (6.4, 0)], [(1.2, 3.2), (5.2, 3.2)]], "M": [[(0, 0), (0, 10), (3.8, 3.6), (7.6, 10), (7.6, 0)]],
         "P": [[(0, 0), (0, 10), (4.6, 10), (6, 8.8), (6, 5.8), (4.6, 4.6), (0, 4.6)]],
         "S": [[(6, 8.6), (4.8, 10), (1.2, 10), (0, 8.8), (0, 6.6), (1.2, 5.4), (4.8, 4.6), (6, 3.4), (6, 1.2), (4.8, 0), (1.2, 0), (0, 1.4)]],
         ".": [[(0.4, 0.4), (1.6, 0.4)]], "U": [[(0, 10), (0, 1.4), (1.4, 0), (4.6, 0), (6, 1.4), (6, 10)]],
         "w": [[(0, 6), (1.8, 0), (3.6, 5), (5.4, 0), (7.2, 6)]], "f": [[(1.4, 0), (1.4, 8.6), (2.6, 9.8), (4, 9.8)], [(0, 6), (3.6, 6)]],
         "k": [[(0, 0), (0, 10)], [(4.4, 6), (0.4, 2.4)], [(1.8, 3.7), (4.6, 0)]], "r": [[(0, 0), (0, 6)], [(0, 3.6), (1.6, 5.8), (3.4, 5.8)]],
         "a": [[(0.4, 5.8), (3.6, 5.8), (4.4, 5), (4.4, 0)], [(4.4, 3.2), (1, 3.2), (0, 2.4), (0, 0.8), (1, 0), (4.4, 0)]],
         "m": [[(0, 0), (0, 6)], [(0, 5.6), (2.8, 5.6), (3.4, 5), (3.4, 0)], [(3.4, 5.6), (6.2, 5.6), (6.8, 5), (6.8, 0)]],
         "p": [[(0, -3), (0, 6)], [(0, 5.6), (3.4, 5.6), (4.4, 4.6), (4.4, 1), (3.4, 0), (0, 0)]],
         "s": [[(4, 5.6), (0.8, 5.6), (0, 4.8), (0, 3.8), (0.8, 3.1), (3.4, 2.7), (4.2, 1.9), (4.2, 0.9), (3.4, 0), (0, 0)]],
         "u": [[(0, 6), (0, 1), (1, 0), (4.4, 0)], [(4.4, 6), (4.4, 0)]]}


def coping_marks(c):
    """Black stencils of the builder under the pipes: the lettering and the FK sign, positions from v1_006, v1_070, v1_038, v1_112, v2_000.
    Flat shapes laid on the finished concrete by rays, 3 mm proud, without collision."""
    tree = ground_tree()
    W = np.vstack([np.array(M["top"]["Q2"], float), np.array(M["top"]["S1"], float)[1:]])
    Q = np.array(M["top"]["Q3"], float)

    def stencil(t, gap, w):
        out, x = [], 0.0
        for ch in t:
            g = shapely.MultiLineString(GLYPH[ch])
            out.append(shapely.affinity.translate(g, x - g.bounds[0], 0).buffer(w, cap_style="flat", join_style="mitre", quad_segs=2))
            x += g.bounds[2] - g.bounds[0] + gap
        return shapely.unary_union(out)
    text, site = stencil("FK-RAMPS.RU", 5.0, 0.85), stencil("www.fk-ramps.ru", 2.6, 0.6)
    fk = [[(465, 610), (425, 622), (392, 648), (373, 690), (378, 762)], [(390, 706), (445, 683), (500, 685), (545, 712), (572, 768)],
          [(580, 605), (556, 655), (500, 685)]]
    sign = shapely.unary_union([shapely.LineString([(p[0], -p[1]) for p in l]).buffer(17, quad_segs=3) for l in fk])
    for name, lip, shape, s0, s1, top, h in (("Q3_FK_Text", Q, text, 5.55, 4.08, 0.055, 0.115), ("Q2_FK_Text", W, text, 1.45, 0.06, 0.055, 0.115),
                                             ("Q3_FK_Mark", Q, sign, 2.02, 1.84, 0.045, 0.15), ("Q2_FK_Mark", W, sign, 6.72, 6.54, 0.045, 0.15),
                                             ("Q4_FK_Text", np.array(M["top"]["Q4"], float), site, 0.80, 1.72, 0.05, 0.12),
                                             ("L_FK_Text", np.array(M["top"]["L"], float), stencil("www.fk-ramps.ru", 2.9, 1.0), 12.56, 13.61, 0.05, 0.12)):
        if PAINT == "2026" and name.startswith("Q2_FK"):                  # painted over by the big piece
            continue
        sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(lip, axis=0), axis=1))]
        bx = shape.bounds
        V, F = [], []
        for t in shapely.constrained_delaunay_triangles(shape.simplify(0.002 * (bx[2] - bx[0]))).geoms:
            tri = []
            for x, y in np.array(t.exterior.coords)[:3]:
                s = s0 + (s1 - s0) * (x - bx[0]) / (bx[2] - bx[0])
                e = top + h * (bx[3] - y) / (bx[3] - bx[1])               # distance below the pipe along the concrete
                p = np.array([np.interp(s, sl, lip[:, k]) for k in range(3)])
                q = np.array([np.interp(s + 0.02 * np.sign(s1 - s0), sl, lip[:, k]) for k in range(3)])
                d = (q - p)[:2] / np.linalg.norm((q - p)[:2])
                n = np.array([d[1], -d[0]])                                 # to the viewer in the bowl, who reads from left to right
                a = p + [*(n * 0.02), 0.0]
                for _ in range(60):                                         # walk down the curve
                    hit = tree.ray_cast(Vector((a[0], a[1], p[2] + 0.5)), Vector((0, 0, -1)))
                    b = np.array(hit[0])
                    if np.linalg.norm(b - p) >= e:
                        break
                    a = a + [*(n * 0.004), 0.0]
                tri.append(b + 0.003 * np.array(hit[1]))
            nn = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            if np.linalg.norm(nn) < 4e-7:                                   # slivers of the outline
                continue
            if nn[2] < 0:
                tri = tri[::-1]
            i = len(V)
            V += tri
            F.append((i, i + 1, i + 2))
        make_mesh(name, np.array(V), F, ["ledge_black"], collection=c, mode="none")


class Drape:
    """Lays flat pictures (paint, leaves, bare earth) exactly on the triangles of the finished terrain: every source triangle is cut along
    the edges of the ground below it, so the gap to the ground is the same everywhere and nothing dips in or flickers."""

    def __init__(self, res):
        self.T = np.asarray(res["xyz"], float)[np.asarray(res["tris"])]
        n = np.cross(self.T[:, 1] - self.T[:, 0], self.T[:, 2] - self.T[:, 0])
        flip = n[:, 2] < 0
        self.T[flip] = self.T[flip][:, ::-1]
        n[flip] *= -1
        self.n = n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
        self.mat = np.asarray(res["material"])
        lo, hi = self.T.min(axis=1), self.T.max(axis=1)
        self.lo, self.hi = lo, hi
        self.tree = shapely.STRtree(shapely.box(lo[:, 0], lo[:, 1], hi[:, 0], hi[:, 1]))

    @staticmethod
    def clip(P, C):
        """Convex polygon P (2D) cut by the triangle C (2D, counterclockwise)."""
        for i in range(3):
            a, e = C[i], C[(i + 1) % 3] - C[i]
            d = e[0] * (P[:, 1] - a[1]) - e[1] * (P[:, 0] - a[0])
            if (d >= 0).all():
                continue
            if (d <= 0).all():
                return P[:0]
            out = []
            for j in range(len(P)):
                k = (j + 1) % len(P)
                if d[j] >= 0:
                    out.append(P[j])
                if d[j] * d[k] < 0:
                    out.append(P[j] + (P[k] - P[j]) * d[j] / (d[j] - d[k]))
            P = np.array(out)
        return P

    def __call__(self, tris, uvs, h, up=False, mats=None):
        """tris (n,3,3), uvs (n,3,2), h gap in metres (one or n). up: seen from above, else along the normal of the piece itself."""
        V, F, uv = [], [], []
        h = np.broadcast_to(h, len(tris))
        for t, w, g in zip(np.asarray(tris, float), np.asarray(uvs, float), h):
            n = np.array([0, 0, 1.0]) if up else np.cross(t[1] - t[0], t[2] - t[0])
            if np.linalg.norm(n) < 1e-10:
                continue
            n = n / np.linalg.norm(n)
            x = np.cross([0, 1.0, 0] if abs(n[1]) < .9 else [1.0, 0, 0], n)
            x /= np.linalg.norm(x)
            B = np.array([x, np.cross(n, x)])
            p = t @ B.T
            if (p[1, 0] - p[0, 0]) * (p[2, 1] - p[0, 1]) - (p[1, 1] - p[0, 1]) * (p[2, 0] - p[0, 0]) < 0:
                p, w = p[::-1], w[::-1]
            A = np.linalg.inv(np.column_stack([p, np.ones(3)]))
            lo, hi = t.min(axis=0) - .02, t.max(axis=0) + .02
            for k in self.tree.query(shapely.box(lo[0], lo[1], hi[0], hi[1])):
                nk = self.n[k] @ n
                if nk < .35 or (mats and self.mat[k] not in mats) or (not up and (self.hi[k][2] < lo[2] - .08 or self.lo[k][2] > hi[2] + .08)):
                    continue
                q = self.clip(p, self.T[k] @ B.T)
                if len(q) < 3 or abs(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])) < 2e-7:
                    continue
                P = q @ B
                P = P + np.outer((self.T[k][0] - P) @ self.n[k] / nk + g, n)
                i = len(V)
                V += list(P)
                F.append(tuple(range(i, i + len(P))))
                uv += list(np.column_stack([q, np.ones(len(q))]) @ A @ w)
        _, i, k = np.unique(np.round(np.array(V), 5), axis=0, return_index=True, return_inverse=True)
        k = k.ravel()
        G, W, c = [], [], 0
        for f in F:
            g = [k[j] for j in f]
            if len(set(g)) == len(g):
                G.append(tuple(int(j) for j in g))
                W += uv[c:c + len(f)]
            c += len(f)
        return np.array(V)[i], G, np.array(W)

    def quads(self, V, F, uv, h, **k):
        """The same for a mesh of quads or triangles with one uv per corner."""
        V, T, W, H, c = np.asarray(V, float), [], [], [], 0
        h = np.broadcast_to(h, len(F))
        for f, g in zip(F, h):
            for j in range(1, len(f) - 1):
                T.append(V[[f[0], f[j], f[j + 1]]])
                W.append([uv[c], uv[c + j], uv[c + j + 1]])
                H.append(g)
            c += len(f)
        return self(T, W, H, **k)


def m1_tag(c):
    """Black marker tag on the sloped west end of the box M1, traced from ya_u16 (pixels of the enlarged crop, 2 mm each)."""
    L = M["ledges"]
    t0, b0 = np.array(L["M1"][0], float), np.array(L["M1_base"][0], float)
    y0, y1 = L["M1"][0][1], L["M1"][2][1]
    img = np.array([[150, 545], [558, 540], [535, 910], [105, 930]], float)     # corners of the end: top left, top right, bottom right, left
    lines = [[(197, 600), (232, 690)], [(198, 668), (180, 640), (205, 618), (226, 626), (222, 655), (198, 668)], [(250, 655), (238, 612), (276, 665), (290, 590)],
             [(290, 590), (300, 648), (325, 655), (341, 590)], [(350, 590), (362, 662)], [(350, 600), (415, 592), (370, 625), (408, 662)],
             [(425, 615), (417, 640), (437, 632), (457, 642), (460, 666), (476, 650), (482, 628)], [(504, 574), (484, 618)],
             [(175, 590), (260, 585), (345, 576)], [(290, 692), (375, 690)]]
    A = []
    for (x, y), (u, v) in zip(img, [(0, 1), (1, 1), (1, 0), (0, 0)]):
        A += [[x, y, 1, 0, 0, 0, -u * x, -u * y, -u], [0, 0, 0, x, y, 1, -v * x, -v * y, -v]]
    Hm = np.linalg.svd(np.array(A))[2][-1].reshape(3, 3)
    e = np.array([t0[0] - b0[0], 0, t0[2]])                         # up the slope
    n = np.array([-e[2], 0, e[0]]) / np.linalg.norm(e)
    q = shapely.unary_union([shapely.LineString(k).buffer(5.4, quad_segs=2) for k in lines]).simplify(0.6)
    V, F = [], []
    for tr in shapely.constrained_delaunay_triangles(q).geoms:
        h = np.column_stack([np.array(tr.exterior.coords)[:3], np.ones(3)]) @ Hm.T
        u, v = h[:, 0] / h[:, 2], h[:, 1] / h[:, 2]
        P = np.array([b0[0], 0, 0.0]) + v[:, None] * e + n * 0.004
        P[:, 1] = y1 + (y0 - y1) * u                               # seen from the west the north edge is on the left
        c_ = np.cross(P[1] - P[0], P[2] - P[0])
        if np.linalg.norm(c_) < 4e-7:
            continue
        i = len(V)
        V += list(P if c_ @ n > 0 else P[::-1])
        F.append((i, i + 1, i + 2))
    make_mesh("M1_Tag", np.array(V), F, ["ledge_black"], collection=c, mode="none")


def tags_2026(drape, c):
    """Spray and marker tags of 2026 on L, the hip and E3 (tags26.py): strokes thrown from the camera of the frame onto the ground."""
    from mathutils.bvhtree import BVHTree
    vv, ff = [], []
    for ob in bpy.data.collections["10_Terrain"].all_objects:
        if ob.type == "MESH":
            k = len(vv)
            vv += [ob.matrix_world @ v.co for v in ob.data.vertices]
            ff += [[k + i for i in p.vertices] for p in ob.data.polygons]
    tree = BVHTree.FromPolygons(vv, ff)

    def cast(o, d):
        h = tree.ray_cast(Vector(o), Vector(d))
        return None if h[0] is None else (h[0], h[1])
    T, lost = tags26.triangles(cast)
    names = list(tags26.COLOURS)
    uv = []
    for col, P in T:
        j = names.index(col)
        q = np.column_stack([P[:, 0] + P[:, 1], P[:, 2] * 1.3])
        q = q - np.floor(q.min(axis=0))
        q = 0.08 + 0.84 * np.clip(q, 0, 1.9) / 1.9
        uv.append([[(j + a) / len(names), b] for a, b in q])
    V, F, uv = drape([P for _, P in T], uv, [0.004 + 0.0008 * names.index(k) for k, _ in T])       # strokes of different colours cross at different heights
    make_mesh("Tags_2026", V, F, ["tags"], collection=c, uv=uv, mode="none")
    print("  tags of 2026:", len(F), "triangles, off the surface:", lost)


def small_details(G, drape, c):
    """Turquoise spray on the pavers beside M1 (ya_u23); round concrete slab with a brown wooden bench in the grass by M7 (v2_024, v1_054)."""
    gz = lambda x, y: float(G.z([[x, y]])[0])
    V, F, uv = [], [], []
    n = 6
    x0, x1, y0, y1 = 20.0, 21.35, 34.74, 35.66
    for i in range(n):
        for j in range(n):
            k = len(V)
            for a, b in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)):
                x, y = x0 + (x1 - x0) * a / n, y0 + (y1 - y0) * b / n
                V.append([x, y, 0])
                uv.append([1 - a / n, 1 - b / n])                     # the photograph looks south: its right is west
            F.append((k, k + 1, k + 2, k + 3))
    V, F, uv = drape.quads(V, F, uv, 0.004, up=True)
    if not CLEAN:
        make_mesh("Path_Spray", V, F, ["spray_teal"], collection=c, uv=uv, mode="none")
    # leaves and dirt against M1 and M2 and in the niche of the gap: strips with the dense side at the wall
    V, F, uv, lift = [], [], [], []

    def strip(a, b, n, w, u0):
        a, b, n = np.array(a, float), np.array(b, float), np.array(n, float)
        L = np.linalg.norm(b - a)
        m = max(2, int(L / 0.35))
        k = len(V)
        for i in range(m + 1):
            for j in range(4):
                p = a + (b - a) * i / m + n * w * j / 3
                V.append([*p, 0])
                uv.append([(u0 + L * i / m) / 4.0, 1 - 0.99 * w * j / 3])
        for i in range(m):
            for j in range(3):
                q = k + i * 4 + j
                f = (q, q + 1, q + 5, q + 4)
                e = np.cross(np.subtract(V[f[1]], V[f[0]]), np.subtract(V[f[2]], V[f[1]]))[2]
                F.append(f if e > 0 else f[::-1])
                lift.append(0.004 + 0.0015 * (sum(x != y for x, y in zip(lift[:-1], lift[1:])) + (i == j == 0 and len(lift) > 0)))
    m1, m2, g = np.array(M["ledges"]["M1"], float), np.array(M["ledges"]["M2"], float), np.array(M["gap"], float)
    strip(m2[0, :2], m2[1, :2], (0, -1), 0.75, 0.0)
    strip((m2[1, 0], m2[1, 1]), (m2[1, 0], m1[1, 1]), (1, 0), 0.8, 1.7)
    strip((m2[1, 0] + 0.02, m1[1, 1]), (m1[1, 0] + 0.1, m1[1, 1]), (0, -1), 0.8, 2.6)
    strip((m1[0, 0] - 0.1, m1[0, 1]), (m2[0, 0] - 0.02, m1[0, 1]), (0, -1), 0.7, 0.4)
    strip((m2[0, 0], m1[0, 1]), (m2[0, 0], m2[0, 1]), (-1, 0), 0.5, 1.1)
    strip((g[2, 0], g[2, 1] - 0.01), (g[2, 0] - 1.0, g[2, 1] - 0.01), (0, -1), 0.45, 2.1)
    V, F, uv = drape.quads(V, F, np.array(uv)[np.array(F).ravel()], lift, up=True)
    if not CLEAN:
        make_mesh("Litter", V, F, ["litter"], collection=c, uv=uv, mode="none")
    if ENV != "full":                                             # QA21: plain lawn behind the long ledge
        return
    ctr, r = np.array([30.95, -16.0]), 0.90
    z = gz(*ctr)
    v, f = prism([(*(ctr + r * np.array([math.cos(t), math.sin(t)])),) for t in np.linspace(0, 2 * math.pi, 28, endpoint=False)], z - 0.10, z + 0.09)
    make_mesh("Grass_Slab", v, f, ["concrete"], collection=c, mode="hull")
    p, rot = np.array([31.42, -15.85]), -1.05
    d, m = np.array([math.cos(rot), math.sin(rot)]), np.array([-math.sin(rot), math.cos(rot)])
    items = [((*(p + m * s), z + 0.27, 0.95, 0.11, 0.035, rot), 0) for s in (-0.15, 0.0, 0.15)]
    items += [((*(p + d * s), z + 0.09, 0.07, 0.40, 0.18, rot), 0) for s in (-0.36, 0.36)]
    planks("Grass_Slab_Bench", items, "wood_dark", c)
    # turquoise benches with bins on the far side of the alley to the north-east (v1_086, v1_078, v2_159)
    items, legs = [], []
    rot = math.atan2(t16.STREET_E[1], t16.STREET_E[0])
    for s in t16.ALLEY_BENCHES:
        at = lambda ds, dd: t16.street_xy(s + ds, 76.35 + dd)
        z = float(t16.lawn_z(np.array([at(0, 0)]))[0])
        for dd in (-0.22, -0.07, 0.08):
            items.append(((*at(0, dd), z + 0.44, 2.0, 0.12, 0.045, rot), 0))
        for h in (0.58, 0.74):
            items.append(((*at(0, 0.24), z + h, 2.0, 0.035, 0.12, rot), 0))
        for ds in (-0.8, 0.8):
            legs.append(((*at(ds, -0.05), z, 0.07, 0.42, 0.44, rot), 0))
            legs.append(((*at(ds, 0.21), z, 0.07, 0.05, 0.86, rot), 0))
        items.append(((*at(-1.75, 0.05), z, 0.42, 0.36, 0.68, rot), 0))
    planks("ENV_Alley_Benches", items, "paint_teal", c, mode="none")
    planks("ENV_Alley_Bench_Legs", legs, "metal_dark", c, mode="none")
    # carved wooden post at the fork of the paths behind the plaza (v2_045)
    p = np.array([-31.64, 42.15])
    z = gz(*p)
    planks("ENV_Wooden_Post", [((*p, z - 0.1, 0.30, 0.30, 1.15, 0.5), 0), ((*(p + [0.05, 0.02]), z + 1.05, 0.22, 0.24, 0.62, 0.8), 0),
                               ((*(p + [0.05, 0.02]), z + 1.67, 0.12, 0.13, 0.30, 0.2), 0)], "wood_dark", c, mode="hull")


def build_ledges(res, G, c):
    spine_mark(c)
    if not CLEAN:
        m1_tag(c)
    L = M["ledges"]
    gz = lambda P: G.z(np.asarray(P, float)[:, :2])
    # M1: black hubba with both ends sloped to the ground; the south long edge and the ends carry the angle
    m1, bs_ = np.array(L["M1"], float), np.array(L["M1_base"], float)
    y0, y1 = m1[0, 1], m1[2, 1]
    xs = np.array([bs_[0, 0], m1[0, 0], *np.linspace(m1[0, 0], m1[1, 0], 12)[1:-1], m1[1, 0], bs_[1, 0]])
    zt = np.full(len(xs), m1[0, 2])
    zt[0] = zt[-1] = 0.012
    a = np.column_stack([xs, np.full(len(xs), y0), zt])
    b = np.column_stack([xs, np.full(len(xs), y1), zt])
    slab("M1", a, b, c, G, edge="steel_worn", ends=(), end_edge="steel_yellow", bright=lambda p: not xs[1] < p[0] < xs[-2])      # v1_114, v1_086
    # M2: low manual box in front of it
    m2 = np.array(L["M2"], float)
    slab("M2", lin([*m2[0]], [*m2[1]]),
         lin([m2[0, 0], y0 - 0.002, m2[0, 2]], [m2[1, 0], y0 - 0.002, m2[1, 2]]), c, G, edge="steel_worn", end_edge="steel_yellow", sides=("a",))
    # M3: follows the west bank of the plaza and then runs level
    m3 = np.array(L["M3"], float)
    ya, yb = m3[:3, 1].mean(), m3[3:, 1].mean()
    x0, x1, x2 = m3[0, 0], m3[1, 0], m3[2, 0]
    # the west end is cut upright, the east end falls to the plaza over 25 cm (fk_sajt_07, _08, _09, v1_078)
    foot = x2 + 0.25
    zf = float(G.z([[foot, ya]])[0]) + 0.012
    X = np.array([x0, *np.linspace(x0, x1, 7)[1:-1], x1, *np.linspace(x1, x2, 8)[1:], foot])
    zt = np.interp(X, [x0, x1, x2, foot], [0.45, 1.02, 1.03, zf])
    slab("M3", np.column_stack([X, np.full(len(X), ya), zt]), np.column_stack([X, np.full(len(X), yb), zt]), c, G,
         edge="steel_worn", ends=("e0",), logo=("a", 0.10, 1.62, 0.20))
    # M5: low ledge along the east side of the plaza
    m5 = np.array(L["M5"], float)
    P = lin(m5[0], m5[3])
    P[:, 2] = gz(P) + m5[0, 2]
    t = np.linspace(0, 1, len(P))[:, None]
    Q = np.column_stack([(m5[1] * (1 - t) + m5[2] * t)[:, :2], P[:, 2]])
    slab("M5", P, Q, c, G, edge="steel_worn")
    # E1: level on the plaza, bent down along the south ramp; blunt high south end
    e = np.array(L["E1"], float)
    P = dens(e[:3], 0.25)
    k = [np.argmin(np.abs(P[:, 1] - e[i, 1])) for i in (2, 1, 0)]                      # heights over the concrete at the end, the break and the end
    P[:, 2] = np.interp(P[:, 1], P[k, 1], gz(P[k]) + e[[2, 1, 0], 2])
    Q = np.column_stack([np.interp(-P[:, 1], -e[[5, 4, 3], 1], e[[5, 4, 3], 0]), P[:, 1:]])
    n0 = np.array([[*(P[0, :2] + [0, 0.18]), gz([[*(P[0, :2] + [0, 0.18])]])[0] + 0.012]])       # raked north end (fk_sajt_18)
    n1 = np.array([[*(Q[0, :2] + [0, 0.18]), n0[0, 2]]])
    slab("E1", np.vstack([n0, P]), np.vstack([n1, Q]), c, G, edge="steel_yellow", ends=("e1",))
    # white painted band inside the angle, along both sides and the south end (fk_sajt_23, v1_022, v1_100)
    A, B = np.vstack([n0, P]), np.vstack([n1, Q])
    w = (B - A)[:, :2] / np.linalg.norm((B - A)[:, :2], axis=1)[:, None]
    row = lambda E, k, t: np.column_stack([E[:, :2] + w * k, E[:, 2] + t])
    Vs, Fs = [], []
    for o, i in ((row(A, 0.055, 0.002), row(A, 0.115, 0.002)), (row(B, -0.055, 0.002), row(B, -0.115, 0.002))):
        k = len(Vs)
        Vs += [*o, *i]
        Fs += [(k + j, k + j + 1, k + len(o) + j + 1, k + len(o) + j) for j in range(len(o) - 1)]
    a0, b0 = Vs[len(A) * 2 - 1], Vs[-1]                             # inner corners at the south end
    f = np.array([0, 0.06, (P[-2, 2] - P[-1, 2]) / (P[-2, 1] - P[-1, 1]) * 0.06])
    k = len(Vs)
    Vs = [v if j not in (len(A) - 1, len(A) * 2 - 1, len(A) * 3 - 1, len(A) * 4 - 1) else v + f * 0.92 for j, v in enumerate(Vs)]
    Vs += [a0 + f * 0.92, b0 + f * 0.92, b0 + f * 1.92, a0 + f * 1.92]
    Fs.append((k, k + 1, k + 2, k + 3))
    finish(make_mesh("E1_Paint", np.array(Vs), Fs, ["paint_white"], collection=c, mode="none"))
    # M6 and M7 on the street, black sides, angle all round
    for k, h in (("M6", 0.36), ("M7", 0.26)):
        q = np.array(L[k], float)
        P, Q = lin(q[0], q[1], 0.6), lin(q[3], q[2], 0.6)
        for w in (P, Q):
            w[:, 2] = h
        slab(k, P, Q, c, G, edge="steel_worn")
    # G2: steel angle on the straight front of the planter
    pt = np.array(M["planter_top"], float)
    gy = res["model"].pl_top[3, 1]
    g2 = lin([pt[4, 0], gy, 0.52], [pt[3, 0], gy, 0.52])
    v, f = bs.angle_profile(g2, (0, -1), leg=0.055)
    finish(make_mesh("G2_Edge_Steel", v, f, ["steel_yellow"], collection=c, mode="none"))
    v, f = prism([(pt[4, 0] - 0.45, gy - 0.006), (pt[3, 0] + 0.45, gy - 0.006), (pt[3, 0], gy - 0.004), (pt[4, 0], gy - 0.004)],
                 -0.02, 0.05) if False else (None, None)
    # black face under G2 (photo fk_09)
    V = np.array([[res["model"].pl_toe[4, 0], gy - 0.004, 0.0], [res["model"].pl_toe[3, 0], gy - 0.004, 0.0],
                  [pt[3, 0], gy - 0.004, 0.515], [pt[4, 0], gy - 0.004, 0.515]])
    make_mesh("G2_Face_Black", V, [(0, 1, 2, 3)], ["ledge_black"], [0], c, mode="none")
    # yellow angle of the L wall: outer top edge from the hip to the drop, worn on the plaza side
    lo = np.array(M["top"]["L_out"], float)
    z = lo.copy()
    P = dens(z[res["model"].ix["L_out"][9]:], 0.2)
    par = []
    d = np.gradient(P[:, :2], axis=0)
    # 9 cm yellow angle: still bright on the plaza side, worn on top (fk_sajt_20, en1UcQ50gLU kadr2 and kadr3, v1_102)
    v, f = bs.angle_profile(P, (1.0, 0.0), leg=0.09)
    top_ = [int(abs(np.cross(v[q[1]] - v[q[0]], v[q[2]] - v[q[1]])[2]) > 0.7 * np.linalg.norm(np.cross(v[q[1]] - v[q[0]], v[q[2]] - v[q[1]]))) for q in f]
    finish(make_mesh("L3_Edge_Steel", v, f, ["steel_yellow" if PAINT == "2023" else "steel_worn", "steel_worn"], top_, collection=c, mode="none"))       # bare by 2024 (v1_078, v2_015)
    # torn paper notice on the black face, 0.29 x 0.21 m (en1UcQ50gLU_kadr3)
    q = np.array([[0.06, 0.0], [1.0, 0.0], [0.985, 0.82], [0.87, 1.0], [0.36, 0.99], [0.30, 0.93], [0.16, 0.92], [0.09, 0.76], [0.0, 0.5], [0.0, 0.26]])
    yn = 17.45
    x_ = np.interp(-yn, -lo[:, 1], lo[:, 0])
    zt_ = np.interp(-yn, -lo[:, 1], lo[:, 2]) - 0.09 - 0.06
    V = np.column_stack([np.full(len(q), x_ + 0.006), yn - 0.145 + 0.29 * q[:, 0], zt_ - 0.21 + 0.21 * q[:, 1]])
    if CLEAN:
        pass
    elif PAINT == "2026":
        tags_2026(Drape(res), c)                                             # by then only the silver underside of the notice is left
    else:
        make_mesh("L3_Notice", V, [tuple(range(len(q)))], ["notice"], collection=c, uv=q, mode="none")
    a, b = np.array(M["top"]["L"][-1], float), lo[-1]
    v, f = bs.angle_profile(lin([a[0] + 0.03, a[1], a[2] + 0.0015], b + [0, 0, 0.0015], 0.2), (0, -1), leg=0.09)
    finish(make_mesh("L3_End_Steel", v, f, ["steel_yellow"], collection=c, mode="none"))
    # yellow angle of the gap kicker and its lettering
    g = np.array(M["gap"], float)
    P = lin(g[3], g[2], 0.3)
    P[:, 2] = g[2, 2]
    v, f = bs.angle_profile(P, (0, -1), leg=0.04)
    finish(make_mesh("E3_Edge_Steel", v, f, ["metal_dark"], collection=c, mode="none"))
    p0, p1 = np.array([43.21, g[3, 1], g[3, 2] - 0.02]), np.array([43.96, g[2, 1], g[2, 2] - 0.02])      # small, right under the edge
    lettering("E3_Logo", p0, p1, np.array([0.0, -1.0]), 0.0, 0.082, c)
    # cap over the end of the spine is the concrete tongue itself; nothing to add


# ---- figures on the court ---------------------------------------------------------------------------------------------------
def figure(name, centre, ang, U, half, top, th, feet, c, G, vprof=None, strip=None):
    """Movable figure: a slab with yellow steel frame. U: positions along the length, half(u): half width,
    top(u): height of the top; vprof(v in 0..1) adds a cross profile (K2); feet: list of (u0, u1, v0, v1); strip: width of the steel
    along the side v = 0 when it is wider than elsewhere (K2, at the ground)."""
    ca, sa = math.cos(ang), math.sin(ang)
    W = lambda u, v: np.array([centre[0] + ca * u - sa * v, centre[1] + sa * u + ca * v])
    zg = float(G.z([centre])[0])
    vs = np.array([0, 0.5, 1.0]) if vprof is None else np.array(vprof[0])
    vz = np.zeros(len(vs)) if vprof is None else np.array(vprof[1])
    nu, nv = len(U), len(vs)
    if vprof is not None:
        wd = 2 * half(0.0)
        q = np.column_stack([vs * wd, vz])
        d = np.diff(q, axis=0)
        d /= np.linalg.norm(d, axis=1)[:, None]
        d = np.vstack([d[:1], d, d[-1:]])
        m = d[:-1] + d[1:]
        m /= np.linalg.norm(m, axis=1)[:, None]
        under = [(np.clip((a[0] + th * k[1]) / wd, 0, 1), a[1] - th * k[0]) for a, k in zip(q, m)]
        for j in range(1, len(q) - 2):                         # points closer than the plate is thick: their offsets would cross, so the
            a, b, da, db = q[j], q[j + 1], d[j], d[j + 2]      # lower corner is where the two undersides meet, split by 1 cm
            if np.linalg.norm(b - a) < th:
                A2 = np.array([[da[0], -db[0]], [da[1], -db[1]]])
                pa, pb = a + th * np.array([da[1], -da[0]]), b + th * np.array([db[1], -db[0]])
                x = pa + da * np.linalg.solve(A2, pb - pa)[0]
                under[j], under[j + 1] = [((x + e)[0] / wd, (x + e)[1]) for e in (-0.005 * da, 0.005 * db)]
        under[0], under[-1] = (min(th * m[0][1] / wd + 0.02, 0.2), 0.0), (1.0, vz[-1] - th)
    V = np.zeros((2 * nu * nv, 3))
    for i, u in enumerate(U):
        h = half(u)
        for j, t in enumerate(vs):
            z = top(u) if vprof is None else vz[j]
            p = W(u, -h + 2 * h * t)
            V[i * nv + j] = [*p, zg + max(z, 0.02)]
            if vprof is not None:                              # the plate keeps its thickness on the slope: the underside is offset square to it
                p, z = W(u, -h + 2 * h * under[j][0]), under[j][1] + th
            V[nu * nv + i * nv + j] = [*p, zg + max(z - th, 0.0) if z - th > 0.03 else zg - 0.01]
    N = nu * nv
    I = lambda i, j: i * nv + j
    F, MM = [], []
    for i in range(nu - 1):
        for j in range(nv - 1):
            F += [(I(i, j), I(i + 1, j), I(i + 1, j + 1), I(i, j + 1)),
                  (N + I(i, j), N + I(i, j + 1), N + I(i + 1, j + 1), N + I(i + 1, j))]
            MM += [0, 1]
    for i in range(nu - 1):
        for j in (0, nv - 1):
            F.append((I(i, j), N + I(i, j), N + I(i + 1, j), I(i + 1, j)))
            MM.append(1)
    for i in (0, nu - 1):
        for j in range(nv - 1):
            F.append((I(i, j), N + I(i, j), N + I(i, j + 1), I(i, j + 1)))
            MM.append(1)
    ob = make_mesh(f"{name}_Slab", V, F, ["k_top", "steel_yellow"], MM, c, mode="triangle_mesh")
    finish(ob)
    # steel frame on the top along the outline, 55 mm wide, and the dark joint between the steel and the concrete (fk_29)
    ring = [I(i, 0) for i in range(nu)] + [I(nu - 1, j) for j in range(1, nv)] + \
           [I(i, nv - 1) for i in range(nu - 2, -1, -1)] + [I(0, j) for j in range(nv - 2, 0, -1)]
    R = V[ring]
    pg = Polygon(R[:, :2])
    parts = []
    from scipy.interpolate import LinearNDInterpolator
    zt = LinearNDInterpolator(V[:N, :2], V[:N, 2])
    n = len(R)
    ctr = np.array(pg.centroid.coords[0])
    w = 0.055
    inn, seam = [], []
    wide = lambda a, b: strip if strip and a < nu and b < nu else w      # the first nu points of the ring are the side v = 0
    for k in range(n):
        p, q, r = R[k - 1, :2], R[k, :2], R[(k + 1) % n, :2]
        d1, d2 = (q - p) / np.linalg.norm(q - p), (r - q) / np.linalg.norm(r - q)
        n1, n2 = np.array([-d1[1], d1[0]]), np.array([-d2[1], d2[0]])
        if pg.exterior.is_ccw is False:
            n1, n2 = -n1, -n2
        w1, w2 = wide(k - 1 if k else n, k), wide(k, k + 1 if k + 1 < n else n)
        for L, e in ((inn, 0.0), (seam, 0.007)):
            A2 = np.array([n1, n2])
            t = np.linalg.solve(A2, [w1 + e, w2 + e]) if abs(np.linalg.det(A2)) > 0.05 else (n1 + n2) / np.linalg.norm(n1 + n2) * (max(w1, w2) + e)
            x = q + t
            z = zt(*x)
            L.append([*x, float(z) if np.isfinite(z) else R[k, 2]])
    up = np.array([0, 0, 0.003])
    F2 = [(k, (k + 1) % n, n + (k + 1) % n, n + k) for k in range(n)]
    F2 += [tuple(n + i for i in f) for f in F2]
    finish(make_mesh(f"{name}_Frame_Steel", np.vstack([R + up, np.array(inn) + up, np.array(seam) + up * 0.7]), F2, ["steel_yellow", "metal_dark"],
                     [0] * n + [1] * n, c, mode="none"))
    parts = []
    for u0, u1, v0, v1 in feet:
        um = (u0 + u1) / 2
        h = half(um)
        zz = (top(um) if vprof is None else float(np.interp((v0 + v1) / 2, vs, vz))) - th + 0.004
        q = [W(u0, -h + 2 * h * v0), W(u1, -h + 2 * h * v0), W(u1, -h + 2 * h * v1), W(u0, -h + 2 * h * v1)]
        v, f = prism(q, zg - 0.01, zg + zz)
        if vprof is None:                                      # the head of the foot follows the underside of the slab
            v = np.array(v, float)
            up = v[:, 2] > zg + 0.05
            v[up, 2] = [zg + top(float((x - centre[0]) * ca + (y - centre[1]) * sa)) - th + 0.004 for x, y in v[up, :2]]
        parts.append((v, f, 0))
        q = np.array(q)
        cc = q.mean(axis=0)
        v, f = prism(cc + (q - cc) * 1.08, zg - 0.014, zg + 0.012)
        parts.append((v, f, 0))
    if parts:
        V3, F3, M3 = merge(parts)
        make_mesh(f"{name}_Supports", V3, F3, ["steel_yellow"], M3, c, mode="convex_parts")
    return ob


def build_figures(G, c):
    """K1-K4 where they stand in the later videos (measure.json, K_later). They are moved around: in 2026 K4 stands at the corner of the court
    (first frame of the park's video t.me/park_mytishchi/10745, camera solved on the fence posts, the court lines and the edges of the asphalt); the other three were not seen in 2026."""
    where = {**M["K_later"], **(M["K_2026"] if PAINT == "2026" else {})}

    def frame(k):
        x, y, a, L, w = where[k]
        return np.array([x, y]), math.radians(a), L, w
    # K1: flat thin board on two feet, both long sides hollowed out in an arc. K1 and K2 were measured together with the cameras of fk_27
    # and fk_29 on nine photographs of 2021 (rest 1 px, +-2 cm): 3.28 x 0.74 m, 0.48 m in the middle, the whole top at 0.357 m
    q, a, L, w = frame("K1")
    U = np.linspace(-L / 2, L / 2, 25)
    figure("K1", q, a, U, lambda u: w / 2 - 0.13 * (1 - (2 * u / L) ** 2), lambda u: 0.357, 0.10,
           [(-0.90, -0.60, 0.18, 0.82), (0.60, 0.90, 0.18, 0.82)], c, G)
    # K2: level shelf 0.75 m wide on two feet, a sharp edge and a straight bank of 48 degrees down to the ground on the other side (fk_29);
    # the steel strip at the ground is twice as wide
    q, a, L, w = frame("K2")
    U = np.linspace(-L / 2, L / 2, 17)
    figure("K2", q, a, U, lambda u: w / 2, None, 0.095, [(-1.13, -0.83, 0.55, 0.82), (0.83, 1.13, 0.55, 0.82)], c, G,
           vprof=([0.0, 0.335, 0.362, 0.68, 1.0], [0.012, 0.442, 0.456, 0.456, 0.456]), strip=0.075)
    # K3: rounded kicker, an arch open below: a long straight run-up, a round crest, the far end goes down to the ground in a straight steep
    # slope (fk_27, fk_07, fk_05; on the ground 2.12 x 0.92 m)
    q, a, L, w = frame("K3")
    from scipy.interpolate import PchipInterpolator
    arch = PchipInterpolator([0, 0.06, 0.2, 0.4, 0.6, 0.72, 0.80, 0.86, 0.92, 1.0],
                             [0.02, 0.055, 0.145, 0.265, 0.37, 0.41, 0.415, 0.37, 0.26, 0.04])
    U = -L / 2 + L * (1 - np.concatenate([[1.0], np.linspace(1, 0.7, 12)[2:], np.linspace(0.7, 0, 13)[1:]]))      # the end piece is longer than the steel is wide
    figure("K3", q, a, U, lambda u: w / 2, lambda u: float(arch(np.clip((L / 2 - u) / L, 0, 1))), 0.085, [], c, G)
    # K4: long board on two feet, the blunt end rises to 0.58 m (v2_207 straight from above, v2_168, v2_123; heights from
    # the video of 2026)
    q, a, L, w = frame("K4")
    U = np.linspace(-L / 2, L / 2, 33)
    rise = PchipInterpolator([-1.6, -0.5, 0.3, 0.55, 0.765, 0.98, 1.24, 1.6], [0.30, 0.31, 0.322, 0.347, 0.388, 0.460, 0.542, 0.588])
    figure("K4", q, a, U, lambda u: w / 2 + 0.03 * u / L, lambda u: float(rise(u)), 0.09,
           [(-0.955, -0.625, 0.23, 0.77), (0.585, 0.915, 0.23, 0.77)], c, G)


# ---- fences and wall cap ----------------------------------------------------------------------------------------------------
def fence(name, P, c, posts, h=1.19, gap=0.163):
    """Black welded fence over a 3D line, posts = distances along it. Measured on the photos: the top rail 1.19 m and the
    posts 1.24 m over the concrete, the lower rail at 0.10 m, bars every 0.16 m (8 between the posts at a step of 1.47 m,
    7 at 1.31 m; v2_000, 2026 frames). There are no posts at the corners, the rails simply turn there, and the rails follow
    the bends of the wall top inside a panel (v2_000)."""
    P = np.asarray(P, float)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))])
    at = lambda t: np.array([np.interp(t, s, P[:, k]) for k in range(3)])
    end = float(s[-1])
    # rails: only the points of the line where it really bends
    keep = {0, len(P) - 1}

    def split(i, j):
        if j - i < 2:
            return
        t = (s[i + 1:j] - s[i]) / (s[j] - s[i])
        d = np.linalg.norm(P[i + 1:j] - (P[i] + (P[j] - P[i]) * t[:, None]), axis=1)
        k = int(np.argmax(d))
        if d[k] > 0.012:
            keep.add(i + 1 + k)
            split(i, i + 1 + k)
            split(i + 1 + k, j)
    split(0, len(P) - 1)
    keep = sorted(keep)
    parts, cp = [], []

    def sweep(z, wy, wz):
        """Flat bar along the kept points, mitred at the corners."""
        Q = P[keep]
        d = np.diff(Q[:, :2], axis=0)
        d /= np.linalg.norm(d, axis=1)[:, None]
        nr = np.column_stack([-d[:, 1], d[:, 0]])
        m = np.vstack([nr[:1], nr[:-1] + nr[1:], nr[-1:]])
        m[1:-1] /= np.maximum((m[1:-1] ** 2).sum(1)[:, None] / 2, 1e-6)
        V = []
        for q, k in zip(Q, m):
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                V.append([*(q[:2] + k * a * wy / 2), q[2] + z + b * wz / 2])
        F = [(0, 3, 2, 1), tuple(len(V) - 4 + i for i in range(4))]
        for i in range(len(Q) - 1):
            for a in range(4):
                b = (a + 1) % 4
                F.append((4 * i + a, 4 * i + b, 4 * i + 4 + b, 4 * i + 4 + a))
        parts.append((np.array(V), F, 0))
    sweep(0.10, 0.04, 0.012)
    sweep(h - 0.006, 0.04, 0.012)
    dirs = lambda t: at(min(t + 0.03, end))[:2] - at(max(t - 0.03, 0))[:2]
    for t in posts:
        q = at(t)
        d = dirs(t)
        rot = math.atan2(d[1], d[0])
        u, w = np.array([math.cos(rot), math.sin(rot)]), np.array([-math.sin(rot), math.cos(rot)])
        for bx in ((q[2] - 0.03, 0.06, 0.06, h + 0.07), (q[2] + h + 0.04, 0.066, 0.066, 0.012), (q[2], 0.12, 0.12, 0.010)):
            parts.append((*box(q[0], q[1], bx[0], bx[1], bx[2], bx[3], rot), 0))
        for sx in (-1, 1):                                       # bolts of the base plate and the clamps of the rails (thumb)
            for sy in (-1, 1):
                b = q[:2] + u * sx * 0.045 + w * sy * 0.045
                parts.append((*box(b[0], b[1], q[2] + 0.010, 0.018, 0.018, 0.012, rot), 0))
            if 0.05 < t + sx * 0.05 < end - 0.05:
                for zr in (0.10, h - 0.006):
                    b = q[:2] + u * sx * 0.042
                    parts.append((*box(b[0], b[1], q[2] + zr - 0.02, 0.026, 0.034, 0.04, rot), 0))
    # bars: whole number of gaps between the posts, and from the last post to a corner or to the end of the fence
    cor = [s[i] for i in range(1, len(P) - 1)
           if abs(np.cross([*(P[i] - P[i - 1])[:2], 0], [*(P[i + 1] - P[i])[:2], 0])[2])
           > 0.3 * np.linalg.norm((P[i] - P[i - 1])[:2]) * np.linalg.norm((P[i + 1] - P[i])[:2])]
    stops = sorted([(t, True) for t in posts] + [(t, False) for t in cor + [0.0, end] if min(abs(t - p) for p in posts) > 0.06])
    bars = [t for t, isp in stops if not isp]
    for (a, _), (b, _) in zip(stops[:-1], stops[1:]):
        n = max(1, int(round((b - a) / gap)))
        bars += list(np.linspace(a, b, n + 1)[1:-1])
    for t in bars:
        q = at(min(max(t, 0.008), end - 0.008))
        d = dirs(t)
        parts.append((*box(q[0], q[1], q[2] + 0.10, 0.016, 0.016, h - 0.105, math.atan2(d[1], d[0])), 0))
    # collision: one thin plate for every straight run of the rails
    for i, j in zip(keep[:-1], keep[1:]):
        a, b = P[i], P[j]
        n = max(1, int(math.ceil((s[j] - s[i]) / 3.0)))
        for k in range(n):
            p, q = a + (b - a) * k / n, a + (b - a) * (k + 1) / n
            L = float(np.linalg.norm((q - p)[:2]))
            rot = math.atan2(q[1] - p[1], q[0] - p[0])
            m = (p + q) / 2
            v, f = box(m[0], m[1], 0.0, L, 0.05, 1.0, rot)
            v = np.asarray(v, float)
            r = np.clip(((v[:, :2] - p[:2]) @ (q - p)[:2]) / L ** 2, 0, 1)
            v[:, 2] = p[2] + (q[2] - p[2]) * r + np.where(v[:, 2] > 0.5, h + 0.05, -0.02)
            cp.append((v, f, 0))
    V, F, MM = merge(parts)
    make_mesh(f"{name}_Fence_Render", V, F, ["metal_dark"], MM, c, mode="none")
    V, F, MM = merge(cp)
    make_mesh(f"{name}_Fence_Collision", V, F, ["invisible"], MM, c, mode="convex_parts")


def build_fences(res, G, c):
    f1 = np.array(M["F1"], float)
    x1 = M["deckD"][0][0] - 0.10
    # the slab goes round the corner at the canopy and stands 9 cm out on that side (z4)
    P = dens(np.vstack([[[x1, f1[0, 1] + 0.06, f1[0, 2]], [f1[0, 0], f1[0, 1] + 0.06, f1[0, 2]]], f1[1:]]), 0.25)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))])
    P[:, 2] = [np.average(P[:, 2], weights=np.exp(-0.5 * ((s - t) / 0.12) ** 2)) for t in s]
    d = np.diff(P[:, :2], axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    nr = np.column_stack([-d[:, 1], d[:, 0]])                    # to the left of the line = the deck side
    n = np.vstack([nr[:1], nr[:-1] + nr[1:], nr[-1:]])
    n[1:-1] /= ((n[1:-1] ** 2).sum(1) / 2)[:, None]              # mitred corners
    # coping slab of the wall: the painted face stands 3 cm out of the wall and is 13 cm high (thumb, 2026 frames), the top is
    # light concrete
    prof = [(-0.030, 0.030), (0.20, 0.030), (0.20, -0.06), (0.002, -0.06), (0.002, -0.100), (-0.030, -0.100)]
    k = len(prof)
    V = np.array([[*(p[:2] + nn * a), p[2] + b] for p, nn in zip(P, n) for a, b in prof])
    F, MI, uv = [], [], []
    off = s[int(np.argmin(np.linalg.norm(P[:, :2] - f1[1, :2], axis=1)))]
    for i in range(len(P) - 1):
        for j in range(k):
            a, b = i * k + j, i * k + (j + 1) % k
            q = (a, b, b + k, a + k)
            F.append(q)
            face = j == k - 1                                    # the front edge carries the paint of the wall
            MI.append(1 if face else 0)
            if face:
                st = np.array([s[i], s[i], s[i + 1], s[i + 1]]) - off
                u_, ok = wall16.wall_uv(st, V[list(q), 2])
                uv += list(u_)
            else:
                uv += [[(s[i + (v >= (i + 1) * k)]) / 2.0, prof[v % k][0] / 2.0 + prof[v % k][1] / 2.0] for v in q]
    for e, r in ((0, range(k)), ((len(P) - 1) * k, reversed(range(k)))):
        q = tuple(e + j for j in r)
        F.append(q)
        MI.append(0)
        uv += [[prof[v % k][0] / 2.0, prof[v % k][1] / 2.0] for v in q]
    ob = make_mesh("F1_Wall_Cap", V, F, ["concrete_wall", "wall_cap"], MI, c, mode="triangle_mesh", uv=np.array(uv))
    line = np.column_stack([P[:, :2] + n * 0.07, P[:, 2] + 0.03])
    # the corner at the canopy: the fence goes on along the north side to the lower deck without a post at the corner (z4)
    dd = np.array(M["deckD"], float)
    line = line[int(np.argmin(np.linalg.norm(P[:, :2] - [f1[0, 0], f1[0, 1] + 0.06], axis=1))):]
    north = np.array([[x1, f1[0, 1] - 0.07, 1.83], [line[0, 0], f1[0, 1] - 0.07, 1.83]])
    turn = np.array([[f1[-1, 0] - 0.08, 2.60, 1.83]])            # and at the far end round the corner to the lip of Q3 (v1_050, v2_129)
    line[0, 1] = north[1, 1]
    line[-1, 0] = turn[0, 0]
    turn[0, 2] = line[-1, 2]
    # posts found on ten aerial photos (spread 3 cm); distances in measure.json count from the canopy corner
    L2 = LineString(line[:, :2])
    on = lambda t: float(L2.project(Point(np.interp(t + off, s, P[:, 0]), np.interp(t + off, s, P[:, 1]))))
    can = [float(L2.project(Point(-0.3, 34.20 - 1.475 * i))) for i in range(6)]
    full = np.vstack([dens(north, 0.25)[:-1], line, dens(np.vstack([line[-1:], turn]), 0.25)[1:]])
    L0 = float(np.linalg.norm(north[1, :2] - north[0, :2]))
    LE = L0 + float(np.linalg.norm(np.diff(line[:, :2], axis=0), axis=1).sum())
    posts = [0.03] + [L0 + t for t in can] + [L0 + on(t) for t in M["F1_posts"]] + [LE + y - line[-1, 1] for y in (1.17, 2.52)]
    fence("F1", full, c, posts)
    # lower deck D, seven posts (v1_118, fk_sajt_07)
    fence("F1D", np.array([[dd[0, 0] + 0.02, dd[0, 1] - 0.14, 1.28], [dd[1, 0] - 0.05, M["D_wall"][0][1] - 0.14, 1.28]]), c,
          [0.04 + 1.375 * i for i in range(7)])
    # lower shelf: eight posts and one panel round the south corner (v1_050, fk_03, fk_sajt_09)
    f2 = np.array(M["F2"], float)
    x, y1 = f2[0, 0] - 0.09, f2[1, 1] + 0.09
    fence("F2", np.array([[x, f2[0, 1] - 0.10, 1.06], [x, y1, 1.06], [x - 1.32, y1, 1.06]]), c,
          [0.05] + [f2[0, 1] - 0.10 - (y1 + 1.475 * i) for i in range(6, -1, -1)] + [f2[0, 1] - 0.10 - y1 + 1.29])
    f3 = np.array(M["C1_fence"], float)
    # 0.12 m from the edge towards the bank, seven posts
    L3 = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(f3[:, :2], axis=0), axis=1))])
    fence("F3", f3, c, [0.03] + [float(t) for t in L3[1:-1]] + [float(L3[-1]) - 0.03])


# ---- basketball, canopy, benches, boards, lamps ------------------------------------------------------------------------------
def court_frame():
    q = np.array(M["court"])[:, :2]
    A, B, D = q[2], q[3], q[1]
    uB, uD = (B - A) / np.linalg.norm(B - A), (D - A) / np.linalg.norm(D - A)
    return A, uB, uD, np.linalg.norm(B - A), np.linalg.norm(D - A)


def build_basket(c):
    A, uB, uD, LB, LD = court_frame()
    at = lambda x, y: A + uB * x + uD * y                     # x along the wall, y away from it
    HB = M["hoop"]                                            # solved from eight photos together (rest under 2 px): fk_01, s05, s07-s10, v2_123, v2_126
    x0, dz = HB["along"], HB["ring_z"] - 3.05
    base = HB["ring"] - 1.575                                 # the plane of the board is 0.405 m behind the centre of the ring
    post, pz = at(x0, HB["post"]), HB["post_top"]
    rot = math.atan2(uB[1], uB[0])
    parts = []
    v, f = box(*post, -0.05, 0.16, 0.16, pz + 0.05, rot)
    parts.append((v, f, 0))
    v, f = box(*post, 0.0, 0.40, 0.40, 0.02, rot)
    parts.append((v, f, 0))
    V, F, MM = merge(parts)
    make_mesh("H2_Basket_Post", V, F, ["metal_dark"], MM, c, mode="convex_parts")
    # arm: from the clamp at 2.35 m obliquely up to the board
    brd = at(x0, base + 1.575 - 0.375 - 0.03)                  # plane of the board
    hub = np.array([*at(x0, base + 1.575 - 0.375 - 0.18), 3.08 + dz])
    parts = []
    a = np.array([*post, pz - 0.20])
    d = hub - a
    n = np.cross(d, [*uB, 0])
    n /= np.linalg.norm(n)
    for s in (0,):
        w, t = np.array([*uB, 0]) * 0.055, n * 0.07
        V = np.array([a - w - t, a + w - t, a + w + t, a - w + t, hub - w - t, hub + w - t, hub + w + t, hub - w + t])
        F = [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
        parts.append((V, F, 0))
    for sx in (-0.86, 0.86):                                   # braces to the upper corners of the board
        q = a + d * 0.13                                        # they start on the arm and hold the frame under its top bar (thumb, v1_064, v2_144)
        v, f = tube([[*(q[:2] + uB * np.sign(sx) * 0.05), q[2] + 0.05], [*at(x0 + sx, base + 1.575 - 0.375 - 0.035), 3.90 + dz]], 0.009, 6)
        parts.append((v, f, 0))
    v, f = box(*post, pz - 0.30, 0.20, 0.20, 0.20, rot)             # clamp of the arm
    parts.append((v, f, 0))
    p = at(x0, base + 1.575 - 0.375 - 0.115)
    v, f = box(p[0], p[1], 2.99 + dz, 0.24, 0.13, 0.17, rot)         # head plate behind the board
    parts.append((v, f, 0))
    V, F, MM = merge(parts)
    finish(make_mesh("H2_Basket_Arm", V, F, ["metal_dark"], MM, c, mode="none"))
    # clear board: white frame, shooter square; the clear sheet itself is only a collision plate
    bw, bh, z0 = 1.80, 1.05, 2.88 + dz
    parts = []

    def seg(cu, cz, su, sz, th=0.03, off=0.0):
        p = brd + uB * cu + uD * off
        v_, f_ = box(p[0], p[1], z0 + cz, su, th, sz, rot)
        parts.append((v_, f_, 0))
    fw = 0.05
    seg(0, 0, bw, fw); seg(0, bh - fw, bw, fw)
    seg(-bw / 2 + fw / 2, 0, fw, bh); seg(bw / 2 - fw / 2, 0, fw, bh)
    for cu in (-0.37, 0.37):
        seg(cu, 0.0, 0.035, bh, 0.02, -0.02)
    seg(0, 0.13, 0.74, 0.07, 0.02, -0.021)                       # cross plate that carries the ring (v1_112)
    seg(0, 0.15, 0.59, fw, 0.008, 0.012); seg(0, 0.55, 0.59, fw, 0.008, 0.012)
    seg(-0.27, 0.15, fw, 0.45, 0.008, 0.012); seg(0.27, 0.15, fw, 0.45, 0.008, 0.012)
    V, F, MM = merge(parts)
    make_mesh("H3_Backboard", V, F, ["white"], MM, c, mode="none")
    v, f = box(brd[0], brd[1], z0, bw, 0.03, bh, rot)
    make_mesh("H3_Backboard_Collision", v, f, ["invisible"], collection=c, mode="hull")
    ring = at(x0, base + 1.575)
    r = 0.2285
    parts = []
    pts = [(*(ring + uB * r * math.cos(t) + uD * r * math.sin(t)), 3.05 + dz) for t in np.linspace(0, 2 * math.pi, 33)]
    v, f = tube(pts, 0.010, 8, cap=False)
    parts.append((v, f, 0))
    p = at(x0, base + 1.575 - r - 0.06)
    v, f = box(p[0], p[1], 2.90 + dz, 0.16, 0.14, 0.15, rot)
    parts.append((v, f, 0))
    V, F, MM = merge(parts)
    make_mesh("H4_Ring", V, F, ["ring_red"], MM, c, mode="none")
    parts = []
    n = 12
    for k in range(n):                                          # net: two families of crossing cords
        for sg in (1, -1):
            pts = []
            for i, t in enumerate(np.linspace(0, 1, 5)):
                an = 2 * math.pi * (k / n + sg * t * 0.18)
                rr = r * (1 - 0.42 * t)
                pts.append((*(ring + uB * rr * math.cos(an) + uD * rr * math.sin(an)), 3.045 + dz - 0.42 * t))
            v, f = tube(pts, 0.0035, 4, cap=False)
            parts.append((v, f, 0))
    V, F, MM = merge(parts)
    make_mesh("H4_Net", V, F, ["white"], MM, c, mode="none")


def build_canopy(c):
    """Shelter by the wall, measured on six aerial photos (rest 1 px) and two press photos of 2026: three black frames with V-shaped legs,
    three purlins, a thin flat sheet of clouded plastic with its upper side at 2.40 m, bolts, a brown-red slatted bench, a slatted bin at each end."""
    x0, x1, y0, y1 = -3.10, -1.02, 26.48, 32.97                  # edges of the roof
    zt = lambda x: 2.37 + 0.04 * (x - x0) / (x1 - x0)            # a little higher at the wall
    frames = (26.53, 29.45, 32.38)
    parts = []

    def bar(p, q, wx, wy):
        V = [[r[0] + dx, r[1] + dy, r[2]] for r in (p, q) for dx, dy in ((-wx, -wy), (wx, -wy), (wx, wy), (-wx, wy))]
        parts.append((np.array(V), [(3, 2, 1, 0), (4, 5, 6, 7)] + [(i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i) for i in range(4)], 0))
    for y in frames:
        bar((-1.75, y, -0.03), (-2.27, y, 2.27), 0.06, 0.05)          # front leg leans over the path, back leg to the wall
        bar((-1.45, y, -0.03), (-1.08, y, 2.27), 0.06, 0.05)
        parts.append((*box((x0 + x1) / 2, y, 2.26, x1 - x0 + 0.02, 0.10, 0.09), 0))
        parts.append((*box(-1.60, y, 0.35, 0.50, 0.05, 0.06), 0))     # carrier of the bench
    V, F, MM = merge(parts)
    finish(make_mesh("H5_Canopy_Frame", V, F, ["metal_dark"], MM, c, mode="convex_parts"))
    parts = [(*box(x, (frames[0] + frames[2]) / 2, 2.262, 0.06, frames[2] - frames[0] - 0.1, zt(x) - 0.016 - 2.262 + 0.002), 0)
             for x in (-2.65, -1.90, -1.12)]                     # up to the sheet
    parts += [(*box(x, (frames[0] + frames[2]) / 2, 0.355, 0.05, frames[2] - frames[0] - 0.05, 0.05), 0) for x in (-1.78, -1.42)]
    V, F, MM = merge(parts)
    make_mesh("H5_Canopy_Beams", V, F, ["metal_dark"], MM, c, mode="none")
    V = np.array([[x, y, zt(x) - d] for d in (0.016, 0.0) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))])      # flat plastic sheet
    F = [(3, 2, 1, 0), (4, 5, 6, 7)] + [(i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i) for i in range(4)]
    uv = [[(V[i][0] - x0) / (x1 - x0), (V[i][1] - y0) / (y1 - y0)] if len({round(V[j][2], 3) for j in q}) < 3 and abs(np.ptp([V[j][0] for j in q])) > 1 and
           abs(np.ptp([V[j][1] for j in q])) > 1 else [0.02 + 0.96 * (V[i][0] - x0) / (x1 - x0), 0.02 + 0.96 * (V[i][1] - y0) / (y1 - y0) + (V[i][2] - 2.38) * 0.15] for q in F for i in q]
    make_mesh("H5_Canopy_Roof", V, F, ["roof_beige"], collection=c, uv=np.array(uv), mode="hull")
    parts = []                                                   # bolts through the cross beams, four between the purlins
    for y in frames:
        for sd in (-1, 1):
            for m in (-2.27, -1.51):
                for dx in (-0.135, -0.045, 0.045, 0.135):
                    parts.append((*tube([[m + dx, y + sd * 0.049, 2.325], [m + dx, y + sd * 0.064, 2.325]], 0.015, 6), 0))
    V, F, MM = merge(parts)
    make_mesh("H5_Canopy_Bolts", V, F, ["metal_dark"], MM, c, mode="none")
    B = []
    for a, b in zip(frames, frames[1:]):                         # 21 boards in each bay, laid across
        t = np.linspace(a + 0.05, b - 0.05, 22)
        B += [((-1.60, (p + q) / 2, 0.405, 0.52, q - p - 0.008, 0.045), 0) for p, q in zip(t, t[1:])]
    planks("H5_Bench_Wood", B, "wood_red", c, mode="none")
    v, f = box(-1.60, (frames[0] + frames[2]) / 2, 0.30, 0.52, frames[2] - frames[0], 0.15)
    make_mesh("H5_Bench_Collision", v, f, ["invisible"], collection=c, mode="hull")
    for i, (x, y) in enumerate(((-1.55, 26.15), (-1.54, 32.88))):    # litter bins: black frame, brown-red slats on all sides, a black bag folded over the rim
        parts = [(*box(x + a_, y + b_, 0.0, 0.035, 0.035, 0.74), 0) for a_ in (-0.195, 0.195) for b_ in (-0.195, 0.195)]
        parts += [(*box(x, y + b_, h, 0.355, 0.025, 0.03), 0) for b_ in (-0.195, 0.195) for h in (0.06, 0.71)]
        parts += [(*box(x + a_, y, h, 0.025, 0.355, 0.03), 0) for a_ in (-0.195, 0.195) for h in (0.06, 0.71)]
        sq = lambda h, z: [(x - h, y - h, z), (x + h, y - h, z), (x + h, y + h, z), (x - h, y + h, z)]
        V = np.array(sq(0.183, 0.08) + sq(0.183, 0.775) + sq(0.150, 0.775) + sq(0.140, 0.30))
        parts.append((V, [(3, 2, 1, 0)] + [(4 * r + k, 4 * r + (k + 1) % 4, 4 * r + 4 + (k + 1) % 4, 4 * r + 4 + k) for r in range(3) for k in range(4)] + [(12, 13, 14, 15)], 1))
        V, F, MM = merge(parts)
        make_mesh(f"H5_Bin_{i + 1}_Frame", V, F, ["metal_dark", "bin_bag"], MM, c, mode="none")
        t = np.linspace(-0.133, 0.133, 4)
        planks(f"H5_Bin_{i + 1}_Slats", [((x + dx, y + dy, 0.085, 0.018, 0.076, 0.630), 2) for dx in (-0.192, 0.192) for dy in t] +
               [((x + dx, y + dy, 0.085, 0.076, 0.018, 0.630), 2) for dy in (-0.192, 0.192) for dx in t], "wood_red", c, mode="none")
        v, f = box(x, y, 0.0, 0.42, 0.42, 0.76)
        make_mesh(f"H5_Bin_{i + 1}_Collision", v, f, ["invisible"], collection=c, mode="hull")


def build_bench_d1(res, G, c):
    """Wooden end of the upper deck above the bank D (v2_045, v1_118): boards along the length that lie on the concrete, almost level with
    it, and three boards in front of the step. The bank starts where the boards end, so no wood runs into the concrete."""
    q = np.array(M["D1_bench"], float)
    y0, y1 = q[:, 1].min(), float(M["D_wall"][0][1]) - 0.06                     # up to the corner of the fence (v1_118)
    x0 = max(q[:, 0].min(), -0.05)
    dw = np.array(M["D_wall"], float)
    xf = lambda y: float(np.interp(-y, -dw[:, 1], dw[:, 0]))         # face of the step
    off = 0.040                                                      # the seat ends flush with the boards below it (v1_118)
    n = 9
    top = max(float(np.nanmax(G.z([[x, y] for x in np.linspace(x0, xf(y) - 0.02, 5)], prefer="deckW"))) for y in np.linspace(y0 + .02, y1 - .02, 7))
    x1 = (xf(y0) + xf(y1)) / 2
    rot = math.atan2(xf(y0) - xf(y1), y1 - y0)                       # the step is not quite parallel to the axis
    w = (x1 + off - x0) / n
    L = y1 - y0
    planks("D1_Bench_Wood", [((x0 + w * (k + 0.5), (y0 + y1) / 2, top + 0.004, w - 0.012, L, 0.040, rot * (k + 1) / n), 1) for k in range(n)], "wood_deck", c)
    ym = np.linspace(y0, y1, 9)
    low = float(np.nanmax(G.z([[xf(y) + 0.06, y] for y in ym], prefer="deckD"))) + 0.018          # above the highest place of the lower deck
    h = (top + 0.002 - low - 0.022) / 3
    z = [low, low + h + 0.022, low + 2 * h + 0.022]                                     # a dark gap above the lowest board
    planks("D1_Front_Boards", [((x1 + 0.019, (y0 + y1) / 2, q_, 0.032, L, h - 0.010, rot), 1) for q_ in z], "wood_dark", c, mode="none")


def build_furniture(res, G, c):
    gz = lambda p: float(np.nan_to_num(G.z([p[:2]])[0]))
    # path benches: grey concrete end blocks, brown slats (v1_092, v2_060)
    for i, (a, b) in enumerate(M["benches"]):
        a, b = np.array(a[:2], float), np.array(b[:2], float)
        z = gz((a + b) / 2)
        mid, d = (a + b) / 2, (b - a) / np.linalg.norm(b - a)
        L = np.linalg.norm(b - a)
        rot = math.atan2(d[1], d[0])
        n = np.array([-d[1], d[0]])
        parts = []
        for s in (-1, 1):
            p = mid + d * s * (L / 2 - 0.10)
            v, f = box(p[0], p[1], z - 0.03, 0.20, 0.50, 0.48, rot)
            parts.append((v, f, 0))
        V, F, MM = merge(parts)
        make_mesh(f"Bench_{i + 1:02d}_Ends", V, F, ["bench_grey"], MM, c, mode="convex_parts")
        planks(f"Bench_{i + 1:02d}_Seat", [((*(mid + n * t), z + 0.40, L - 0.398, 0.108, 0.045, rot), 0) for t in (-0.18, -0.06, 0.06, 0.18)],
               "wood", c)
    # benches at the court: seat and back rest of light weathered planks on dark steel feet
    ctr = np.array(M["court"])[:, :2].mean(axis=0)
    for i, (a, b) in enumerate(M["benches_back"]):
        a, b = np.array(a, float), np.array(b, float)
        mid, d = (a + b) / 2, (b - a) / np.linalg.norm(b - a)
        z, L, rot = gz(mid), np.linalg.norm(b - a), math.atan2(d[1], d[0])
        n = np.array([-d[1], d[0]])
        n = -n if n @ (ctr - mid) > 0 else n                        # towards the back
        parts = []
        for s in (-1, 1):
            p = mid + d * s * (L / 2 - 0.22)
            for (o, w, h0, h) in ((0.0, 0.46, 0.0, 0.05), (0.0, 0.40, 0.38, 0.04), (-0.14, 0.06, 0.0, 0.40), (0.20, 0.06, 0.0, 0.86)):
                q = p + n * o
                v, f = box(q[0], q[1], z + h0 - (0.03 if h0 == 0 else 0), 0.06, w, h, rot)
                parts.append((v, f, 0))
        V, F, MM = merge(parts)
        make_mesh(f"CourtBench_{i + 1}_Frame", V, F, ["metal_dark"], MM, c, mode="none")
        planks(f"CourtBench_{i + 1}_Planks", [((*(mid + n * t), z + 0.42, L, 0.11, 0.04, rot), 0) for t in (-0.16, -0.03, 0.10)] +
               [((*(mid + n * 0.155), z + h, L, 0.035, 0.12, rot), 0) for h in (0.56, 0.73)], "wood_light", c, mode="none")
        for k, (o, w, h) in enumerate(((0.0, 0.46, 0.46), (0.19, 0.08, 0.86))):
            q = mid + n * o
            v, f = box(q[0], q[1], z, L, w, h, rot)
            make_mesh(f"CourtBench_{i + 1}_Collision_{k + 1}", v, f, ["invisible"], collection=c, mode="hull")
    for i, p in enumerate(M["bins"]):
        if np.hypot(p[0] + 2.42, p[1] - 26.45) < 0.1:              # stands with the shelter now (build_canopy)
            continue
        z = gz(p)
        # grey concrete, a little wider at the top, corners cut, a light slab with the opening on it (v1_092, v2_060, v1_100)
        ring = lambda h, k, q: np.array([(p[0] + x * h, p[1] + y * h, z + k) for x, y in ((-1, -1 + q), (-1 + q, -1), (1 - q, -1), (1, -1 + q), (1, 1 - q), (1 - q, 1), (-1 + q, 1), (-1, 1 - q))])
        rows = [(0.225, -0.02, 0.24), (0.25, 0.57, 0.24), (0.27, 0.57, 0.20), (0.27, 0.62, 0.20), (0.175, 0.62, 0.20), (0.165, 0.44, 0.20)]
        V = np.vstack([ring(*q) for q in rows])
        F = [(8 * a_ + k, 8 * a_ + (k + 1) % 8, 8 * a_ + 8 + (k + 1) % 8, 8 * a_ + 8 + k) for a_ in range(5) for k in range(8)] + [tuple(range(40, 48)), tuple(range(7, -1, -1))]
        MM = [0] * 8 + [2] * 24 + [1] * 9 + [0]
        make_mesh(f"Bin_{i + 1:02d}", V, F, ["bench_grey", "metal_dark", "concrete_wall"], MM, c, mode="hull")
    # white serpentine bike racks (fk_28, v2_045: 0.40 m from loop to loop): one tube, nine tall loops, the low bends alternately on both sides
    for i, (a, b) in enumerate(M["racks"]):
        a, b = np.array(a[:2], float), np.array(b[:2], float)
        d = (b - a) / np.linalg.norm(b - a)
        n = np.array([-d[1], d[0]])
        L = np.linalg.norm(b - a)
        z = gz((a + b) / 2)
        N = 9
        pts = []
        st = L / (2 * N)
        lean = 0.16
        hr = 0.80
        for k in range(2 * N):                                    # legs leaning alternately to both sides
            s0 = (k + 0.5) * st
            up = k % 2 == 0
            sd = 1 if (k // 2) % 2 == 0 else -1
            for zz in np.linspace(0.16, hr - 0.10, 5) if up else np.linspace(hr - 0.10, 0.16, 5):
                pts.append([*(a + d * s0 + n * lean * (1 - (zz - 0.16) / (hr - 0.26)) * sd), z + zz])
            if k < 2 * N - 1:
                for t in np.linspace(0, math.pi, 8)[1:-1]:
                    q = a + d * (s0 + st / 2 - math.cos(t) * st / 2)
                    pts.append([*(q + n * (0.0 if up else lean * sd * math.cos(t))), z + ((hr - 0.10 + 0.10 * math.sin(t)) if up else (0.16 - 0.13 * math.sin(t)))])
        pts[0] = [pts[0][0], pts[0][1], z]
        pts[-1] = [pts[-1][0], pts[-1][1], z]
        v, f = tube(pts, 0.024, 10)
        make_mesh(f"BikeRack_{i + 1}", v, f, ["white"], collection=c, mode="none", smooth_angle=60)
        m = (a + b) / 2
        v, f = box(m[0], m[1], z, L, 0.34, 0.80, math.atan2(d[1], d[0]))
        make_mesh(f"BikeRack_{i + 1}_Collision", v, f, ["invisible"], collection=c, mode="hull")
    # information boards: black frame on two posts, the rules on the park side
    # white notice board on two low legs at the lawn and the grey cabinet by the lamp (v2_045, v2_123, v1_112, v1_034);
    # nobody can tell from the photographs what they are, so the map does without them since QA21
    for i, (p, face) in enumerate(M.get("signs", []) if ENV == "full" else []):
        p, face = np.array(p, float), np.array(face, float)
        face /= np.linalg.norm(face)
        d = np.array([-face[1], face[0]])
        z, rot = gz(p), math.atan2(d[1], d[0])
        parts = [(*box(*(p + d * t), z - 0.05, 0.05, 0.05, 0.85, rot), 0) for t in (-0.2, 0.2)]
        parts.append((*box(p[0], p[1], z + 0.72, 0.62, 0.05, 0.88, rot), 1))
        V, F, MM = merge(parts)
        make_mesh(f"Sign_{i + 1}", V, F, ["bench_grey", "white"], MM, c, mode="hull")
        q = np.array([*(p + face * 0.029), 0.0])
        V = np.array([q + [*(d * a), z + h] for a, h in ((0.30, 0.735), (-0.30, 0.735), (-0.30, 1.585), (0.30, 1.585))])
        f, uv = (0, 1, 2, 3), np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
        if np.cross(V[1] - V[0], V[2] - V[0])[:2] @ face < 0:
            f, uv = (3, 2, 1, 0), np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float)
        make_mesh(f"Sign_{i + 1}_Sheet", V, [f], ["sign_sheet"], collection=c, uv=uv, mode="none")
    for i, p in enumerate(M.get("cabinets", []) if ENV == "full" else []):
        z = gz(p)
        parts = [(*box(p[0], p[1], z - 0.02, 0.46, 0.46, 0.70), 0), (*box(p[0], p[1], z + 0.68, 0.50, 0.50, 0.28), 1)]
        V, F, MM = merge(parts)
        make_mesh(f"Cabinet_{i + 1}", V, F, ["bench_grey", "white"], MM, c, mode="hull")
    for i, (p, face) in enumerate(M["boards"]):
        p, face = np.array(p, float), np.array(face, float)
        face /= np.linalg.norm(face)
        d = np.array([-face[1], face[0]])
        z = gz(p)
        rot = math.atan2(d[1], d[0])
        parts = []
        for s in (-1, 1):
            q = p + d * s * 0.52
            v, f = box(q[0], q[1], z - 0.05, 0.08, 0.08, 2.15, rot)
            parts.append((v, f, 0))
        v, f = box(p[0], p[1], z + 0.42, 0.98, 0.05, 1.62, rot)
        parts.append((v, f, 0))
        V, F, MM = merge(parts)
        make_mesh(f"Board_{i + 1}_Frame", V, F, ["metal_dark"], MM, c, mode="convex_parts")
        q = p + face * 0.029
        l, h0, h1 = 0.46, z + 0.46, z + 2.00
        V = np.array([[*(q + d * l), h0], [*(q - d * l), h0], [*(q - d * l), h1], [*(q + d * l), h1]])
        f = (0, 1, 2, 3)
        nn = np.cross(V[1] - V[0], V[2] - V[0])[:2]
        uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
        if nn @ face < 0:
            f, uv = (3, 2, 1, 0), uv[::-1]
            uv = np.column_stack([1 - uv[:, 0], uv[:, 1]])
        make_mesh(f"Board_{i + 1}_Sheet", V, [f], ["board_rules"], [0], c, uv=uv, mode="none")
    # lamp masts: black tube, three round floodlights at two levels (fk_29, fk_34)
    for i, l in enumerate(M["lamp_masts"]):
        p, H, a0 = np.array(l[:2]), l[2], l[3]
        z = gz(p)
        parts = []
        v, f = tube([[*p, z - 0.1], [*p, z + H * 0.45]], 0.095, 14)
        parts.append((v, f, 0))
        v, f = tube([[*p, z + H * 0.45], [*p, z + H]], 0.05, 12)
        parts.append((v, f, 0))
        # foot: square plate with cut corners and four bolts on a block that tapers to the ground (W-Kjjj8rotg_thumb)
        ca, sa = math.cos(-0.785), math.sin(-0.785)                 # in line with the wall
        sq = lambda r_, k: np.array([(r_, k), (k, r_), (-k, r_), (-r_, k), (-r_, -k), (-k, -r_), (k, -r_), (r_, -k)]) @ np.array([[ca, sa], [-sa, ca]]) + p
        for lo_, hi_, za, zb in ((sq(.125, .115), sq(.150, .140), -.03, .100), (sq(.170, .135), sq(.170, .135), .100, .126)):
            v = np.vstack([np.column_stack([lo_, np.full(8, z + za)]), np.column_stack([hi_, np.full(8, z + zb)])])
            parts.append((v, [tuple(range(7, -1, -1)), tuple(range(8, 16))] + [(j, (j + 1) % 8, 8 + (j + 1) % 8, 8 + j) for j in range(8)], 0))
        for q in np.array([(.125, .125), (-.125, .125), (-.125, -.125), (.125, -.125)]) @ np.array([[ca, sa], [-sa, ca]]) + p:
            v, f = tube([[*q, z + .12], [*q, z + .150]], .015, 6)
            parts.append((v, f, 0))
        lens = []
        for k, (da, dz) in enumerate(((0.0, 0.35), (2.2, 0.95), (-1.1, 0.95))):
            u = np.array([math.cos(a0 + da), math.sin(a0 + da)])
            q = np.array([*(p + u * 0.42), z + H - dz])
            v, f = tube([[*p, z + H - dz + 0.10], [*(p + u * 0.34), z + H - dz + 0.10]], 0.018, 6)
            parts.append((v, f, 0))
            ax = np.array([*(u * 0.55), -0.83])
            ax /= np.linalg.norm(ax)
            v, f = tube([q - ax * 0.10, q + ax * 0.09], 0.15, 14)
            parts.append((v, f, 0))
            v, f = tube([q + ax * 0.0905, q + ax * 0.094], 0.125, 14)
            parts.append((v, f, 1))
        V, F, MM = merge(parts)
        make_mesh(f"Lamp_{i + 1:02d}", V, F, ["metal_dark", "white"], MM, c, mode="none", smooth_angle=50)
        foot = np.vstack([np.column_stack([sq(.150, .140), np.full(8, z - .03)]), np.column_stack([sq(.170, .135), np.full(8, z + .126)])])
        V, F, MM = merge([(*tube([[*p, z - 0.1], [*p, z + 3.0]], 0.095, 8), 0),
                          (foot, [tuple(range(7, -1, -1)), tuple(range(8, 16))] + [(j, (j + 1) % 8, 8 + (j + 1) % 8, 8 + j) for j in range(8)], 0)])
        make_mesh(f"Lamp_{i + 1:02d}_Collision", V, F, ["invisible"], MM, c, mode="convex_parts")


PLANT = json.loads((HERE / "planting.json").read_text(encoding="utf-8"))


def bare_ground(res, G, drape, c):
    """Trodden paths across the lawn (planting.json), the brown ground full of needles and leaves under the firs and trees (v2_129, v1_092)
    and the manhole of the north lawn (fk_01, fk_sajt_04). Pictures with a ragged edge, laid 5-12 mm over the lawn."""
    T, uv = [], []
    for t in PLANT["trails"]:
        L = LineString(smooth_line(np.array(t["line"], float), 0.5, 2.0))
        n = int(L.length / 0.6) + 1
        rows = []
        for i in range(n + 1):
            s = L.length * i / n
            p, q = np.array(L.interpolate(max(s - .1, 0)).coords[0]), np.array(L.interpolate(min(s + .1, L.length)).coords[0])
            d = (q - p) / np.linalg.norm(q - p)
            w = t["width"] * (1 + .16 * math.sin(s * 1.7) + .10 * math.sin(s * 4.1 + 1)) * .75
            side = np.array([-d[1], d[0]]) * w
            rows.append(((p + q) / 2 - side, (p + q) / 2 + side, s / 3.0))
        for (a0, b0, u0), (a1, b1, u1) in zip(rows[:-1], rows[1:]):
            T += [[a0, a1, b1], [a0, b1, b0]]
            uv += [[(u0, 0), (u1, 0), (u1, 1)], [(u0, 0), (u1, 1), (u0, 1)]]
    T = np.concatenate([np.array(T), np.zeros((len(T), 3, 1))], axis=2)
    V, F, W = drape(T, uv, 0.005, up=True, mats=("grass",))
    make_mesh("ENV_Trails", V, F, ["trail"], collection=c, uv=W, mode="none")
    solid = shapely.union_all([res["polys"][n] for n in res["polys"] if n != "lawn"])
    rng = np.random.default_rng(5)
    T, uv, lift, done = [], [], [], []
    spots = [(x, y, min({"S": .36 * H, "L": 1.5, "B": 1.2, "U": 1.2}[sp], 3.0)) for x, y, H, sp in PLANT["trees"]] + [tuple(q) for q in PLANT["soil"]]
    for x, y, r in spots:
        near = solid.distance(Point(x, y))
        if near < r * .5:
            r = max(near * 1.6, .6)
        used = {l for a, b, q, l in done if math.hypot(x - a, y - b) < (r + q) * 1.42}      # overlapping patches lie at different heights
        lv = next(l for l in range(1, 99) if l not in used)
        done.append((x, y, r, lv))
        a0 = rng.uniform(0, 6.28)
        c_ = [(x + r * 1.414 * math.cos(a0 + k * math.pi / 2), y + r * 1.414 * math.sin(a0 + k * math.pi / 2), 0) for k in range(4)]
        T += [[c_[0], c_[1], c_[2]], [c_[0], c_[2], c_[3]]]
        uv += [[(0, 0), (1, 0), (1, 1)], [(0, 0), (1, 1), (0, 1)]]
        lift += [0.005 + 0.002 * lv] * 2
    V, F, W = drape(T, uv, lift, up=True, mats=("grass",))
    make_mesh("ENV_Bare_Soil", V, F, ["bare_ground"], collection=c, uv=W, mode="none")
    x, y = PLANT["manhole"]
    z = float(np.nan_to_num(G.z([[x, y]]))[0])
    v, f = tube([[x, y, z - .1], [x, y, z + .045]], .42, 28)
    make_mesh("ENV_Manhole_Ring", v, f, ["concrete_wall"], collection=c, mode="hull", smooth_angle=40)
    v, f = tube([[x, y, z], [x, y, z + .060]], .31, 28)
    make_mesh("ENV_Manhole_Lid", v, f, ["bench_grey"], collection=c, mode="none", smooth_angle=40)


def grass_edge(res, G, c):
    """Longer grass where the mower does not reach: along the concrete, the kerbs of the paths, round posts and trees (v1_022, v1_050, v2_129)."""
    solid = shapely.union_all([res["polys"][n] for n in res["polys"] if n not in ("lawn",)])
    near = solid.intersection(shapely.box(-50, -24, 54, 54)).buffer(0.015)
    rng = np.random.default_rng(12)
    V, F, uv, N = [], [], [], []
    busy = shapely.union_all([LineString([a, b]).buffer(0.42, cap_style="square") for k in ("benches", "benches_back") for a, b in M[k]] +
                             [Point(p).buffer(0.45) for p in M["bins"]])          # no blades through the seats

    def tuft(x, y, h):
        if busy.contains(Point(x, y)):
            return
        z = float(np.nan_to_num(G.z([[x, y]])[0])) - 0.012
        a = rng.uniform(0, math.pi)
        for r in (0, 1):
            d = np.array([math.cos(a + r * math.pi / 2), math.sin(a + r * math.pi / 2), 0]) * h * 1.0
            j = int(rng.integers(4))
            u0, u1 = j / 4 + .005, (j + 1) / 4 - .005
            for sg in (1, -1):                                    # one card for each side, both lit from above
                o = np.array([d[1], -d[0], 0]) / h * sg
                p, k = np.array([x, y, z]) + o * .002, len(V)
                P, U = [p - d, p + d, p + d + [0, 0, h], p - d + [0, 0, h]], [(u0, 0.01), (u1, 0.01), (u1, .99), (u0, .99)]
                V.extend(P if sg > 0 else P[::-1])
                uv.extend(U if sg > 0 else U[::-1])
                F.append((k, k + 1, k + 2, k + 3))
                N.extend([tuple(np.array([0, 0, .95]) + o * .3)] * 4)
    for g in getattr(near, "geoms", [near]):
        for ring in [g.exterior, *g.interiors]:
            t = 0.0
            while t < ring.length:
                q = ring.interpolate(t)
                t += rng.uniform(.10, .42)
                if q.x < -49.9 or q.x > 53.9 or q.y < -23.9 or q.y > 53.9 or rng.random() < .2:
                    continue
                w = ring.interpolate(min(t + .05, ring.length))
                nx, ny = w.y - q.y, q.x - w.x
                m = math.hypot(nx, ny) or 1
                o = rng.uniform(.0, .07) * (1 if not near.contains(Point(q.x + nx / m * .03, q.y + ny / m * .03)) else -1)
                tuft(q.x + nx / m * o, q.y + ny / m * o, rng.uniform(.045, .13))
    for x, y in ([(t[0], t[1]) for t in PLANT["trees"]]) + [tuple(p[:2]) for p in M["lamps"]]:
        if solid.contains(Point(x, y)):
            continue
        for k in range(9):
            a = rng.uniform(0, 6.28)
            tuft(x + math.cos(a) * rng.uniform(.18, .34), y + math.sin(a) * rng.uniform(.18, .34), rng.uniform(.08, .20))
    ob = make_mesh("ENV_Grass_Edge", np.array(V), F, ["grass_tuft"], collection=c, uv=np.array(uv), mode="none")
    ob.data.shade_smooth()
    ob.data.normals_split_custom_set(N)
    print("  grass tufts:", len(F) // 4)


# ---- trees -------------------------------------------------------------------------------------------------------------------
def build_environment(res, G, c):
    solid = shapely.union_all([res["polys"][n] for n in res["polys"] if n != "lawn"])
    zz = lambda x, y: float(np.nan_to_num(G.z([[x, y]])[0]))
    street = lambda x, y: float(np.dot(t16.STREET_N, (x, y)))
    put = lambda *a, **k: trees18.place(make_mesh, set_sk8, *a, **k)
    # tree of the planter: seven stems from one stool (fk_30, v2_168)
    pit = Polygon(np.array(M["pit"])[:, :2]).centroid
    planter_tree((pit.x + 0.3, pit.y + 0.15), 0.18, c, size=1.15, tall=1.75)          # 9.5 m high next to the lamp (v2_168)
    n, near = 0, []
    for i, (x, y, H, sp) in enumerate(PLANT["trees"]):
        if solid.buffer(0.10).contains(Point(x, y)) or street(x, y) > 72.5:
            print("  tree on a path or outside the lawn:", i, x, y)
            continue
        put(f"ENV_Tree_{i:02d}", sp, (x, y), zz(x, y) - 0.03, H, (i * 2.399) % (2 * math.pi), c, collide=sp != "U",
            wide=1.55 if H < 4.5 else 1.15 if sp == "S" else 1.0)                                 # young pines are round (v2_168, v2_198)
        near.append((x, y))
        n += 1
    for (x, y, size, seed), nm in zip(PLANT["willows"], "NS"):     # the big one north of the deck (v1_118, v1_092), the round one by the gravel (v2_168, fk_01)
        planter_tree((x, y), -0.03, c, name="ENV_Willow_" + nm, size=size, seed=seed, collide=nm == "N")
        near.append((x, y))
    if ENV != "full":                                             # QA21: the trees are back, the houses, the rides and the street are not
        tree_ring(res, solid, near, zz, put, n, c)
        grass_edge(res, G, c)
        return
    # The wood. Which way it is open: to the street, along the asphalt to the rides, over the paths. The nearest rows are whole trees,
    # the rest are pictures of them on crossed cards; undergrowth between (v2_123, v2_165, v2_153, v2_015).
    D = M["funfair"]
    ang = math.radians(D["ang"])
    rides = shapely.affinity.rotate(shapely.box(D["corner"][0] - 3, D["corner"][1] - D["W"] - 3, D["corner"][0] + D["L"] + 3, D["corner"][1] + 9), D["ang"], origin=tuple(D["corner"]))
    asph = Polygon(np.array(M["asphalt"][0])[:, :2])
    clear = shapely.union_all([rides, asph.buffer(4.5), Point(D["kiosk"][0], D["kiosk"][1]).buffer(5.5), Point(1.5, -32.4).buffer(6.5),
                               Polygon([(-9, -13), (6, -13), (22, -50), (18, -72), (-22, -74), (-13, -44)]),               # sight of the rides from the plaza
                               shapely.LineString([(-50, -72), (-100, -84)]).buffer(16)] +
                              [Point(a, b).buffer(w * .75) for a, b, w, _ in D["tents"]])
    edge = solid.buffer(0)
    rng = np.random.default_rng(18)
    pts, far = [], {"tree": [], "bush": []}
    grid = {}

    def free(x, y, r):
        k = (int(x // 5), int(y // 5))
        for a in range(k[0] - 1, k[0] + 2):
            for b in range(k[1] - 1, k[1] + 2):
                if any((x - p) ** 2 + (y - q) ** 2 < r * r for p, q in grid.get((a, b), ())):
                    return False
        grid.setdefault(k, []).append((x, y))
        return True
    for p in near:
        free(*p, 0)
    shapely.prepare(edge), shapely.prepare(clear)
    whole = bushes = 0
    for _ in range(60000):
        x, y = rng.uniform(-108, 118), rng.uniform(-108, 118)
        if street(x, y) > 66:                                     # the lawn along the alley and the street is open
            continue
        q = Point(x, y)
        d = edge.distance(q)
        lim = 9.0 if y > 30 else 13.0 if x < -10 else 11.0           # lawn between the park and the first trees
        if d < lim or clear.contains(q):
            continue
        if not free(x, y, 3.8 if d < 40 else 5.0):
            continue
        z = zz(x, y) - 0.05
        u = rng.random()
        rot = float(rng.uniform(0, 6.28))
        if u < (.34 if d < 40 else .18):
            H = float(rng.uniform(1.8, 3.8))
            if d < 22 and bushes < 70:
                put(f"ENV_Bush_{bushes:02d}", "U", (x, y), z, H, rot, c, collide=False)
                bushes += 1
            else:
                far["bush"].append((x, y, z, H * 1.15, "U", rot))
            continue
        sp = "S" if u > .90 else "B" if u > .66 else "L"
        H = float(rng.uniform(7, 13)) if sp == "S" else float(rng.uniform(11, 18))
        if d < 20 and whole < 46:
            put(f"ENV_FarTree_{whole:03d}", sp, (x, y), z, H, rot, c, collide=False)
            whole += 1
        else:
            far["tree"].append((x, y, z, H, sp, rot))
    for x in np.arange(-108, 118, 3.4):                            # closed background at the end of the lawn
        for x_, y_ in ((x, -107.5 + rng.uniform(-2, 2)), (-107.5 + rng.uniform(-2, 2), x), (x, 116 + rng.uniform(-2, 2))):
            if street(x_, y_) < 64 and not clear.contains(Point(x_, y_)):
                far["tree"].append((x_, y_, zz(x_, y_) - .05, float(rng.uniform(14, 20)), "L", float(rng.uniform(0, 6.28))))
    k = 0
    for kind, L in far.items():                                    # meshes of one quarter each, so that the game can leave out what is behind
        for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)):
            part = [t for t in L if (t[0] > 12) == bool(a) and (t[1] > 4) == bool(b)]
            if part:
                trees18.wood(make_mesh, f"ENV_Wood_{kind}_{a}{b}", part, c)
                k += len(part)
    row = 0
    for s in np.arange(-105, 100, 9.0):                           # trees in front of the houses
        x, y = t16.street_xy(s + rng.uniform(-3, 3), rng.uniform(120.5, 123.5))
        H = float(rng.uniform(8, 13))
        if rng.random() < 0.75:
            put(f"ENV_StreetTree_{row:02d}", "L" if row % 3 else "B", (float(x), float(y)), -0.45, H, float(rng.uniform(0, 6.28)), c, collide=False)
            row += 1
    print(f"  trees: {n} at measured places, {whole} whole trees and {bushes} bushes at the edge of the wood, {k} on cards, {row} along the street")
    grass_edge(res, G, c)
    bare_ground(res, G, Drape(res), c)
    build_street(c)
    build_funfair(c)


def tree_ring(res, solid, near, zz, put, n, c):
    """Closed ring of trees round the whole park, mostly firs (wish of the owner of 27.12.2026). Two rows of whole firs with a birch or a lime
    here and there, behind them the wood on crossed cards, so that no bare horizon is left. The paths stay free."""
    rng = np.random.default_rng(21)
    park = shapely.union_all([res["polys"][k] for k in res["polys"] if k not in ("lawn", "path", "pathb", "asph")]).convex_hull
    way = solid.buffer(2.0)
    shapely.prepare(way)
    pts = [tuple(p) for p in near]

    def free(x, y, r):
        if way.contains(Point(x, y)) or min(math.hypot(x - a, y - b) for a, b in pts) < r:
            return False
        pts.append((x, y))
        return True
    whole = 0
    for d, step in ((15.0, 5.2), (20.5, 5.6)):
        ring = park.buffer(d, quad_segs=16).exterior
        m = int(ring.length / step)
        for i in range(m):
            q = ring.interpolate(ring.length * (i + rng.uniform(-.3, .3)) / m % ring.length)
            x, y = q.x + rng.uniform(-1.3, 1.3), q.y + rng.uniform(-1.3, 1.3)
            u = rng.random()
            sp = "S" if u < .88 else "B" if u < .96 else "L"
            if not free(x, y, 3.6 if sp == "S" else 4.6):
                continue
            H = float(rng.uniform(7.0, 12.5) if sp == "S" else rng.uniform(11, 15))
            put(f"ENV_Ring_{whole:03d}", sp, (x, y), zz(x, y) - .05, H, float(rng.uniform(0, 6.28)), c, collide=False, wide=1.08 if sp == "S" else 1.0)
            whole += 1
    far = []
    for d, step in ((26.0, 3.4), (30.0, 3.4), (35.0, 3.6), (41.0, 3.8)):
        ring = park.buffer(d, quad_segs=16).exterior
        m = int(ring.length / step)
        for i in range(m):
            q = ring.interpolate(ring.length * (i + rng.uniform(-.35, .35)) / m % ring.length)
            x, y = q.x + rng.uniform(-1.5, 1.5), q.y + rng.uniform(-1.5, 1.5)
            u = rng.random()
            sp = "S" if u < .86 else "L" if u < .95 else "B"
            if d < 34 and not free(x, y, 2.6):
                continue
            far.append((x, y, zz(x, y) - .05, float(rng.uniform(12, 18.5) if sp == "S" else rng.uniform(12, 16)), sp, float(rng.uniform(0, 6.28))))
    for d, step in ((24.0, 2.6), (33.0, 2.3)):                    # undergrowth, closes the light between the trunks
        ring = park.buffer(d, quad_segs=16).exterior
        for t in np.arange(0, ring.length, step):
            q = ring.interpolate(t + rng.uniform(-.8, .8))
            x, y = q.x + rng.uniform(-1, 1), q.y + rng.uniform(-1, 1)
            if d > 30 or not way.contains(Point(x, y)):
                far.append((x, y, zz(x, y) - .05, float(rng.uniform(2.4, 4.2)), "U", float(rng.uniform(0, 6.28))))
    for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)):                  # one mesh for each quarter: the game can leave out what is behind
        trees18.wood(make_mesh, f"ENV_Wood_{a}{b}", [t for t in far if (t[0] > 16) == bool(a) and (t[1] > 12) == bool(b)], c)
    print(f"  trees: {n} at measured places, {whole} whole trees in the ring, {len(far)} trees and bushes on cards behind it")


def build_picket(G, c):
    """Low brown picket fence on the lawn behind the court. Not there on the photos of 2023, seen on one frame of 2026 (z2): its direction
    is measured, the distance (about 75 m from the shelter, +-5 m) follows from the height of the camera above the ground."""
    a, b = np.array([45.6, -24.6]), np.array([36.6, -35.6])
    L = float(np.linalg.norm(b - a))
    u = (b - a) / L
    rot = math.atan2(u[1], u[0])
    nr = np.array([-u[1], u[0]])
    zz = lambda t: float(G.z([a + u * t])[0])
    B, rng = [], np.random.default_rng(31)
    for t in np.arange(0.06, L, 0.14):
        B.append(((*(a + u * t + nr * 0.03), zz(t) + 0.06, 0.095, 0.02, 1.10 + rng.normal(0, 0.012), rot), 2))
    planks("ENV_Picket_Fence", B, "wood_red", c, mode="none")
    R = []
    n = int(round(L / 2.4))
    for i in range(n):
        t0, t1 = L * i / n, L * (i + 1) / n
        m = a + u * (t0 + t1) / 2
        for h in (0.30, 0.88):
            R.append(((*m, min(zz(t0), zz(t1)) + h, t1 - t0, 0.04, 0.09, rot), 0))
    for i in range(n + 1):
        t = L * i / n
        R.append(((*(a + u * t - nr * 0.05), zz(t) - 0.1, 0.09, 0.09, 1.25, rot), 0))
    planks("ENV_Picket_Rails", R, "wood_red", c, mode="none")


def build_ride(c):
    """Balloon ride behind the court, new in 2026: a blue mast with a ball, two rings of balloons that travel up and down (frame of 25.08.2026: down,
    of 30.08.2026: up). Both frames look at it from nearly the same side, so the direction is good; the shift against the backboard of the court puts it 60-90 m away, among the other rides (68 m taken)."""
    x, y, z = 1.5, -32.4, -0.05
    parts, U = [], []

    def add(v, f, k):
        parts.append((v, f, 0))
        U.extend([((k + .5) / 4, .5)] * sum(len(q) for q in f))

    def ball(cx, cy, cz, r, k, n=12, m=7, sz=1.0):
        t, h = np.arange(n) * 2 * np.pi / n, np.linspace(-np.pi / 2, np.pi / 2, m + 1)[1:-1]
        v = [(cx + r * np.cos(b) * np.cos(a), cy + r * np.cos(b) * np.sin(a), cz + sz * r * np.sin(b)) for b in h for a in t] + [(cx, cy, cz - r * sz), (cx, cy, cz + r * sz)]
        f = [(i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j) for i in range(m - 2) for j in range(n)]
        f += [(n * (m - 1), (j + 1) % n, j) for j in range(n)] + [(n * (m - 1) + 1, n * (m - 2) + j, n * (m - 2) + (j + 1) % n) for j in range(n)]
        add(np.array(v), f, k)
    v, f = box(x, y, z, 0.62, 0.62, 9.75, 0.3)
    add(v, f, 0)
    v, f = tube([[x, y, z + 9.7], [x, y, z + 10.2]], 0.07, 8)
    add(v, f, 0)
    ball(x, y, z + 10.55, 0.44, 0)
    for i in range(8):
        a = i * math.pi / 4 + .2
        for zz, k in ((3.2, (2, 3, 1, 1)[i % 4]), (1.2, (3, 2, 1, 3)[i % 4])):
            ball(x + 2.1 * math.cos(a), y + 2.1 * math.sin(a), z + zz, 0.66, k, 10, 6, 1.12)
            v, f = tube([[x + .2 * math.cos(a), y + .2 * math.sin(a), z + zz + .95], [x + 2.1 * math.cos(a), y + 2.1 * math.sin(a), z + zz + .95],
                         [x + 2.1 * math.cos(a), y + 2.1 * math.sin(a), z + zz + .70]], 0.035, 6)                # arm that carries the balloon
            add(v, f, 0)
    V, F, MM = merge(parts)
    make_mesh("ENV_Balloon_Ride", V, F, ["ride"], MM, c, uv=np.array(U), mode="none", smooth_angle=40)


def build_street(c):
    """What stands behind the park to the north-east: black fence, hedge and the houses across the street. Places from the
    ground plans of fk_sajt_06-09 and from the directions in fk_sajt_18 and 20; never reached, so no collision."""
    xy, z0 = t16.street_xy, -0.45
    rng = np.random.default_rng(23)

    def quads(name, Q, uv, mat):
        V = np.array(Q, float).reshape(-1, 3)
        F = [tuple(range(4 * i, 4 * i + 4)) for i in range(len(V) // 4)]
        make_mesh(name, V, F, [mat], collection=c, uv=np.array(uv, float).reshape(-1, 2), mode="none")

    Q, U = [], []
    for s in np.arange(-108, 108, 3.0):                           # sections of 3 m
        a, b = xy(s, 78.4), xy(s + 3.0, 78.4)
        Q += [[*a, z0], [*b, z0], [*b, z0 + 2.2], [*a, z0 + 2.2]]
        U += [(0, 0), (1, 0), (1, 1), (0, 1)]
    quads("ENV_Park_Fence", Q, U, "far_fence")
    S = np.arange(-108, 108.1, 1.5)
    prof = [(79.6, 0.0), (79.5, 0.75), (79.9, 1.15), (80.7, 1.2), (81.2, 0.8), (81.2, 0.0)]
    V = np.array([[*xy(s, d + rng.normal(0, .06) * (h > 0)), z0 + h + rng.normal(0, .07) * (h > 0)] for s in S for d, h in prof])
    k = len(prof)
    F = [(i * k + j, (i + 1) * k + j, (i + 1) * k + j + 1, i * k + j + 1) for i in range(len(S) - 1) for j in range(k - 1)]
    finish(make_mesh("ENV_Hedge", V, F, ["hedge"], collection=c, mode="none", smooth_angle=60))

    def house(name, s0, s1, d0, d1, h, mat, front, side, roof=0.0):
        """front, side: u0, u1 of the texture for the street side and for the ends"""
        A, B, C, D = xy(s0, d0), xy(s1, d0), xy(s1, d1), xy(s0, d1)
        Q, U = [], []
        for p, q, (u0, u1) in ((A, B, front), (B, C, side), (C, D, front), (D, A, side)):
            Q += [[*p, z0], [*q, z0], [*q, z0 + h], [*p, z0 + h]]
            U += [(u0, 0), (u1, 0), (u1, 1), (u0, 1)]
        quads(name, Q, U, mat)
        m0, m1 = (A + D) / 2, (B + C) / 2
        t = z0 + h
        if roof:
            V = np.array([[*A, t], [*B, t], [*C, t], [*D, t], [*m0, t + roof], [*m1, t + roof]])
            F = [(0, 1, 5, 4), (2, 3, 4, 5), (1, 2, 5), (3, 0, 4)]
        else:
            V, F = np.array([[*p, t] for p in (A, B, C, D)]), [(0, 1, 2, 3)]
        make_mesh(name + "_Roof", V, F, ["roof"], collection=c, mode="none")

    house("ENV_House9_A", -33.5, -13.0, 126.0, 141.0, 27.0, "house9", (0.0, 0.498), (0.34, 0.47))
    house("ENV_House9_B", -12.97, 6.0, 129.5, 142.5, 27.0, "house9", (0.502, 1.0), (0.85, 0.98))
    house("ENV_House5_R", 9.0, 73.0, 139.0, 151.0, 15.5, "house5", (0.0, 2.0), (0.0, 0.35), roof=2.5)
    house("ENV_House5_L", -112.0, -44.0, 139.0, 151.0, 15.5, "house5", (0.0, 2.0), (0.0, 0.35), roof=3.5)


def build_funfair(c):
    """Behind the corner of the plaza: bumper-car pavilion with the striped roof, brown kiosk and tents (v2_123, v2_168, v2_198).
    Directions are right, distances about 5 m; never reached, so no collision."""
    D = M["funfair"]

    def quads(name, Q, uv, mats, mm):
        V = np.array(Q, float).reshape(-1, 3)
        F = [tuple(range(4 * i, 4 * i + 4)) for i in range(len(V) // 4)]
        make_mesh(name, V, F, mats, mm, c, uv=np.array(uv, float).reshape(-1, 2), mode="none")

    a = math.radians(D["ang"])
    u, w = np.array([math.cos(a), math.sin(a)]), np.array([math.sin(a), -math.cos(a)])      # along the front, away from the park
    o, L, W, H = np.array(D["corner"]), D["L"], D["W"], D["H"]
    P = lambda s, t, z: [*(o + u * s + w * t), z - 0.05]
    zf, zr, e = H - 1.0, H + 1.1, 0.5                                  # fascia, ridge, overhang
    Q, U = [], []
    front, band, roof, plain = ((0, 0), (1, .39)), ((0, .40), (1, .495)), ((0, .505), (1, 1)), ((.02, .30), (.10, .39))
    for q, ((u0, v0), (u1, v1)) in (
            ((P(L, 0, 0), P(0, 0, 0), P(0, 0, zf), P(L, 0, zf)), front), ((P(0, 0, 0), P(0, W, 0), P(0, W, zf), P(0, 0, zf)), front),
            ((P(0, W, 0), P(L, W, 0), P(L, W, zf), P(0, W, zf)), plain), ((P(L, W, 0), P(L, 0, 0), P(L, 0, zf), P(L, W, zf)), front),
            ((P(L + e, -e, zf), P(-e, -e, zf), P(-e, -e, H), P(L + e, -e, H)), band), ((P(-e, -e, zf), P(-e, W + e, zf), P(-e, W + e, H), P(-e, -e, H)), band),
            ((P(L + e, W + e, zf), P(L + e, -e, zf), P(L + e, -e, H), P(L + e, W + e, H)), band),
            ((P(-e, W + e, zf), P(L + e, W + e, zf), P(L + e, W + e, H), P(-e, W + e, H)), band),
            ((P(-e, -e, zf), P(L + e, -e, zf), P(L + e, W + e, zf), P(-e, W + e, zf)), plain),               # soffit
            ((P(L + e, -e, H), P(-e, -e, H), P(-e, W / 2, zr), P(L + e, W / 2, zr)), roof), ((P(-e, W + e, H), P(L + e, W + e, H), P(L + e, W / 2, zr), P(-e, W / 2, zr)), roof),
            ((P(-e, -e, H), P(-e, W + e, H), P(-e, W / 2, zr), P(-e, W / 2, zr - .01)), band), ((P(L + e, W + e, H), P(L + e, -e, H), P(L + e, W / 2, zr - .01), P(L + e, W / 2, zr)), band)):
        Q += list(q)
        U += [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
    quads("ENV_Funfair_Pavilion", Q, U, ["funfair"], [0] * (len(Q) // 4))
    x, y, k = D["kiosk"]
    v, f = box(x, y, -0.05, 5.6, 2.4, 2.65, math.radians(k))
    make_mesh("ENV_Kiosk", v, f, ["kiosk"], collection=c, mode="none")
    v, f = box(x, y, 2.585, 5.8, 2.6, 0.14, math.radians(k))
    make_mesh("ENV_Kiosk_Roof", v, f, ["ring_red"], collection=c, mode="none")
    Q, U = [], []
    for i, (x, y, b, h) in enumerate(D["tents"]):                      # colour fields of the fascia
        cx = ((1, 0, 2, 4)[i] * 2 + 1) / 12
        r = [(x - b / 2, y - b / 2), (x + b / 2, y - b / 2), (x + b / 2, y + b / 2), (x - b / 2, y + b / 2)]
        for p, q in zip(r, r[1:] + r[:1]):
            Q += [(*p, -0.05), (*q, -0.05), (*q, h * .5), (*p, h * .5), (*p, h * .5), (*q, h * .5), (x, y, h), (x, y, h - .01)]
            U += [(cx, .45)] * 8
    quads("ENV_Funfair_Tents", Q, U, ["funfair"], [0] * (len(Q) // 4))


def planter_tree(xy, z, c, name="G4_Tree", size=1.0, seed=7, tall=1.0, leaf="leaves_willow", collide=True):
    """Multi-stem willow: bare grey-brown stems spreading from one base, fresh leaves in the crown."""
    rng = np.random.default_rng(seed)
    V, F, MM, UV = [], [], [], []
    parts = []
    tips = []
    for k in range(8):
        a = 2 * math.pi * k / 8 + rng.uniform(-0.3, 0.3)
        lean = rng.uniform(0.16, 0.42) / tall
        L = rng.uniform(3.6, 5.2) * size * tall
        n = int(round(7 * tall))
        p = np.array([xy[0] + 0.16 * size * math.cos(a), xy[1] + 0.13 * size * math.sin(a), z - 0.05])
        pts = [p.copy()]
        d = np.array([math.cos(a) * lean, math.sin(a) * lean, 1.0])
        for i in range(n):
            d = d + rng.normal(0, 0.05, 3) * [1, 1, 0]
            d /= np.linalg.norm(d)
            p = p + d * L / n
            pts.append(p.copy())
        r0 = rng.uniform(0.045, 0.085) * size
        tv, tf, tuv = tapered(pts, np.linspace(r0, 0.018, len(pts)), 8)
        parts.append((tv, tf, tuv))
        for i in range(3 * n // 7, len(pts)):
            for b in range(3):
                bd = np.array([rng.normal(), rng.normal(), abs(rng.normal()) * 0.8 + 0.5])
                bd /= np.linalg.norm(bd)
                bl = rng.uniform(0.5, 1.2) * size
                q = pts[i] + bd * bl
                tv, tf, tuv = tapered([pts[i], (pts[i] + q) / 2 + rng.normal(0, 0.05, 3), q], [0.014, 0.010, 0.005], 5)
                parts.append((tv, tf, tuv))
                tips.append((pts[i], q))
    off = 0
    for v, f, uv in parts:
        V.append(v)
        F += [tuple(i + off for i in g) for g in f]
        UV.append(uv)
        off += len(v)
    ob = make_mesh(name + "_Stems", np.vstack(V), F, ["bark_willow"], collection=c, uv=np.vstack(UV), mode="none", smooth_angle=60)
    # leaf cards from the birch texture
    Q, FQ, UQ = [], [], []
    for p, q in tips:
        for k in range(8):
            ctr = p + (q - p) * rng.uniform(0.35, 1.1) + rng.normal(0, 0.14, 3)
            u = rng.normal(size=3)
            u /= np.linalg.norm(u)
            w = np.cross(u, rng.normal(size=3))
            w /= np.linalg.norm(w)
            s = rng.uniform(0.17, 0.32)
            i0 = len(Q)
            Q += [ctr - u * s - w * s, ctr + u * s - w * s, ctr + u * s + w * s, ctr - u * s + w * s]
            FQ.append((i0, i0 + 1, i0 + 2, i0 + 3))
            UQ += [(0, 0), (1, 0), (1, 1), (0, 1)]
    make_mesh(name + "_Leaves", np.array(Q), FQ, [leaf], collection=c, uv=np.array(UQ, float), mode="none")
    if not collide:
        return
    v, f = tube([[xy[0], xy[1], z - 0.1], [xy[0], xy[1], z + 2.2]], 0.32, 10)
    make_mesh(name + "_Collision", v, f, ["invisible"], collection=c, mode="hull")


def tapered(pts, radii, sides):
    P = np.asarray(pts, float)
    V, F, UV = [], [], []
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None]
    N = np.cross([0.3, 0.9, 0.1], T[0])
    N /= np.linalg.norm(N)
    for p, t, r in zip(P, T, radii):
        N = N - (N @ t) * t
        N /= np.linalg.norm(N)
        B = np.cross(t, N)
        for k in range(sides):
            a = 2 * math.pi * k / sides
            V.append(p + r * (math.cos(a) * N + math.sin(a) * B))
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    turn = max(2 * math.pi * float(np.mean(radii)) * 1.6, 0.06)     # width of the picture used by one turn
    for i in range(len(P) - 1):
        for k in range(sides):
            a, b = i * sides + k, i * sides + (k + 1) % sides
            F.append((a, b, b + sides, a + sides))
            u0, u1 = turn * k / sides, turn * (k + 1) / sides
            UV += [(u0, s[i]), (u1, s[i]), (u1, s[i + 1]), (u0, s[i + 1])]
    F.append(tuple((len(P) - 1) * sides + k for k in range(sides)))
    UV += [(0.5, s[-1])] * sides
    return np.array(V), F, np.array(UV, float)


def build_bounds(c):
    x0, y0, x1, y1 = -34.0, -44.0, 74.0, 58.0
    parts = []
    for cx, cy, sx, sy in (((x0 + x1) / 2, y0, x1 - x0, 0.5), ((x0 + x1) / 2, y1, x1 - x0, 0.5),
                           (x0, (y0 + y1) / 2, 0.5, y1 - y0), (x1, (y0 + y1) / 2, 0.5, y1 - y0)):
        v, f = box(cx, cy, -2.0, sx, sy, 12.0)
        parts.append((v, f, 0))
    V, F, MM = merge(parts)
    make_mesh("Bounds_Collision", V, F, ["invisible"], MM, c, mode="convex_parts", hide_pause=True)


def build_spawn(G, c):
    def put(name, x, y, yaw, marker, size):
        z = float(G.z([[x, y]])[0])
        e = bs.empty(name, (x, y, z + 0.02), math.radians(yaw - 90), c, size)
        sysprop(e, "reskate_marker", marker)
        return e
    s = M["spawn"]
    put("spawn", *s["main"], {"kind": 1}, 1.0)
    for i, (x, y, yaw, nm) in enumerate(s["travel"]):
        e = put(f"TravelPoint.{i + 1:03d}", x, y, yaw, {"kind": 2, "stop_name": nm, "shelter": 0}, 0.8)
        e["bus_stop_name"] = nm


def build(out: Path):
    sc = bs.reset_scene()
    print("terrain ...")
    res = t16.build()
    G = t16.Ground(res)
    build_ground(res)
    c = coll("20_Copings")
    build_copings(c, G)
    build_rails(G, coll("30_Rails"))
    build_ledges(res, G, coll("40_Ledges"))
    build_figures(G, coll("45_Court_Figures"))
    c = coll("50_Court")
    build_basket(c)
    build_canopy(c)
    build_fences(res, G, coll("60_Fences"))
    c = coll("70_Furniture")
    build_bench_d1(res, G, c)
    small_details(G, Drape(res), c)
    if PAINT == "2026" and ENV == "full":
        build_picket(G, c)
        build_ride(c)
    build_furniture(res, G, c)
    coping_marks(coll("20_Copings"))
    if "--joints" in sys.argv:                                    # off: seen as odd dark lines at the feet of the radii
        build_joints(res, G, coll("10_Terrain"))
    c = coll("80_Environment")
    build_environment(res, G, c)
    build_bounds(c)
    build_spawn(G, coll("00_Spawn"))
    # people of 1.70 - 1.90 m and a board to check the scale; guides only, never exported
    spots = [("R1", [(18.5, 29.4), (19.2, 29.4), (19.9, 29.4)], 90, (20.7, 29.3, 0)),
             ("Bowl_Q2", [(14.4, 21.5), (15.1, 21.5), (15.8, 21.5)], 230, (16.5, 22.4, 40)),
             ("Hoop", [(7.4, 11.0), (8.1, 10.8), (8.8, 11.0)], 60, (6.6, 11.4, 20)),
             ("R4_R5", [(28.6, -7.8), (29.3, -7.8), (30.0, -7.8)], 90, (30.8, -7.9, 0)), ("Spawn", [(4.0, 32.0)], 0, "spawn")]
    bs.SCALE_SPOTS = spots
    cs = coll("96_Scale")

    class _G:                                                     # the helper calls ground.z(points)
        z = staticmethod(lambda P: np.nan_to_num(G.z(P)))
    bs.scale_layer(_G, cs)
    for ob in cs.objects:
        ob["reskate_guide"] = True
    bs.apply_manual_edits(coll("90_Manual"))
    sc["mytishchi_generator"] = "map/generator16/build_scene16.py"
    sc["mytishchi_version"] = "QA22"
    sc["mytishchi_paint"], sc["mytishchi_wall_paint"], sc["mytishchi_look"], sc["mytishchi_env"] = PAINT, WALL, LOOK, ENV
    sc["QA22"] = True                                             # map/tools/pack_qa.py checks it
    out.parent.mkdir(parents=True, exist_ok=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.file.make_paths_relative()
    if "--pack" in sys.argv:
        bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(out), compress=True, relative_remap=True)
    print("saved", out, round(out.stat().st_size / 1e6, 1), "MB")
    return res


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    dst = ROOT / "map" / "Mytishchi_QA22.blend"
    if "--out" in argv:
        dst = Path(argv[argv.index("--out") + 1]).resolve()
    build(dst)
