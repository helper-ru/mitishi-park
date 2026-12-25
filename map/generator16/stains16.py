"""Small marks on the concrete that are not murals: washed out blue spray, dried dirt, the brown stain of the pocket.

Each patch keeps the concrete tile of the scene and multiplies it by the colour deviation measured in a photograph, so the grain
stays sharp and there is no seam. Output: map/textures/qa16_stains.jpg and stains.json (same layout as murals.json)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import shapely
import bpy  # noqa: F401  (makes mathutils available)
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from scipy.ndimage import map_coordinates
from shapely.geometry import Polygon

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import murals16 as mu  # noqa: E402
import terrain16 as t16  # noqa: E402
import views16 as v16  # noqa: E402

MM = mu.MM
# name: outline in plan ("out") or as pixels of a frame ("px"), photographs in the order of priority with excluded polygons
PATCH = {
    "Pocket_Foot": {"out": [[8.0, 19.75], [9.2, 21.6], [10.9, 20.7], [16.4, 16.3], [15.7, 14.3], [14.2, 14.2], [12.6, 15.0]], "lip": "Q2",
                    "src": [["v1_112", []], ["v1_064", [[[640, 270], [780, 270], [780, 445], [640, 445]]]]]},
    "Pocket_Stain": {"margin": 1.1, "out": [[12.6, 21.8], [15.4, 21.8], [15.4, 24.1], [12.6, 24.1]], "src": [["v1_112", []], ["v1_064", []]]},
    "Volcano_Side": {"blue": True, "out": [[31.22, 16.1], [32.3, 16.1], [32.3, 17.6], [31.22, 17.6]], "gain": 1.6, "src": [["v1_010", []]]},
    "Volcano_Dirt": {"margin": 1.1, "out": [[32.3, 12.5], [34.5, 12.5], [34.5, 14.9], [32.3, 14.9]], "src": [["v1_010", []]]},
    "Volcano_Front": {"margin": 1.1, "light": 0.08, "dark": 0.22, "gain": 1.3, "scale": 0.28, "px": ["hd_150", [[798, 222], [814, 156], [852, 85], [914, 122], [960, 139], [1002, 122], [1072, 106], [1110, 185], [1081, 243], [1022, 252], [910, 277]]], "src": [["hd_150", [[[785, 220], [818, 122], [866, 122], [870, 170], [814, 220]]]]]},
    "Bowl_Scrapes": {"margin": 1.1, "light": 0.2, "gain": 1.5, "px": ["hd_150", [[810, 283], [910, 281], [1022, 293], [1064, 310], [1114, 318], [1177, 193], [1222, 202], [1227, 268], [1214, 418], [1081, 427], [793, 389]]], "src": [["hd_150", []]]},
    "B_Slope": {"blue": True, "px": ["v2_153", [[130, 402], [310, 400], [310, 480], [130, 482]]], "lip": "Q2", "gain": 0.45, "src": [["v2_153", []]]},
    "A_Slope": {"blue": True, "px": ["v2_045", [[646, 335], [735, 335], [728, 490], [636, 490]]], "gain": 1.2, "src": [["v2_045", []]]},
    "Q4_Patch": {"px": ["v2_024", [[4, 276], [88, 192], [215, 192], [215, 300], [80, 385], [4, 360]]], "lip": "Q4", "src": [["v2_024", []]]},
    "L_Back_1": {"blue": True, "px": ["v1_102", [[135, 390], [205, 392], [205, 458], [135, 458]]], "gain": 1.4, "src": [["v1_102", []]]},
    "L_Back_2": {"blue": True, "px": ["v1_102", [[832, 385], [885, 385], [885, 470], [830, 470]]], "gain": 1.4, "src": [["v1_102", []]]},
}
SIZE = 4096
MARGIN = 0.4                                                     # bare concrete round a patch: triangles reach over its outline


class Ground:
    def __init__(self):
        res = t16.build(verbose=False)
        self.tree = BVHTree.FromPolygons([Vector(p) for p in res["xyz"]], [tuple(map(int, t)) for t in res["tris"][~np.asarray(res["is_wall"], bool)]])

    def z(self, x, y):
        h = self.tree.ray_cast(Vector((x, y, 9.0)), Vector((0, 0, -1)))[0]
        return h.z if h else np.nan

    def hit(self, cam, q):
        f, R, C, c = cam
        d = np.array([(q[0] - c[0]) / f, (q[1] - c[1]) / f, 1.0]) @ R
        h = self.tree.ray_cast(Vector(C), Vector(d / np.linalg.norm(d)))[0]
        return np.array(h) if h else None


def patch(g, name, p, T):
    out = p.get("out")
    if out is None:
        cam = v16.load(p["px"][0])
        out = [g.hit(cam, q)[:2].round(3).tolist() for q in p["px"][1]]
    pg = Polygon(out)
    x0, y0, x1, y1 = np.array(pg.bounds) + np.array([-1, -1, 1, 1]) * p.get("margin", MARGIN)
    W, H = int((x1 - x0) / MM) + 1, int((y1 - y0) / MM) + 1
    st = 8
    gx, gy = np.arange(0, W + st, st), np.arange(0, H + st, st)
    zz = np.array([[g.z(x0 + i * MM, y0 + j * MM) for i in gx] for j in gy])
    zz = np.where(np.isfinite(zz), zz, np.nanmedian(zz))
    X, Y = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    P = np.dstack([x0 + X * MM, y0 + Y * MM, map_coordinates(zz, [Y / st, X / st], order=1, mode="nearest")])
    acc, wa = np.zeros((H, W, 3), np.float32), np.zeros((H, W), np.float32)
    for n, ban in p["src"]:
        c, a = mu.sample(n, v16.load(n), P, ban)
        s = p.get("scale", 1.1) / MM / 8                                          # level of the concrete around, the marks themselves excluded
        cs, w = cv2.resize(c, None, fx=0.125, fy=0.125, interpolation=cv2.INTER_AREA), cv2.resize(a, None, fx=0.125, fy=0.125, interpolation=cv2.INTER_AREA)
        for _ in range(4):
            lv = cv2.GaussianBlur(cs * w[..., None], (0, 0), s) / np.maximum(cv2.GaussianBlur(w, (0, 0), s), 1e-3)[..., None]
            dev = np.abs(cs / np.maximum(lv, 1) - 1).max(axis=2)
            w = cv2.resize(a, w.shape[::-1], interpolation=cv2.INTER_AREA) * np.clip((0.09 - dev) / 0.05, 0.02, 1)
        q = c / np.maximum(cv2.resize(lv, (W, H), interpolation=cv2.INTER_CUBIC), 1)
        k = a * (1 - wa)
        acc += q * k[..., None]
        wa += k
    q = np.where(wa[..., None] > 0.02, acc / np.maximum(wa, 1e-3)[..., None], 1).astype(np.float32)
    q = cv2.bilateralFilter(q, 0, 0.05, 2.5) - 1
    m = np.clip((cv2.GaussianBlur(np.abs(q).max(axis=2), (0, 0), 4) - 0.022) / 0.035, 0, 1)
    pts = shapely.points(P[::4, ::4, 0], P[::4, ::4, 1])
    e = np.clip(shapely.distance(pts, pg.exterior) / 0.22, 0, 1) * shapely.contains(pg, pts)
    if "lip" in p:                                                # the pipe, its shadow and the stencils are real geometry
        e = e * np.clip((shapely.distance(pts, shapely.LineString(np.vstack([np.array(t16.M["top"][k], float)[:, :2] for k in (("Q4",) if p["lip"] == "Q4" else ("Q2", "S1"))]))) - 0.10) / 0.05, 0, 1)
    m = m * cv2.resize(e.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) * np.clip(wa, 0, 1)
    b = np.clip((cv2.GaussianBlur(q[..., 0] - q[..., 2], (0, 0), 5) - 0.008) / 0.02, 0, 1)
    if p.get("blue"):                                             # only the washed out blue spray is wanted here
        m = m * b
    q = q * (1 + 0.5 * b[..., None])
    ix = np.floor(P[..., 0] / MM).astype(int) % T.shape[1]
    iy = (T.shape[0] - 1 - np.floor(P[..., 1] / MM).astype(int)) % T.shape[0]
    o = T[iy, ix] * (1 + np.clip(q * p.get("gain", 1.25), -p.get("dark", 0.65), p.get("light", 0.10)) * m[..., None])
    print(f"{name:13s} {W * MM:.1f} x {H * MM:.1f} m, marked {(m > 0.5).mean():.0%}", flush=True)
    return out, [x0, y0, W * MM, H * MM], np.clip(o, 0, 255)[::-1]


def main(dbg=None):
    cv2.setNumThreads(2)
    g, T = Ground(), mu.tile()
    R = {n: patch(g, n, p, T) for n, p in PATCH.items()}
    x = y = row = 0
    pos = {}
    for n in sorted(R, key=lambda n: -R[n][2].shape[0]):          # shelves, highest patch first
        h, w = R[n][2].shape[:2]
        if x + w > SIZE:
            x, y, row = 0, y + row + 4, 0
        pos[n] = (x, y)
        x, row = x + w + 4, max(row, h)
    Ht = (y + row + 7) // 8 * 8
    at = np.zeros((Ht, SIZE, 3), np.float32) + T.reshape(-1, 3).mean(axis=0)
    J = {}
    for n, (x, y) in sorted(pos.items(), key=lambda v: Polygon(R[v[0]][0]).area):      # where two overlap, the small one wins
        out, rect, im = R[n]
        h, w = im.shape[:2]
        at[y:y + h, x:x + w] = im
        J[n] = {"outline": out, "rect": rect, "atlas": [x / SIZE, 1 - (y + h) / Ht, w / SIZE, h / Ht]}
    cv2.imwrite(str(mu.TEX / "qa16_stains.jpg"), at.astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 86])
    (HERE / "stains.json").write_text(json.dumps(J, indent=1), encoding="utf-8")
    print("atlas", at.shape)
    if dbg:
        cv2.imwrite(dbg, cv2.resize(at.astype(np.uint8), None, fx=0.45, fy=0.45, interpolation=cv2.INTER_AREA))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
