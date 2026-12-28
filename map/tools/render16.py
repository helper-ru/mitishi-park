"""Renders of QA16 from the camera positions of the real photographs or from free view points.

  python map/tools/render16.py OUT_DIR photo fk_sajt_09 fk_01 ...   render from map/generator16/cameras.json, next to the photo
  python map/tools/render16.py OUT_DIR eye NAME x,y,z tx,ty,tz lens  one free view
Options: --blend FILE  --samples N  --scale 0.5  --size WxH
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]


def opt(name, default):
    if name in a:
        i = a.index(name)
        v = a[i + 1]
        del a[i:i + 2]
        return v
    return default


blend = opt("--blend", str(ROOT / "map" / "Mytishchi_QA29.blend"))
samples = int(opt("--samples", 24))
scale = float(opt("--scale", 1.0))
size = [int(v) for v in opt("--size", "1280x720").split("x")]
sun = [float(v) for v in opt("--sun", "215,38,2.6").split(",")]        # azimuth of the light, height, strength
sky = float(opt("--sky", 0.62))                                          # strength of the sky
out = Path(a[0])
out.mkdir(parents=True, exist_ok=True)

import bpy  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402

bpy.ops.wm.open_mainfile(filepath=blend, use_scripts=False)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.device = "CPU"
sc.cycles.samples = samples
sc.cycles.use_denoising = True
sc.cycles.max_bounces = 4
sc.cycles.diffuse_bounces = 2
sc.cycles.transparent_max_bounces = 96
sc.render.threads_mode = "FIXED"
sc.render.threads = int(opt("--threads", 4))
sc.view_settings.view_transform = "Standard"
sc.view_settings.look = "None"
w = bpy.data.worlds.new("sky")
sc.world = w
w.use_nodes = True
nt = w.node_tree
bg = nt.nodes["Background"]
tc = nt.nodes.new("ShaderNodeTexCoord")
sep = nt.nodes.new("ShaderNodeSeparateXYZ")
ramp = nt.nodes.new("ShaderNodeValToRGB")
nt.links.new(tc.outputs["Generated"], sep.inputs[0])
nt.links.new(sep.outputs["Z"], ramp.inputs[0])
nt.links.new(ramp.outputs[0], bg.inputs[0])
ramp.color_ramp.elements[0].color = (0.78, 0.83, 0.90, 1)
ramp.color_ramp.elements[1].color = (0.36, 0.55, 0.86, 1)
bg.inputs[1].default_value = sky
l = bpy.data.lights.new("sun", "SUN")
l.energy = sun[2]
l.angle = math.radians(2.0)
l.color = (1, 0.95, 0.88)
lo = bpy.data.objects.new("sun", l)
sc.collection.objects.link(lo)
az, el = math.radians(sun[0]), math.radians(sun[1])
d = Vector((math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)))
lo.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
for ob in bpy.data.objects:
    if ob.name.startswith(("SCALE_", "GUIDE_", "Line_")) or "_Collision" in ob.name:
        ob.hide_render = True
cam = bpy.data.cameras.new("c")
co = bpy.data.objects.new("c", cam)
sc.collection.objects.link(co)
sc.camera = co
cam.clip_end = 600
cam.clip_start = 0.05


def shoot(path):
    t = time.time()
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "JPEG"
    sc.render.image_settings.quality = 92
    sc.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    print("rendered", path, round(time.time() - t, 1), "s", flush=True)


if a[1] == "photo":
    import cv2
    C = json.loads((ROOT / "map/generator16/cameras.json").read_text())
    for k in a[2:]:
        n = [x for x in C if k in x][0]
        c = C[n]
        W, H = c["size"]
        sc.render.resolution_x, sc.render.resolution_y = int(W * scale), int(H * scale)
        cam.sensor_width = 36
        cam.lens = c["f"] / W * 36
        cam.shift_x = -(c["c"][0] - W / 2) / W
        cam.shift_y = (c["c"][1] - H / 2) / W
        R, t = np.array(c["R"]), np.array(c["t"])
        pos = -R.T @ t
        m = np.eye(4)
        m[:3, :3] = R.T @ np.diag([1, -1, -1])
        m[:3, 3] = pos
        co.matrix_world = Matrix(m.tolist())
        f = out / f"r_{Path(n).stem}.jpg"
        shoot(f)
        im = cv2.imread(str(ROOT / "foto_parka" / n))
        K = np.array([[c["f"], 0, c["c"][0]], [0, c["f"], c["c"][1]], [0, 0, 1.0]])
        un = cv2.undistort(im, K, np.array([*c["k"], 0, 0]))
        r = cv2.resize(cv2.imread(str(f)), (W, H), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / f"u_{Path(n).stem}.jpg"), un, [1, 92])
        cv2.imwrite(str(out / f"cmp_{Path(n).stem}.jpg"), np.hstack([un, r]), [1, 88])
elif a[1] == "pose":                                    # frames of the later videos solved by views16.py
    import cv2
    F = json.loads((ROOT / "map/generator16/frames16.json").read_text())
    for k in a[2:]:
        d = json.loads((ROOT / f"map/generator16/poses/{k}.json").read_text())
        x0, y0, x1, y1 = F[k].get("clip", [0, 0, *F[k]["size"]])
        W, H = x1 - x0, y1 - y0
        cx, cy = d["c"][0] - x0, d["c"][1] - y0
        z = max(1.0, 960 / W) * scale
        sc.render.resolution_x, sc.render.resolution_y = int(W * z), int(H * z)
        cam.sensor_width = 36
        cam.lens = d["f"] / W * 36
        cam.shift_x, cam.shift_y = -(cx - W / 2) / W, (cy - H / 2) / W
        m = np.eye(4)
        m[:3, :3] = np.array(d["R"]).T @ np.diag([1, -1, -1])
        m[:3, 3] = d["C"]
        co.matrix_world = Matrix(m.tolist())
        f = out / f"r_{k}.jpg"
        shoot(f)
        r = cv2.imread(str(f))
        im = cv2.imread(str(ROOT / "foto_parka" / F[k]["file"]))[y0:y1, x0:x1]
        cv2.imwrite(str(out / f"cmp_{k}.jpg"), np.hstack([cv2.resize(im, (r.shape[1], r.shape[0]), interpolation=cv2.INTER_CUBIC), r]), [1, 88])
else:
    items = a[2:]
    for i in range(0, len(items), 4):
        nm, p, q, lens = items[i:i + 4]
        sc.render.resolution_x, sc.render.resolution_y = size
        cam.sensor_width = 36
        cam.shift_x = cam.shift_y = 0
        cam.lens = float(lens)
        p, q = Vector([float(v) for v in p.split(",")]), Vector([float(v) for v in q.split(",")])
        co.location = p
        co.rotation_mode = "QUATERNION"
        co.rotation_quaternion = (q - p).to_track_quat("-Z", "Y")
        shoot(out / f"{nm}.jpg")
