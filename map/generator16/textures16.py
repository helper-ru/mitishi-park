"""Textures of QA16 (map/textures/qa16_*). Colours are sampled from the photographs; patterns are generated, so the files
can be redistributed. Run:  python map/generator16/textures16.py [name ...]"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT = Path(__file__).resolve().parents[1] / "textures"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def fnoise(n, beta, lo, hi, seed, aniso=None, m=None):
    """Periodic noise with the spectrum 1/f^beta between lo and hi cycles per image, unit variance."""
    m = m or n
    rng = np.random.default_rng(seed)
    fy, fx = np.fft.fftfreq(m)[:, None] * m, np.fft.rfftfreq(n)[None] * n
    if aniso:
        fx = fx * aniso[0]
        fy = fy * aniso[1]
    f = np.hypot(fx, fy)
    a = np.where((f >= lo) & (f <= hi), 1 / np.maximum(f, 1e-6) ** beta, 0)
    ph = rng.uniform(0, 2 * np.pi, a.shape)
    z = np.fft.irfft2(a * np.exp(1j * ph), s=(m, n))
    return ((z - z.mean()) / z.std()).astype(np.float32)


def save(name, rgb, q=88):
    im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    im.save(OUT / name, **({"quality": q, "subsampling": 0} if name.endswith("jpg") else {"optimize": True}))
    print(name, im.size, round((OUT / name).stat().st_size / 1e6, 2), "MB")


def strokes(n, count, seed, length, width, wrap=True, curve=0.6, alpha=(0.1, 0.4)):
    """Tileable layer of long thin marks (wheel marks, trowel arcs)."""
    rng = np.random.default_rng(seed)
    im = Image.new("L", (n, n), 0)
    for _ in range(count):
        lay = []
        x, y = rng.uniform(0, n, 2)
        a = rng.uniform(0, 2 * np.pi)
        L = rng.uniform(*length)
        k = rng.normal(0, curve) / L
        pts = [(x, y)]
        for i in range(24):
            a += k * L / 24
            x += np.cos(a) * L / 24
            y += np.sin(a) * L / 24
            pts.append((x, y))
        w = rng.uniform(*width)
        v = int(255 * rng.uniform(*alpha))
        P = np.array(pts)
        d = ImageDraw.Draw(im)
        for ox in (-n, 0, n):
            for oy in (-n, 0, n):
                Q = P + [ox, oy]
                if Q[:, 0].max() < 0 or Q[:, 1].max() < 0 or Q[:, 0].min() > n or Q[:, 1].min() > n:
                    continue
                d.line([tuple(p) for p in Q], fill=v, width=max(1, int(round(w))))
    return np.asarray(im, np.float32) / 255


def concrete():
    """8 m of trowelled concrete at 4096 px: 2 mm per pixel; clouds, trowel arcs, pits, wheel marks."""
    n = 4096
    low = fnoise(n, 1.15, 1, 24, 1)
    mid = fnoise(n, 1.0, 16, 220, 2)
    hi = fnoise(n, 0.55, 200, 2000, 3)
    warm = fnoise(n, 1.4, 1, 12, 4)
    sw = strokes(n, 1500, 5, (180, 900), (6, 26), curve=1.3, alpha=(0.05, 0.22))
    sw = np.asarray(Image.fromarray((sw * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(5)), np.float32) / 255
    marks = strokes(n, 260, 6, (250, 1600), (4, 11), curve=0.9, alpha=(0.10, 0.42))
    marks = np.asarray(Image.fromarray((marks * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.6)), np.float32) / 255
    marks *= np.clip(0.55 + 0.45 * fnoise(n, 0.7, 60, 700, 7), 0, 1)
    pit = fnoise(n, 0.15, 500, 1500, 8)
    pit = np.clip(pit - 3.0, 0, 1)
    blot = np.clip(fnoise(n, 1.2, 4, 60, 9) - 1.25, 0, 1.2)                # darker damp-looking patches
    L = 168 + 5.0 * low + 3.4 * mid + 3.0 * hi - 13 * sw + 3.0 * np.roll(sw, 700, 0) - 34 * marks - 42 * pit - 10 * blot
    rgb = np.stack([L * (1.006 + 0.004 * warm), L, L * (0.972 - 0.008 * warm)], -1)
    save("qa16_concrete.jpg", rgb, 86)
    h = Image.fromarray((128 + 9 * mid + 7 * hi - 80 * pit).clip(0, 255).astype(np.uint8)).resize((2048, 2048), Image.LANCZOS)
    H = np.asarray(h, np.float32)
    dx, dy = (np.roll(H, -1, 1) - np.roll(H, 1, 1)) / 2, (np.roll(H, -1, 0) - np.roll(H, 1, 0)) / 2
    N = np.stack([-dx * 0.018, dy * 0.018, np.ones_like(H)], -1)
    N /= np.linalg.norm(N, axis=2, keepdims=True)
    save("qa16_concrete_n.jpg", N * 127.5 + 127.5, 90)
    r = np.asarray(Image.fromarray((205 + 6 * low - 40 * marks - 14 * blot - 20 * sw).clip(0, 255).astype(np.uint8)).resize((1024, 1024), Image.LANCZOS))
    save("qa16_concrete_r.png", np.stack([r] * 3, -1))


def court():
    """Blue-grey court 20.24 x 16.62 m, half court marking 15.1 x 11.5 m, lines 5 cm (five frames solved together: v2_123, v2_126,
    v2_168, v2_045, v2_144)."""
    LB, LD, OFF = 20.237, 16.625 + 0.9, 0.9                                # OFF: strip between the marked edge and the wall
    s = 4096 / LB
    W, H = 4096, int(LD * s)
    n = 4096
    low, mid, hi = (fnoise(n, 1.2, 1, 20, 21)[:H, :W], fnoise(n, 1.0, 16, 300, 22)[:H, :W], fnoise(n, 0.4, 300, 2000, 23)[:H, :W])
    base = np.array([97, 101, 108], np.float32)
    sc = strokes(n, 420, 24, (300, 1800), (2, 7), curve=0.8, alpha=(0.05, 0.25))[:H, :W]
    dust = np.clip(fnoise(n, 1.1, 3, 40, 25)[:H, :W] - 0.7, 0, 2)
    rgb = base * (1 + 0.030 * low + 0.020 * mid + 0.022 * hi - 0.10 * sc)[..., None] + dust[..., None] * np.array([5, 5, 4])
    im = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(im)
    bl, x0, x1 = 2.08 + OFF, LB / 2 - 7.55, LB / 2 + 7.55                          # v = 0 at the wall
    X = lambda x: x * s
    Y = lambda y: H - y * s
    lw = 0.05 * s

    def seg(a, b):
        a, b = np.array(a, float), np.array(b, float)
        t = (b - a) / np.linalg.norm(b - a)
        k = np.array([-t[1], t[0]]) * 0.025
        a, b = a - t * 0.025, b + t * 0.025
        d.polygon([(X(p[0]), Y(p[1])) for p in (a - k, b - k, b + k, a + k)], fill=255)

    def arc(c, r, a0, a1):
        t = np.radians(np.linspace(a0, a1, 160))
        P = [np.array([c[0] + r * np.cos(q), c[1] + r * np.sin(q)]) for q in t]
        for a, b in zip(P[:-1], P[1:]):
            seg(a, b)
    cx = LB / 2
    seg((x0, bl), (x1, bl)); seg((x0, bl + 11.5), (x1, bl + 11.5)); seg((x0, bl), (x0, bl + 11.5)); seg((x1, bl), (x1, bl + 11.5))
    ry = bl + 1.575
    seg((cx - 2.45, bl), (cx - 2.45, bl + 5.8)); seg((cx + 2.45, bl), (cx + 2.45, bl + 5.8)); seg((cx - 2.45, bl + 5.8), (cx + 2.45, bl + 5.8))
    arc((cx, bl + 5.8), 1.8, 0, 180)
    r3, dx = 6.75 - 0.025, 6.6
    ya = np.sqrt(r3 ** 2 - dx ** 2)
    seg((cx - dx, bl), (cx - dx, ry + ya)); seg((cx + dx, bl), (cx + dx, ry + ya))
    a0 = np.degrees(np.arctan2(ya, dx))
    arc((cx, ry), r3, a0, 180 - a0)
    arc((cx, ry), 1.25, 0, 180)
    seg((cx - 1.25, ry - 0.375), (cx - 1.25, ry)); seg((cx + 1.25, ry - 0.375), (cx + 1.25, ry))
    m = np.asarray(im.filter(ImageFilter.GaussianBlur(0.8)), np.float32) / 255
    m = m * np.clip(0.93 + 0.10 * hi + 0.05 * mid - 0.35 * sc, 0.45, 1)
    rgb = rgb * (1 - m[..., None]) + np.array([222, 222, 218]) * m[..., None]
    save("qa16_court.jpg", rgb, 88)


def paints():
    n = 1024
    a, b, c = fnoise(n, 1.0, 2, 60, 31), fnoise(n, 0.5, 100, 500, 32), fnoise(n, 0.9, 8, 200, 33)
    scr = strokes(n, 260, 34, (60, 700), (1, 3), curve=0.1, alpha=(0.2, 0.8))
    steel = np.array([128, 126, 120], np.float32)

    def coat(col, thr, seed, sc=0.5, edge=None):
        """Paint worn to steel where the noise exceeds thr."""
        w = np.clip((fnoise(n, 0.95, 3, 220, seed) + 0.35 * b - thr) * 4, 0, 1)
        w = np.maximum(w, np.clip(scr * sc * 1.6, 0, 1))
        p = np.array(col, np.float32) * (1 + 0.035 * a + 0.02 * b)[..., None]
        s = steel * (1 + 0.10 * a + 0.05 * b)[..., None]
        return p * (1 - w[..., None]) + s * w[..., None]
    save("qa16_yellow.jpg", coat((205, 178, 38), 1.55, 35, 0.35))
    save("qa16_yellow_worn.jpg", coat((184, 160, 54), -0.30, 36, 0.9))
    blk = np.array([44, 46, 49], np.float32) * (1 + 0.07 * a + 0.05 * b)[..., None]
    dust = np.clip(c - 1.0, 0, 2)[..., None]
    save("qa16_black.jpg", blk + dust * np.array([16, 15, 13]) + scr[..., None] * 22)
    save("qa16_ktop.jpg", np.array([104, 106, 110], np.float32) * (1 + 0.05 * a + 0.06 * b)[..., None] + dust * 12 - scr[..., None] * 18)
    save("qa16_railpaint.jpg", coat((142, 50, 36), 1.35, 37, 0.4)[:512, :512])
    # rails: v = 0.25 is the top of the tube, ground down to dark steel, orange-red paint below (v1_114, v2_060)
    m, w = 256, 1024
    v = (np.arange(m) + 0.5) / m
    up = np.cos((v - 0.25) * 2 * np.pi)[:, None] + 0.22 * fnoise(1024, 1.0, 4, 90, 38)[:m] + 0.10 * b[:m]
    t = np.clip((up - 0.30) * 5, 0, 1)[..., None]
    paint = coat((142, 50, 36), 1.45, 39, 0.3)[:m]
    st = np.array([92, 88, 84], np.float32) * (1 + 0.10 * a[:m] + 0.08 * b[:m])[..., None] + np.clip(up - 0.93, 0, 1)[..., None] * 380
    save("qa16_rail.jpg", (paint * (1 - t) + st * t)[::-1])
    # copings: brown-red paint dulled by wax and wear, bare on the top in long patches (y2_014, hd_188, v1_006: 0.6 of the
    # brightness of the deck, only slightly warmer); one repeat = 4 m
    W = 2048
    a4 = fnoise(W, 1.1, 1, 14, 43, aniso=(1, 3), m=m) + 0.35 * fnoise(W, 0.8, 20, 300, 44, m=m)
    up = np.cos((v - 0.25) * 2 * np.pi)[:, None]
    t = np.clip((up - 0.62 + 0.30 * a4) * 3, 0, 1)[..., None] * 0.85
    red = np.array([112, 76, 68], np.float32) * (1 + 0.06 * a4 + 0.05 * fnoise(W, 0.5, 40, 400, 45, m=m))[..., None]
    bare = np.array([92, 82, 79], np.float32) * (1 + 0.10 * fnoise(W, 0.6, 10, 300, 46, m=m))[..., None] + np.clip(up - 0.95, 0, 1)[..., None] * 700
    save("qa16_coping.jpg", (red * (1 - t) + bare * t)[::-1])
    # 2026 (video of 25.08.2026): the paint is gone, nearly black waxed steel with a little brown left
    save("qa17_coping.jpg", ((red * np.array([.60, .72, .76], np.float32)) * (1 - t) + bare * .74 * t)[::-1])
    save("qa17_railpaint.jpg", coat((116, 50, 38), 0.75, 47, 0.7)[:512, :512] * np.array([.94, .92, .92], np.float32))
    save("qa16_red.jpg", coat((176, 34, 44), 2.2, 40, 0.1)[:256, :256])
    save("qa16_joint.jpg", (np.array([104, 102, 98], np.float32) * (1 + 0.12 * c)[..., None])[:256, :256])
    # brown stained planks: fibres along u
    g = fnoise(n, 0.8, 2, 400, 41, aniso=(9, 1))
    k = fnoise(n, 1.0, 2, 30, 42, aniso=(4, 1))
    save("qa16_wood.jpg", np.array([118, 104, 90], np.float32) * (1 + 0.10 * g + 0.08 * k)[..., None])
    save("qa16_wood_dark.jpg", np.array([84, 74, 68], np.float32) * (1 + 0.12 * g + 0.10 * k)[..., None])
    top = np.clip(np.cos((v[::-1] - 0.75) * 2 * np.pi)[:, None] * 1.2 - 0.3 + 0.2 * b[:m], 0, 1)[..., None]
    save("qa16_rail_dark.jpg", np.array([50, 47, 45], np.float32) * (1 + 0.10 * a[:m] + 0.10 * b[:m])[..., None] * (1 - top)
         + np.array([98, 94, 90], np.float32) * (1 + 0.08 * b[:m])[..., None] * top)


def logo():
    W, H = 1024, 160
    im = Image.new("RGB", (W, H), (43, 45, 48))
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(FONT, 122)
    t = "FK-RAMPS.RU"
    bb = d.textbbox((0, 0), t, font=f)
    d.text(((W - bb[2] + bb[0]) / 2 - bb[0], (H - bb[3] + bb[1]) / 2 - bb[1]), t, font=f, fill=(222, 222, 218))
    n = fnoise(1024, 0.8, 4, 260, 51)[:H]
    a = np.asarray(im, np.float32)
    k = np.clip((n - 1.1) * 2, 0, 0.8)[..., None]
    save("qa16_logo.png", a * (1 - k) + np.array([48, 50, 53]) * k)


def board():
    """Rules board (fk_28): the layout and the heading are read from the photo, the small print is only suggested."""
    W, H = 700, 1172
    im = Image.new("RGB", (W, H), (38, 36, 38))
    d = ImageDraw.Draw(im)
    f1, f2, f3 = (ImageFont.truetype(FONT, k) for k in (54, 30, 46))
    y = 46
    for t in ("ПРАВИЛА", "ПОВЕДЕНИЯ", "В ЭКСТРИМ-", "ПАРКЕ"):
        d.text((46, y), t, font=f1, fill=(238, 236, 232))
        y += 62
    d.polygon([(560, 60), (650, 60 + 150), (470, 60 + 150)], fill=(214, 70, 60))
    d.polygon([(560, 92), (626, 198), (494, 198)], fill=(238, 236, 232))
    d.rectangle((554, 120, 566, 164), fill=(38, 36, 38)); d.rectangle((554, 174, 566, 186), fill=(38, 36, 38))
    rng = np.random.default_rng(3)
    for x in (46, 366):
        yy = 330
        for p in range(5):
            for k in range(int(rng.integers(3, 6))):
                d.rectangle((x, yy, x + int(rng.uniform(190, 286)), yy + 6), fill=(176, 174, 172))
                yy += 15
            yy += 16
    d.text((46, 740), "103", font=f3, fill=(238, 236, 232)); d.text((366, 740), "112", font=f3, fill=(238, 236, 232))
    for x in (46, 366):
        yy = 815
        for k in range(8):
            d.rectangle((x, yy, x + int(rng.uniform(170, 286)), yy + 6), fill=(150, 148, 146))
            yy += 16
    for k in range(5):
        cx = 150 + k * 100
        d.ellipse((cx - 34, 990, cx + 34, 1058), fill=(238, 236, 232)); d.ellipse((cx - 26, 998, cx + 26, 1050), fill=(214, 70, 60) if k in (0, 2) else (38, 36, 38))
    save("qa16_board_rules.png", np.asarray(im, np.float32))


def green():
    """Grass and birch leaves toned to the spring colours of the later frames (v1_050, v1_100)."""
    g = np.asarray(Image.open(OUT / "grass.png").convert("RGB"), np.float32)
    med = np.median(g.reshape(-1, 3), axis=0)
    t = np.array([88, 97, 58], np.float32)
    n = fnoise(1024, 1.3, 1, 20, 71)[..., None]
    save("qa16_grass.jpg", t + (g - med) * 1.05 + n * np.array([5, 3, 2]))
    l = Image.open(OUT / "leaves_birch.png").convert("RGBA")
    a = np.asarray(l, np.float32)
    c = a[..., :3] * np.array([1.0, 0.90, 1.15])
    c = c.mean(axis=2, keepdims=True) * 0.22 + c * 0.78
    Image.fromarray(np.dstack([np.clip(c, 0, 255), a[..., 3]]).astype(np.uint8)).save(OUT / "qa16_leaves_birch.png", optimize=True)


def pavers():
    """Small grey pavers of the paths and their light border, toned to v1_050."""
    for src, dst, t, k in (("pavers9.png", "qa16_path.jpg", (117, 116, 115), 0.45), ("pavers9_edge.png", "qa16_path_edge.jpg", (170, 161, 154), 0.6)):
        g = np.asarray(Image.open(OUT / src).convert("RGB"), np.float32)
        l = g.mean(axis=2, keepdims=True)
        save(dst, np.array(t, np.float32) + (l - np.median(l)) * k)
        for e in ("_n", "_r"):
            f = OUT / (src[:-4] + e + ".png")
            if f.exists():
                save(dst[:-4] + e + ".jpg", np.asarray(Image.open(f).convert("RGB"), np.float32), 92)


def houses():
    """Fronts of the houses across the street, drawn from the layout seen in fk_sajt_14, 17, 18 and 20: the brick house of nine
    storeys (left half of the image: the part that stands forward, right half: the part set back) and a five-storey house."""
    rng = np.random.default_rng(5)
    W, H = 1024, 1024
    n = fnoise(1024, 1.0, 2, 300, 81)[..., None]
    brick = np.array([176, 131, 109], np.float32) + n * 7
    brick[::4] -= 9
    im = Image.fromarray(np.clip(brick, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    top, st = 78, 100                                            # attic, storey of 2.65 m
    glass = [(92, 104, 118), (120, 130, 140), (70, 78, 90), (150, 156, 160)]
    skin = [(196, 196, 192), (206, 202, 190), (176, 184, 190), (150, 168, 140), (188, 180, 168), (214, 214, 212), (170, 134, 114)]

    def window(x, y, w, h):
        d.rectangle((x - 3, y - 3, x + w + 3, y + h + 3), fill=(214, 212, 206))
        d.rectangle((x, y, x + w, y + h), fill=glass[rng.integers(0, 3)])
        d.line((x + w * 0.55, y, x + w * 0.55, y + h), fill=(214, 212, 206), width=3)

    def loggia(x, y, w):
        s = skin[rng.choice(len(skin), p=[.24, .18, .16, .10, .10, .14, .08])]
        d.rectangle((x, y, x + w, y + st - 6), fill=tuple(int(c * .8) for c in s))
        d.rectangle((x, y + st - 46, x + w, y + st - 8), fill=s)
        d.rectangle((x, y + st - 8, x + w, y + st - 2), fill=(120, 112, 104))
        k = int(rng.integers(3, 6))
        g = glass[rng.integers(0, 4)]
        for i in range(k):
            d.rectangle((x + 4 + i * (w - 6) / k, y + 8, x + (i + 1) * (w - 6) / k, y + st - 50), fill=g)

    for x0, wins, logs in ((0, (28,), ((92, 112), (212, 120))), (512, (26, 64), ((120, 118), (246, 122)))):
        for f in range(9):
            y = top + f * st
            for x in wins:
                window(x0 + x, y + 26, 24, 40)
            for x, w in logs:
                if f == 8:                                       # ground floor: plain windows
                    window(x0 + x + 12, y + 24, 34, 44)
                    window(x0 + x + w - 50, y + 24, 34, 44)
                else:
                    loggia(x0 + x, y + 2, w)
        for x in (150, 330, 440):
            d.ellipse((x0 + x, 36, x0 + x + 9, 45), fill=(60, 44, 38))
        d.rectangle((x0, 0, x0 + 512, 9), fill=(120, 104, 96))
    d.rectangle((0, 980, W, H), fill=(128, 122, 116))
    d.rectangle((505, 0, 512, H), fill=(120, 78, 60))
    save("qa16_house9.jpg", np.asarray(im.filter(ImageFilter.GaussianBlur(0.7)), np.float32) + n * 3)
    n = fnoise(1024, 1.0, 2, 300, 83, m=512)[..., None]
    im = Image.fromarray(np.clip(np.array([204, 188, 162], np.float32) + n * 6, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    for f in range(5):
        for i in range(12):
            window(22 + i * 85, 62 + f * 88, 40, 50)
    d.rectangle((0, 0, 1024, 14), fill=(150, 138, 124))
    d.rectangle((0, 492, 1024, 512), fill=(138, 130, 122))
    save("qa16_house5.jpg", np.asarray(im.filter(ImageFilter.GaussianBlur(0.6)), np.float32) + n * 3)


def street():
    """Asphalt of the street, the hedge and one section of the park fence, 3.0 x 2.2 m (fk_sajt_14, 18 and 20)."""
    n, m = fnoise(512, 0.6, 2, 250, 91)[..., None], fnoise(512, 1.6, 1, 12, 92)[..., None]
    save("qa16_road.jpg", np.array([112, 112, 113], np.float32) + n * 6 + m * 5)
    n, m = fnoise(512, 0.4, 10, 200, 93)[..., None], fnoise(512, 1.2, 1, 40, 94)[..., None]
    save("qa16_hedge.jpg", np.array([58, 70, 40], np.float32) + n * np.array([15, 17, 10]) + m * np.array([7, 9, 5]))
    k = 4
    im = Image.new("RGBA", (512 * k, 512 * k), (26, 27, 29, 0))
    d = ImageDraw.Draw(im)
    bar = (26, 27, 29, 255)
    px, pz = 512 * k / 3.0, 512 * k / 2.2
    for i in range(24):
        x = (i + 0.5) * 0.125 * px
        d.rectangle((x - 0.013 * px, 0.06 * pz, x + 0.013 * px, 512 * k), fill=bar)
    for z in (0.20, 1.92):
        d.rectangle((0, z * pz - 0.025 * pz, 512 * k, z * pz + 0.025 * pz), fill=bar)
    d.rectangle((0, 0, 0.045 * px, 512 * k), fill=bar)
    d.rectangle((512 * k - 0.045 * px, 0, 512 * k, 512 * k), fill=bar)
    im.resize((512, 512), Image.LANCZOS).save(OUT / "qa16_far_fence.png", optimize=True)
    print("qa16_far_fence.png")


def corner():
    """Gravel strip, soil of the planter, spring leaves of the willows, bumper-car pavilion (v2_168, v2_198, v2_207)."""
    a, b, m = fnoise(1024, 0.25, 40, 500, 101)[..., None], fnoise(1024, 0.3, 40, 500, 102)[..., None], fnoise(1024, 1.3, 1, 14, 103)[..., None]
    save("qa16_gravel.jpg", np.array([146, 133, 127], np.float32) + a * 15 + b * np.array([7, 1, -5]) + m * np.array([6, 6, 5]), 85)
    a, m = fnoise(1024, 0.6, 12, 400, 104)[..., None], fnoise(1024, 1.2, 1, 24, 105)[..., None]
    g = np.clip(m - 0.4, 0, 1.4)
    save("qa16_soil.jpg", np.array([78, 72, 61], np.float32) + a * 11 + m * 4 + g * np.array([-4, 9, -10]), 85)
    l = np.asarray(Image.open(OUT / "leaves_birch.png").convert("RGBA"), np.float32)
    c = l[..., :3].mean(axis=2, keepdims=True)
    c = c / np.median(c[l[..., 3] > 128]) * np.array([158, 164, 84], np.float32)
    Image.fromarray(np.dstack([np.clip(c, 0, 235), l[..., 3]]).astype(np.uint8)).save(OUT / "qa16_leaves_willow.png", optimize=True)
    print("qa16_leaves_willow.png")
    b = np.asarray(Image.open(OUT / "bark.png").convert("RGB"), np.float32)
    save("qa16_bark_willow.jpg", np.array([116, 108, 94], np.float32) + (b - np.median(b.reshape(-1, 3), axis=0)) * 1.2, 85)
    n = fnoise(256, 0.7, 2, 90, 107, aniso=(1, .12))[..., None]
    k = np.array([166, 112, 64], np.float32) + n * 9
    k[:, ::32] *= 0.62
    save("qa16_kiosk.jpg", k, 85)
    g, k = fnoise(512, 0.8, 2, 250, 108, aniso=(9, 1)), fnoise(512, 1.0, 2, 30, 109, aniso=(4, 1))
    save("qa16_wood_light.jpg", np.array([172, 160, 144], np.float32) * (1 + 0.09 * g + 0.07 * k)[..., None], 85)
    # upper half: striped roof; band below it: rainbow fascia; lower part: open dark front with posts
    im = Image.new("RGB", (1024, 1024), (92, 158, 122))
    d = ImageDraw.Draw(im)
    rng = np.random.default_rng(9)
    for i in range(20):
        x = i * 1024 / 20
        d.rectangle((x, 0, x + 26, 511), fill=[(110, 176, 138), (126, 182, 150), (84, 150, 110)][i % 3])
        d.rectangle((x + 34, 0, x + 40, 511), fill=(214, 160, 92))
    for y in range(0, 512, 128):
        d.rectangle((0, y, 1024, y + 7), fill=(196, 170, 120))
    d.rectangle((826, 40, 946, 470), fill=(226, 230, 228))
    band = [(214, 72, 62), (222, 120, 70), (86, 156, 190), (62, 96, 160), (120, 72, 150), (196, 74, 120)]
    for i in range(12):
        d.rectangle((i * 1024 / 12, 512, (i + 1) * 1024 / 12, 620), fill=band[(i // 2) % 6])
    d.rectangle((0, 620, 1024, 1024), fill=(48, 38, 62))
    for i in range(60):
        x, y = rng.uniform(0, 1024), rng.uniform(680, 960)
        d.rectangle((x, y, x + rng.uniform(8, 40), y + rng.uniform(8, 40)), fill=band[rng.integers(0, 6)] if rng.random() < .35 else (70, 58, 84))
    for i in range(8):
        x = 20 + i * 140
        d.rectangle((x, 620, x + 18, 1024), fill=(168, 178, 196))
    d.rectangle((0, 1000, 1024, 1024), fill=(70, 82, 150))
    n = fnoise(1024, 0.8, 3, 300, 106)[..., None]
    save("qa16_funfair.jpg", np.asarray(im.filter(ImageFilter.GaussianBlur(1.2)), np.float32) + n * 6, 85)


def spray():
    """Turquoise overspray on the pavers beside M1: droplets thinning out to the right and down, as in ya_u23."""
    W, H = 768, 512
    rng = np.random.default_rng(77)
    cl = fnoise(W, 1.3, 2, 20, 78, m=H)
    x, y = np.meshgrid(np.arange(W) / W, np.arange(H) / H)
    d = np.exp(-((y - 0.10 - 0.62 * np.clip(x - 0.10, 0, 1)) / 0.16) ** 2) * np.clip(x / 0.12, 0, 1) * np.clip((0.98 - x) / 0.45, 0, 1)
    p = np.clip(d * (0.62 + 0.30 * cl), 0, 1) * np.clip(np.minimum(np.minimum(x, 1 - x), np.minimum(y, 1 - y)) / 0.04, 0, 1)
    im = Image.new("L", (W, H), 0)
    dr = ImageDraw.Draw(im)
    for _ in range(15000):
        a, b = rng.integers(0, W), rng.integers(0, H)
        if rng.uniform() < p[b, a]:
            r = rng.uniform(0.8, 2.1)
            dr.ellipse([a - r, b - r, a + r, b + r], fill=255)
    c = np.array([88, 142, 132], np.float32) + 7 * fnoise(W, 0.8, 4, 200, 79, m=H)[..., None]
    save("qa16_spray_teal.png", np.dstack([c, np.asarray(im, np.float32)]))


def litter():
    """Last year's leaves gathered against the boxes (v1_114, ya_u16) and in the niche of the gap (v2_138, v2_159): 4 x 1 m,
    dense along the upper edge of the picture. And the torn paper notice on the L wall (en1UcQ50gLU_kadr3), drawn anew."""
    W, H = 1024, 256
    rng = np.random.default_rng(81)
    im = Image.new("RGBA", (W * 2, H * 2), (84, 62, 44, 0))
    dr = ImageDraw.Draw(im)
    cl = fnoise(W, 1.2, 2, 24, 82, m=H)
    n = 0
    while n < 2600:
        x, v = rng.integers(0, W), rng.exponential(0.13)
        y = int(v * H)
        if y >= H - 6 or y < 3 or rng.uniform() > np.clip(0.55 + 0.4 * cl[y, x], 0.08, 1):
            continue
        n += 1
        a, L, w = rng.uniform(0, np.pi), rng.uniform(3.0, 7.0) * 2, rng.uniform(0.35, 0.6)
        u = np.linspace(0, 1, 7)
        prof = np.sin(np.pi * u) ** 0.8 * L * w / 2
        pts = np.r_[np.c_[(u - 0.5) * L, prof], np.c_[(u - 0.5) * L, -prof * rng.uniform(0.5, 1)][::-1]]
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        c = np.array([[98, 76, 56], [78, 60, 46], [116, 92, 66], [62, 50, 42], [100, 68, 48]][rng.integers(0, 5)]) + rng.integers(-10, 10)
        q = pts @ R.T + [2 * x, 2 * y]
        for dx in (-2 * W, 0, 2 * W):
            dr.polygon([tuple(k) for k in q + [dx, 0]], fill=(*[int(k) for k in c], 255))
    a = np.asarray(im.resize((W, H), Image.BOX), np.float32)
    save("qa16_litter.png", np.dstack([np.where(a[..., 3:] > 8, a[..., :3], [84, 62, 44]), np.where(a[..., 3] > 110, 255, 0)]))
    save("qa16_teal.jpg", np.array([96, 156, 164]) + 9 * fnoise(256, 1.6, 2, 80, 84)[..., None])
    im = Image.new("RGB", (560, 400), (206, 208, 214))
    dr = ImageDraw.Draw(im)
    dr.rectangle([150, 14, 520, 26], fill=(120, 124, 136))
    dr.rectangle([190, 40, 430, 50], fill=(110, 114, 128))
    for y in range(70, 196, 13):
        dr.rectangle([60, y, rng.integers(380, 520), y + 4], fill=(150, 154, 166))
    for i, x in enumerate(range(50, 540, 88)):                     # row of small exercise figures
        dr.ellipse([x + 14, 216, x + 30, 232], fill=(64, 72, 88))
        dr.line([(x + 22, 232), (x + 20 + 5 * (i % 3), 276)], fill=(64, 72, 88), width=9)
        dr.line([(x + 2, 252 - 6 * (i % 2)), (x + 44, 250 + 8 * (i % 3))], fill=(64, 72, 88), width=5)
        dr.line([(x + 20 + 5 * (i % 3), 276), (x + 6, 318)], fill=(64, 72, 88), width=7)
        dr.line([(x + 20 + 5 * (i % 3), 276), (x + 40, 316 - 10 * (i % 2))], fill=(64, 72, 88), width=7)
    dr.rectangle([260, 356, 470, 362], fill=(160, 164, 174))
    n = fnoise(560, 1.4, 1, 60, 83, m=400)[..., None]
    save("qa16_notice.jpg", np.asarray(im, np.float32) + 6 * n - 8)


def mark():
    """Dirty yellowed paint of the FK mark on the end of the spine, from the sharpened frame hd_188 (see FK_MARK in build_scene16)."""
    import re
    import cv2
    import shapely
    import sharp16
    import terrain16
    import views16
    src = (Path(__file__).parent / "build_scene16.py").read_text(encoding="utf-8")
    lines = eval(re.search(r"FK_MARK = (\[\[.*?\]\])\n", src, re.S).group(1))
    x0, y0, x1, y1 = eval(re.search(r"FK_BOX = (\(.*?\))", src).group(1))
    a, b = [np.array(terrain16.M["top"][k][i], float) for k, i in (("S1", -1), ("S2", 0))]
    x, y = np.meshgrid(np.arange(x0, x1, 0.5), np.arange(y0, y1, 0.5))
    X = np.stack([(a[0] + b[0]) / 2 - (x - 450) / 1000, np.full(x.shape, a[1] + 0.004), a[2] + 0.05 - y / 1000], -1)
    q = views16.proj(views16.load("hd_188"), X.reshape(-1, 3))[0].reshape(*x.shape, 2).astype(np.float32)
    im = cv2.remap(sharp16.load("hd_188"), (q[..., 0] + 0.5) * sharp16.K - 0.5, (q[..., 1] + 0.5) * sharp16.K - 0.5, cv2.INTER_CUBIC)
    g = shapely.unary_union([shapely.LineString(l).buffer(13, cap_style="flat") for l in lines])
    out = (~shapely.contains_xy(g, x, y)).astype(np.uint8)
    save("qa16_fk_mark.jpg", cv2.inpaint(im, out, 5, cv2.INPAINT_TELEA)[:, :, ::-1].astype(np.float32) * 1.35)


def wall17():
    """The base wall concrete as JPEG: 1.4 MB less in the download, which has to stay under 25 MB."""
    for sfx in ("", "_n", "_r"):
        save(f"qa17_wall{sfx}.jpg", np.asarray(Image.open(OUT / f"wall{sfx}.png").convert("RGB"), np.float32), 90)


def ride():
    """Flat colours of the balloon ride: blue, red, white, orange."""
    im = np.zeros((32, 128, 3), np.float32)
    for i, c in enumerate(((22, 92, 178), (196, 34, 40), (222, 220, 214), (224, 92, 40))):
        im[:, 32 * i:32 * i + 32] = c
    save("qa17_ride.jpg", im, 95)


def canopy():
    """Clouded plastic roof of the shelter and its brown boards (press photos of 2026)."""
    a, b = fnoise(512, 1.3, 1, 40, 71), fnoise(512, 0.6, 20, 200, 72)
    save("qa17_roof.jpg", np.array([214, 205, 182], np.float32) * (1 + 0.05 * a + 0.03 * b)[..., None])
    g, k = fnoise(512, 0.8, 2, 200, 73, aniso=(9, 1)), fnoise(512, 1.0, 2, 30, 74, aniso=(4, 1))
    save("qa17_wood_red.jpg", np.array([84, 54, 45], np.float32) * (1 + 0.09 * g + 0.08 * k)[..., None])


def placeholder():
    n = fnoise(1024, 1.0, 1, 200, 61)
    for nm, sz in (("qa16_mural_F1.jpg", (8192, 512)), ("qa16_mural_bowl.jpg", (1024, 1024))):
        if not (OUT / nm).exists():
            Image.fromarray(np.stack([(158 + 4 * n).clip(0, 255).astype(np.uint8)] * 3, -1)).resize(sz).save(OUT / nm, quality=85)


ALL = {"concrete": concrete, "court": court, "paints": paints, "logo": logo, "board": board, "green": green, "pavers": pavers, "houses": houses, "street": street, "corner": corner, "spray": spray, "litter": litter, "mark": mark, "canopy": canopy, "wall17": wall17, "ride": ride, "placeholder": placeholder}
if __name__ == "__main__":
    for k in (sys.argv[1:] or ALL):
        ALL[k]()
