"""Court wall of 2023 between the lettering МЫТИЩИ and the bird, s 10.9 .. 17.4 m, z above the ground.

The only photograph of this part (W-Kjjj8rotg_thumb) looks along the wall: seven metres of paint are 35 pixels wide, unrolled they are a smear.
Order, colours and main outlines are from that frame (a pale blue figure with graphite ribbons, a maroon and brown shape, pink ground), the
rest between 14.5 and 15.5 m is on no photo and stays a plain sprayed ground. Everything here is drawn with my own shapes."""
import cv2
import numpy as np

from paint26 import PX, Z1, curve, ell, rgb

INK, WHT, PINK, ROSE, MAR = "#1b181d", "#ece6ea", "#c2808e", "#b4506c", "#571f35"
BLU, SKY, LAV, NAVY = "#7fa6bb", "#b4d0da", "#9a9cc0", "#4d5f83"
BIRD = [(16.36, 1.18), (16.2, 1.12), (15.85, 1.05), (15.62, 0.94), (15.5, 0.75), (15.46, 0.5), (15.52, 0.24), (15.66, -0.05)]      # left side of the bird (wall16.west_gap)


def shape(c, P, c0, p0, c1, p1, mid=None, rim=.075, ink=.03):
    """Field of a spray figure: white halo, black outline, colour that passes from one tone to another."""
    Q = np.vstack([P, P[:1]])
    c.line(Q, rim + ink, WHT, .003)
    c.line(Q, ink * 2, INK, .003)
    c.grad(P, c0, p0, c1, p1, .003, mid=mid)


def draw(c):
    old = c.clip
    edge = curve([(10.88, -0.1), (10.99, 0.16), (11.06, 0.45), (11.0, 0.80), (11.02, 1.08), (10.97, 1.34), (10.86, 1.52), (10.62, 1.70), (10.5, 1.80)])
    c.clip = [np.vstack([edge, [(17.34, 1.80), (17.34, 1.24), (16.98, 1.24), (16.7, 1.235)], curve(BIRD)])]
    c.grad([(10, -.2), (10, 2.3), (18, 2.3), (18, -.2)], ROSE, (12, -.05), PINK, (12, 1.15), .001)
    c.grad([(13.9, .7), (13.9, 2.3), (18, 2.3), (18, .7)], PINK, (15, .95), MAR, (15.4, 1.75), .06)
    for q, rx, rz, col, a in (((11.32, .62), .16, .30, "#d79aa4", .6), ((13.62, .10), .35, .10, "#d5688a", .7), ((14.75, .45), .35, .3, "#cc6f86", .6), ((15.25, .1), .3, .15, "#8f3350", .6)):
        c.glow(q, rx, rz, col, a)
    c.line(edge - [.045, 0], .05, "#3a4440", .003)                # the letters end with a dark line, a white one and the pink ground (thumb)
    c.clip, k = None, c.clip
    c.line(edge - [.055, 0], .035, "#3a4440", .003)
    c.line(edge, .055, WHT, .003)
    c.clip = k
    # pale blue arch over pink ground
    arch = curve([(10.98, 0.98), (11.02, 1.30), (11.20, 1.52), (11.46, 1.655), (11.72, 1.62), (11.98, 1.70), (12.14, 1.60), (12.16, 1.38), (12.02, 1.16), (11.78, 1.10), (11.56, 1.23), (11.32, 1.21), (11.14, 1.04)], True)
    # lavender field with a white one over it
    field = curve([(12.02, 1.72), (12.40, 1.735), (12.84, 1.72), (13.16, 1.58), (13.20, 1.30), (13.10, 1.08), (12.80, 1.02), (12.48, 1.08), (12.22, 1.30), (12.04, 1.52)], True)
    # blue lobes at the foot
    lobe = curve([(11.60, 0.74), (11.62, 0.46), (11.80, 0.20), (12.10, 0.07), (12.52, 0.05), (12.90, 0.15), (13.22, 0.36), (13.41, 0.64), (13.32, 0.82), (13.02, 0.80), (12.74, 0.64), (12.56, 0.44), (12.34, 0.52), (12.06, 0.60), (11.84, 0.72)], True)
    shape(c, field, LAV, (12.4, 1.1), "#a9aecb", (12.9, 1.6), "#8d90b4")
    c.fill(curve([(12.50, 1.70), (12.84, 1.70), (13.12, 1.58), (13.15, 1.50), (12.86, 1.52), (12.66, 1.58)], True), "#dfe3e8", .004)
    shape(c, arch, "#a9c9d4", (11.3, 1.6), BLU, (11.7, 1.15))
    shape(c, lobe, "#5f83ae", (12.2, .1), "#a9b2d2", (13.2, .7), "#8fb1cc")
    # two graphite ribbons that sweep down to the right, a white wedge between them
    c.fill(curve([(12.28, 0.72), (12.70, 0.88), (13.10, 0.98), (13.36, 0.90), (13.10, 0.80), (12.80, 0.64), (12.60, 0.52), (12.42, 0.58)], True), WHT)
    for L, w in (([(12.06, 1.70), (12.10, 1.42), (12.28, 1.16), (12.60, 0.98), (12.92, 0.93), (13.18, 0.95)], .24), ([(11.50, 1.22), (11.68, 1.00), (11.92, 0.80), (12.20, 0.64), (12.46, 0.54), (12.66, 0.47)], .20)):
        q = curve(L)
        c.line(q, w + .07, WHT, .003, taper=(.09, .05))
        c.line(q, w, INK, .003, taper=(.05, .02))
        c.line(q, w - .055, "#55535a", .003, taper=(.02, .0))
        c.line(q + [.03, .035], .030, "#c9c7cd", taper=(0, 0))
        c.line(q - [.03, .035], .022, "#2a272c", taper=(0, 0))
    c.fill(ell((12.13, .335), .055, .10, 24), "#24324c")
    c.line(curve([(12.98, 1.47), (13.06, 1.50), (13.14, 1.46)]), .030, INK, taper=(0, 0))
    for L, w, k in (([(11.10, 1.36), (11.34, 1.52), (11.58, 1.56)], .028, "#eef6f8"), ([(11.72, .56), (11.82, .36), (12.02, .20)], .026, "#eef6f8"), ([(13.02, .32), (13.22, .52), (13.27, .70)], .024, "#eef6f8"),
                    ([(11.24, 1.25), (11.42, 1.39), (11.74, 1.40)], .022, "#33415f"), ([(12.40, .18), (12.72, .28), (12.98, .54)], .022, "#33415f")):
        c.line(curve(L), w, k, taper=(0, 0), a=.9)
    # maroon top with brown folds that hang down to the right
    top = curve([(13.30, 1.58), (13.44, 1.695), (13.74, 1.705), (14.02, 1.64), (14.12, 1.46), (14.13, 1.18), (14.22, 0.84), (14.40, 0.50), (14.57, 0.22), (14.58, 0.10), (14.38, 0.18), (14.10, 0.42), (13.86, 0.74), (13.66, 1.08), (13.50, 1.32), (13.33, 1.44)], True)
    shape(c, top, "#8a2a3f", (13.7, 1.62), "#b08a55", (14.32, .4), "#a0705a")
    c.line(curve([(13.52, 1.44), (13.70, 1.24), (13.84, 0.98), (14.02, 0.68), (14.34, 0.30)]), .075, "#4b2028", taper=(0, 0))
    c.line(curve([(13.80, 1.54), (13.93, 1.24), (14.04, 0.94), (14.20, 0.64), (14.44, 0.30)]), .045, "#e2cfae", taper=(0, 0), a=.9)
    c.line(curve([(14.03, 1.48), (14.05, 1.18), (14.15, 0.84), (14.32, 0.54)]), .036, "#6d5030", taper=(0, 0))
    # white flame over the bird, dark ground above it
    flame = np.vstack([curve([(15.44, 0.60), (15.47, 0.92), (15.60, 1.16), (15.80, 1.32), (15.98, 1.36), (16.14, 1.49), (16.36, 1.53), (16.54, 1.43), (16.76, 1.41), (16.96, 1.50), (17.14, 1.48), (17.28, 1.36), (17.36, 1.18)]), [(17.36, .9), (16.0, .6)]])
    c.glow((17.42, 1.62), .34, .26, "#1d1018", .95)
    c.fill(flame, INK, .003)
    c.fill(flame + [.022, -.028], "#cbc5cc", .003)
    c.line(curve([(15.66, 1.10), (15.90, 1.24), (16.16, 1.30), (16.40, 1.36)]), .026, "#b3a7b6", taper=(0, 0))
    c.line(curve([(16.72, 1.32), (16.96, 1.40), (17.20, 1.38)]), .024, "#b3a7b6", taper=(0, 0))
    b = curve(BIRD)
    c.line(b, .05, WHT, .003)
    c.clip = old
    coping(c)


def coping(c):
    """Dark painted face of the coping as on the sharp frames east and west of here, passing softly into both; the two joints to the photographs are closed."""
    z = Z1 - (np.arange(c.h) + .5) / PX
    S = lambda a, b: slice(int(round((a - c.s0) * PX)), int(round((b - c.s0) * PX)))
    k = S(13.0, 17.36)
    s = c.s0 + (np.arange(k.start, k.stop) + .5) / PX
    foot = np.interp(s, [13.0, 13.9, 15.2, 17.36], [1.803, 1.80, 1.735, 1.705])
    a = np.clip((z[:, None] - foot[None]) * PX + .5, 0, 1) * np.clip((s - 13.2) / .9, 0, 1)[None]
    col = rgb("#4b4a47") + (rgb("#27252b") - rgb("#4b4a47")) * np.clip((s - 13.9) / 2.3, 0, 1)[:, None]
    im = c.im[:, k] * (1 - a[..., None]) + col[None] * a[..., None]
    # the last metre passes into the column of the photograph east of the joint
    e = S(17.38, 17.44)
    right = cv2.GaussianBlur(c.im[:, e].mean(axis=1, keepdims=True), (0, 0), sigmaX=.1, sigmaY=2)
    a = np.clip((s - 16.55) / .8, 0, 1)
    a = (a * a * (3 - 2 * a))[None] * np.clip((z - 1.50) / .06, 0, 1)[:, None]
    c.im[:, k] = im * (1 - a[..., None]) + right * a[..., None]
    for a0, b0, za, zb, w in ((17.30, 17.42, 1.10, 1.62, 5), (15.89, 15.98, .30, 1.08, 4)):
        k, r = S(a0, b0), slice(int((Z1 - zb) * PX), int((Z1 - za) * PX))
        q = c.im[r, k]
        m = np.sin(np.linspace(0, np.pi, q.shape[1]))[None, :, None]
        c.im[r, k] = q * (1 - m) + cv2.GaussianBlur(q, (0, 0), sigmaX=w, sigmaY=.6) * m
    c.line([(16.10, 1.112), (16.36, 1.176), (16.70, 1.232), (16.98, 1.238), (17.34, 1.238)], .022, "#cbc5cc", taper=(0, 0))
    hoop_frame(c)


def hoop_frame(c):
    """The frame of the backboard stood before the wall here (s 17.4 .. 18.3): its pale post and the cut-off dark field are replaced by the
    lines of the paint left and right of it, carried through."""
    S = lambda s: int(round((s - c.s0) * PX))
    at = lambda s, z, r=4: c.im[int((Z1 - z) * PX) - r:int((Z1 - z) * PX) + r, S(s) - r:S(s) + r].reshape(-1, 3).mean(axis=0)
    a, b = S(18.03), S(18.285)
    L, R = c.im[:, a - 4:a].mean(axis=1, keepdims=True), c.im[:, b:b + 4].mean(axis=1, keepdims=True)
    t = np.linspace(0, 1, b - a)[None, :, None]
    rows = int((Z1 - 1.54) * PX)
    c.im[:rows, a:b] = (L * (1 - t) + R * t)[:rows]
    white = curve([(17.44, 1.012), (17.56, 1.035), (17.72, 1.075), (17.90, 1.14), (18.08, 1.23), (18.27, 1.335), (18.32, 1.362)])
    ink = curve([(17.72, 1.018), (17.85, 1.065), (18.00, 1.125), (18.14, 1.19), (18.27, 1.262)])
    d0, d1, o0, o1 = at(17.95, 1.30), at(18.31, 1.46), at(17.95, 1.02), at(18.30, 1.14)
    c.grad(np.vstack([white, [(18.30, 1.36), (18.30, 1.505), (18.24, 1.53), (18.16, 1.552), (18.08, 1.565), (18.01, 1.56), (18.01, 1.30), (17.80, 1.25), (17.40, 1.25), (17.40, 1.02)]]), d0, (18.0, 1.3), d1, (18.29, 1.46), .003)
    c.grad(np.vstack([ink, [(18.30, 1.25), (18.30, 1.19), (18.10, 1.07), (17.84, 1.045)]]), o0, (17.9, 1.04), o1, (18.28, 1.18), .006)
    c.line(ink, .072, INK, .003, taper=(0, 0))
    c.line(white, .060, "#d9d3da", .003, taper=(0, 0))
