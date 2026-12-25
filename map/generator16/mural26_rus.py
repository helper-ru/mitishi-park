"""Wall of 2026, s 11.26 .. 17.21 m: the Russian panel. Girl in a red kerchief, woman in a flower wreath with a pearl kokoshnik, baby, warrior in a helmet, mountains, sky with doves, birches.

The outlines are in panel26_rus.json: read by hand on the straightened video of 2026 (reference only), s and z in metres, colours are my own."""
import json
import os

import cv2
import numpy as np

from paint26 import curve, ell, trunk

RANGE = (10.8, 17.4)
K = "#141719"
WHITE = "#eae7e4"
PANEL = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "panel26_rus.json")))


def shapes(c, group):
    """Fields, strokes, airbrush spots, pearls and mail of one group. c / e = keep the next items inside an outline / stop that."""
    base = c.clip
    for t, *q in PANEL[group]:
        if t == "f":
            col, P, soft, cv, a = q
            c.fill(curve(P, True) if cv else P, col, max(soft, .0015), a)
        elif t == "d":
            c0, p0, c1, p1, P, soft, cv = q
            c.grad(curve(P, True) if cv else np.array(P), c0, p0, c1, p1, max(soft, .0015))
        elif t == "l":
            col, P, w, soft, a, tp, cv = q
            c.line(curve(P) if cv and len(P) > 2 else np.array(P) if len(P) > 2 else np.array([np.linspace(u, v, 12) for u, v in zip(*P)]).T, w, col, max(soft, .0012), a, tp)
        elif t == "g":
            col, p, rx, ry, a, rot = q
            c.glow(p, rx, ry, col, a, rot)
        elif t == "b":
            pearls(c, *q)
        elif t == "m":
            mail(c, *q)
        elif t == "c":
            c.clip = [curve(q[0], True) if q[1] else np.array(q[0])]
        else:
            c.clip = base
    c.clip = base


def pearls(c, col, P, r, step, core):
    """String of flat white beads with a grey edge, core = tone of the middle."""
    P = curve(P) if len(P) > 2 else np.array(P)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    for t in np.linspace(0, d[-1], max(2, int(round(d[-1] / step)) + 1)):
        o = np.interp(t, d, P[:, 0]), np.interp(t, d, P[:, 1])
        c.fill(ell(o, r * 1.10, n=18), "#a9a3a4", .001, .65)
        c.fill(ell(o, r, n=18), col, .001)
        if core:
            c.fill(ell(o, r * .5, n=14), core, .002, .8)


def mail(c, col, P, dx, r, a):
    """Rows of dots inside the outline P."""
    P = np.array(P)
    q = (P * 1000).astype(np.int32)
    for i, z in enumerate(np.arange(P[:, 1].min(), P[:, 1].max(), dx * .87)):
        for x in np.arange(P[:, 0].min() + dx / 2 * (i % 2), P[:, 0].max(), dx):
            if cv2.pointPolygonTest(q, (x * 1000, z * 1000), True) > r * 1300:
                c.fill(ell((x, z), r, n=10), col, .0015, a)


def background(c):
    """White ground, birch strips and hazes between the figures."""
    g, f = c.glow, c.fill
    f([(11.24, -.1), (11.24, 1.85), (17.3, 1.85), (17.3, -.1)], WHITE)
    # behind the girl
    f([(12.03, 1.80), (12.06, 1.80), (12.075, 1.2), (12.075, .80), (12.055, .80), (12.045, 1.3)], 70, .010, .9)
    g((12.10, 1.0), .045, .22, 120, .85)
    g((12.09, 1.55), .035, .22, 170, .6)
    for x, z, a, b, r in ((12.095, 1.602, .046, .024, 0), (12.10, 1.417, .052, .032, 4), (12.143, 1.228, .032, .034, -30), (12.09, 1.10, .036, .024, -20)):
        g((x, z - .012), a * 1.1, b * 1.2, 90, .6)
        f(curve([(x - a, z - b * .2), (x - a * .5, z + b * .7), (x + a * .3, z + b * .8), (x + a, z), (x + a * .55, z - b * .7), (x - a * .3, z - b * .85)], True), 30, .004)
    for x, z, a, b, k in ((12.55, 1.68, .22, .06, .9), (12.43, 1.48, .08, .14, .55), (12.62, 1.61, .10, .04, .5), (12.36, 1.25, .06, .12, .25)):
        g((x, z), a, b, "#eba36d", k)
    # birch and glow behind the woman, right of the girl
    g((13.01, .92), .07, .20, "#ecc0aa", .8)
    f([(13.025, 1.80), (13.06, 1.80), (13.075, 1.1), (13.08, .55), (13.05, .55), (13.05, 1.1)], 84, .012, .85)
    g((13.10, 1.5), .035, .35, 150, .75)
    g((13.14, .92), .07, .25, 120, .85)
    g((13.16, .72), .07, .12, 104, .8)
    for x, z, a, b in ((13.12, 1.55, .035, .030), (13.155, 1.39, .034, .028), (13.17, 1.19, .036, .034), (13.145, 1.00, .042, .034)):
        g((x, z - .01), a * 1.2, b * 1.3, 100, .7)
        f(curve([(x - a, z + b * .3), (x - a * .3, z + b * .8), (x + a * .5, z + b * .7), (x + a, z), (x + a * .1, z - b), (x - a * .6, z - b * .4)], True), 32, .004)
    g((13.18, 1.70), .05, .025, 40, .9)
    g((13.32, 1.25), .06, .30, "#ecc7b6", .55)
    # orange sun haze behind the baby and the warrior
    for x, z, a, b, col, k in ((14.62, 1.45, .16, .16, "#ecaa7c", .9), (14.66, 1.47, .08, .10, "#e8905f", .5), (14.52, 1.25, .12, .16, "#efc6ae", .7), (14.72, .82, .05, .22, "#ecb9a4", .8), (14.42, 1.25, .05, .12, "#efd0c0", .5)):
        g((x, z), a, b, col, k)
    f(curve([(14.68, 1.80), (14.74, 1.62), (14.82, 1.50), (14.85, 1.30), (14.95, 1.30), (15.25, 1.58), (15.12, 1.80)], True), "#dfe0df", .010)
    c.line(curve([(14.66, 1.80), (14.72, 1.64), (14.80, 1.54), (14.838, 1.42), (14.85, 1.30)]), .018, 66, .005, .9)
    f([(14.77, 1.80), (14.862, 1.80), (14.862, 1.595), (14.81, 1.65)], "#df8a3c", .004)
    f([(15.045, 1.80), (15.10, 1.80), (15.095, 1.57), (15.05, 1.53)], "#ecb09a", .010, .9)
    g((14.76, 1.63), .05, .05, 60, .8)
    for x, z, a in ((14.935, 1.638, .044), (14.885, 1.522, .038), (14.990, 1.527, .036)):
        f(curve([(x - a, z - .004), (x - a * .5, z + a * .55), (x + a * .5, z + a * .55), (x + a, z - .004), (x + a * .6, z - a * .55), (x + a * .3, z - a * .1), (x - a * .4, z - a * .55)], True), 30, .004)


def birches(c):
    """Four birches at the right end of the panel."""
    g, f = c.glow, c.fill
    # four birches
    for a, b, v, lean, m in ((16.145, 16.425, 236, .02, [(16.32, 1.615, .055), (16.325, 1.42, .055), (16.33, .82, .040), (16.255, .625, .036), (16.32, .385, .050)]),
                             (16.42, 16.675, 228, .0, [(16.60, 1.68, .040), (16.54, 1.535, .044), (16.52, 1.0, .046), (16.47, .70, .040), (16.57, .58, .044)]),
                             (16.67, 16.95, 226, .015, [(16.77, 1.625, .044), (16.80, 1.235, .070), (16.78, .785, .064)]),
                             (16.95, 17.21, 214, .0, [(17.09, 1.59, .052), (17.07, 1.32, .062), (17.07, 1.02, .048), (17.03, .445, .052)])):
        trunk(c, a, b, [], v, 70, lean, z1=1.85, side=.12, fine=6)
        for z in np.arange(0, 1.8, .15):
            g((a + .07 + lean * (z - .85), z), .040, .14, 104, .50)
        f([(a - .004 + lean * -.8, -.05), (a - .004 + lean, 1.85), (a + .035 + lean, 1.85), (a + .030 - lean * .8, -.05)], 26, .012, .9)
        for x, z, r in m:
            g((x, z - .012), r, r * .7, 88, .6)
            r *= 1.12
            q = r * .60
            f(curve([(x - r, z - q * .2), (x - r * .5, z + q * .75), (x + r * .25, z + q), (x + r, z + q * .1), (x + r * .60, z - q * .85), (x + r * .30, z - q * .35), (x - r * .2, z - q * .6), (x - r * .6, z - q * .9)], True), 22, .004)
    f([(16.06, 1.85), (16.085, 1.2), (16.05, .5), (16.05, -.05), (16.16, -.05), (16.16, 1.85)], 140, .016, .7)
    c.line([(16.135, 1.85), (16.130, 1.2), (16.110, .5), (16.10, -.05)], .024, 60, .009, .8)


def draw(c):
    old = c.clip
    c.clip = [np.array([(11.262, -.1), (11.262, 1.85), (17.211, 1.85), (17.211, -.1)])]
    background(c)
    shapes(c, "sky")
    birches(c)
    for k in ("mountains", "girl", "warrior", "woman", "baby"):
        shapes(c, k)
    c.fill([(11.0, -.1), (17.3, -.1), (17.3, .022), (11.0, .022)], "#9a9693", .008, .9)
    c.clip = old
