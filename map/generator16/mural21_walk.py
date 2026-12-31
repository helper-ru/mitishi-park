"""Wall along the walkway, s -21.2 .. -10.1 m: side of quarter Q1 and of the lower deck. Black band under the edge, chequerboard, grey and
red fields as on two photos of 2023 (map/REFERENCES.md), which show the wall up to s = -13.5. Further right only the white ground of the
paint: the red and black spots that stood there up to QA29 were on no photo and the owner did not know them (31.12.2026)."""
import numpy as np

from paint26 import curve

RANGE = (-21.5, -9.4)
WHITE, GREY, BLACK, RED = "#c6c8ba", "#6a6c69", "#17191c", "#a93a30"


def blot(c, x, z, a, b, rot, col, n=11, seed=None):
    """Camouflage spot with a ragged outline."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r = 1 + (sum(c.rng.normal(0, .17 / np.sqrt(j)) * np.cos(j * t + c.rng.uniform(0, 6.28)) for j in range(2, 8)) + c.rng.uniform(-.07, .07, n) if n > 13 else c.rng.uniform(-.34, .30, n))
    r = np.maximum(r, .35)
    u, v = a * r * np.cos(t), b * r * np.sin(t)
    k = np.radians(rot)
    c.fill(curve(np.column_stack([x + u * np.cos(k) - v * np.sin(k), z + u * np.sin(k) + v * np.cos(k)]), True, 5), col, .0018)


def draw(c):
    old = c.clip
    c.clip = [np.array([(-21.6, -.1), (-21.6, 1.40), (-9.3, 1.40), (-9.3, -.1)])]
    f = c.fill
    f(c.clip[0], WHITE)
    # chequerboard: three rows, every cell 0.155 x 0.34 m, the rows shifted
    for L, z0, z1 in ((((-18.38, -18.235), (-18.09, -17.92), (-17.78, -17.54)), .815, 1.20), (((-18.59, -18.44), (-18.27, -18.12), (-17.95, -17.79), (-17.63, -17.485), (-17.31, -17.155)), .49, .815), (((-18.20, -18.02), (-17.825, -17.67), (-17.56, -17.485)), .15, .49)):
        for a, b in L:
            f([(a, z0), (a, z1), (b, z1), (b, z0)], BLACK)
    f([(-18.09, 1.20), (-17.54, 1.20), (-17.56, .92), (-17.60, .80), (-17.80, .80), (-17.92, .86), (-18.09, .82)], BLACK)
    f([(-17.93, 1.12), (-17.92, 1.06), (-17.79, 1.05)], WHITE)
    f(curve([(-17.56, .50), (-17.44, .47), (-17.37, .46), (-17.36, .40), (-17.44, .36), (-17.49, .30), (-17.485, .15), (-17.56, .15)], True, 6), BLACK)
    f(curve([(-17.55, .42), (-17.50, .43), (-17.47, .38), (-17.51, .36)], True, 6), WHITE)
    # grey foot
    f([(-18.80, -.1), (-18.80, .78), (-18.69, .84), (-18.30, .56), (-18.0, .32), (-17.66, .10), (-17.44, -.06), (-17.44, -.1)], GREY)
    # grey diagonal field with its black shade
    f([(-17.56, 1.20), (-16.80, 1.20), (-16.62, 1.17), (-16.44, 1.02), (-16.33, .86), (-16.22, .72), (-16.10, .56), (-16.02, .42), (-16.05, .28), (-16.20, .10), (-16.36, .05), (-16.66, .32), (-16.90, .58), (-17.20, .77), (-17.56, .91)], GREY)
    f(curve([(-16.80, 1.19), (-16.64, 1.18), (-16.50, 1.08), (-16.42, .96), (-16.52, 1.0), (-16.62, 1.06), (-16.74, 1.06), (-16.80, 1.12)], True, 5), BLACK, a=.95)
    f(curve([(-17.02, .60), (-16.86, .64), (-16.72, .50), (-16.60, .32), (-16.66, .10), (-16.80, .10), (-16.86, .36), (-17.02, .50)], True, 5), BLACK)
    f([(-16.70, .12), (-16.70, -.1), (-16.52, -.1), (-16.52, .12)], BLACK)
    f(curve([(-17.20, .56), (-17.08, .58), (-17.0, .52), (-17.10, .48), (-17.20, .50)], True, 5), BLACK)
    f(curve([(-16.22, .82), (-16.10, .94), (-15.96, 1.0), (-15.97, .90), (-16.10, .84), (-16.18, .74)], True, 5), GREY)
    # second grey panel
    f([(-15.92, -.1), (-15.92, 1.20), (-15.10, 1.20), (-15.06, .60), (-15.0, -.1)], GREY)
    r = c.rng
    for x0, x1, z0, z1, n in ((-18.75, -18.35, .30, .72, 7), (-18.2, -17.8, .10, .42, 5), (-17.45, -16.75, .80, 1.12, 12), (-17.05, -16.3, .45, .80, 9), (-15.88, -15.15, .10, 1.10, 26)):
        for _ in range(n):
            x, z = r.uniform(x0, x1), r.uniform(z0, z1)
            blot(c, x, z, r.uniform(.03, .075), r.uniform(.010, .022), r.uniform(-50, -15), BLACK if r.random() < .6 else WHITE, 8)
    f(curve([(-15.56, .70), (-15.50, .80), (-15.40, .82), (-15.34, .74), (-15.35, .60), (-15.44, .54), (-15.54, .60)], True), RED)
    # red and white field cut by the black diagonal
    f([(-15.12, 1.20), (-10.0, 1.20), (-10.0, -.1), (-13.4, -.1), (-13.6, .02), (-14.76, .40), (-15.06, .55)], WHITE)
    c.line([(-15.12, 1.20), (-15.06, .55), (-14.70, .39)], .022, WHITE)
    f(curve([(-15.10, 1.20), (-14.5, 1.20), (-13.92, 1.20), (-13.76, 1.05), (-13.74, .84), (-13.86, .74), (-13.98, .82), (-14.10, .86), (-14.24, .84), (-14.36, .74), (-14.52, .70), (-14.66, .66), (-14.80, .48), (-14.92, .46), (-15.05, .56)], True, 6), RED)
    f([(-15.05, .54), (-14.76, .40), (-13.55, .02), (-13.35, -.1), (-14.55, -.1), (-14.86, .02), (-15.0, .16), (-15.20, .34), (-15.24, .52)], BLACK)
    f([(-15.42, .28), (-15.22, .34), (-15.12, .02), (-15.16, -.02)], RED)
    f([(-14.95, .10), (-14.44, -.02), (-14.40, -.1), (-14.92, -.1)], RED)
    for L in ([(-15.42, .28), (-15.22, .34), (-15.12, .0)], [(-14.95, -.05), (-14.95, .10), (-14.44, -.02)]):
        c.line(L, .010, WHITE)
    # side of the quarter: black triangle, white foot, black band along the curve and under the edge of the deck
    f([(-18.80, -.1), (-18.80, .95), (-18.9, .98), (-19.5, .55), (-19.22, .30), (-18.96, .02), (-18.92, -.1)], BLACK)
    import terrain16 as t16
    x = np.linspace(9.50, 11.95, 40)
    z = t16.quarter(x - 9.50, 1.27)
    s = -18.494 - (x - 9.494)
    top = np.column_stack([s, z + .03])
    d = np.gradient(top, axis=0)
    n = np.column_stack([d[:, 1], -d[:, 0]]) / np.linalg.norm(d, axis=1)[:, None]
    n *= np.sign(-n[:, 1:2])                                  # to the inside, downwards
    low = top + n * .14
    f(np.vstack([top + [0, .5], low[::-1]]), BLACK)
    f([(-18.60, 1.40), (-18.60, 1.165), (-9.3, 1.165), (-9.3, 1.40)], BLACK)
    c.clip = old
