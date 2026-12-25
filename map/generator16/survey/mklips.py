"""Lips of the transitions as they are built: straight pipes, sharp mitre corners and round bends.

The pipe was tracked with sub-pixel accuracy in the unrolled 2021 aerial photos (fk_01 from above for the plan, fk_02 and
fk_03 for the heights) and straight lines with bends were fitted to the track: residual 1-3 cm. Writes "lips" into
measure.json: v = corners x, y, bend radius (0 = mitre); dz = corrections of the traced heights along the lip, metres;
zy = exact heights by y where a pipe is straight between sharp breaks."""
import json
from pathlib import Path

F = Path(__file__).resolve().parents[1] / "measure.json"
# top of the L wall by y: a straight fall from a sharp break to the south end (fk_sajt_18, 20, 21 and 23)
L_TOP = [[11.78, .62], [16.88, 1.52], [19.24, 1.58]]
LIPS = {
    # pocket: from the end of the roll-in to the end of the spine
    "W": {"keys": ["Q2", "S1"], "v": [[7.85, 19.74, 0], [14.70, 13.05, 2.95], [20.47, 18.94, 2.4], [20.49, 25.24, 0]],
          "dz": [[0, .02], [7, .03], [9, .04], [11, 0], [30, 0]]},
    "S2": {"keys": ["S2"], "v": [[20.68, 25.24, 0], [20.68, 19.99, 2.8], [21.68, 18.93, 0]], "dz": []},
    "E": {"keys": ["Q3"],
          "v": [[18.44, 9.43, 0], [19.46, 8.11, 0], [22.17, 5.39, 0], [25.71, 2.68, 2.6], [29.05, 6.10, 0], [31.68, 6.12, 0],
                [35.17, 2.74, 3.1], [37.6, 2.71, 6], [39.6, 2.81, 6], [41.6, 2.81, 6], [42.9, 2.665, 4], [46.86, 2.675, 0]],
          "dz": [[0, -.06], [1, -.03], [2, .05], [4, .03], [6, .08], [7, .02], [9, .03], [12, -.02], [16, 0], [19, .01],
                 [20, .04], [22, .05], [24, .03], [26, .07], [29, .10], [30, .05], [31, 0], [40, 0]]},
    "Q4": {"keys": ["Q4"], "v": [[21.16, 4.92, 0], [20.64, 4.39, 0], [25.45, -0.34, 0], [45.36, -0.30, 4.7], [45.53, -4.97, 0]],
           "dz": []},
    "L": {"keys": ["L"], "v": [[31.57, 27.68, 0], [31.60, 26.90, 0], [35.62, 26.90, 3.9], [38.82, 23.56, 3.5], [38.80, 18.6, 0],
                               [38.825, 16.88, 0], [38.90, 11.78, 0]], "dz": [], "zy": L_TOP},
    "Lo": {"keys": ["L_out"], "v": [[31.57, 27.68, 0], [35.72, 27.67, 0], [39.33, 24.67, .8], [39.40, 19.0, 0], [39.447, 16.88, 0],
                                   [39.56, 11.78, 0]], "dz": [], "zy": L_TOP},
}
if __name__ == "__main__":
    M = json.loads(F.read_text(encoding="utf-8"))
    M["lips"] = LIPS
    F.write_text(json.dumps(M, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
