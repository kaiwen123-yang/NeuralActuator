"""Input-only source identification for arXiv v2 Fig. 10, with no fitted offset or scaling.

Read the original PNG without editing. Evaluate the same first 500 ticks of
every OMX test trajectory and all four current channels. No model predictions
are loaded here. Distances quantify raster agreement, not physical error.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import cKDTree

from common import Pinned, sha, check, write_json, write_tsv


URL = "https://arxiv.org/html/2607.11734v2/Figs/fig_current_torque.png"
FIG_HASH = "85aa746a2720c4b67bfab22f7b798ed10d70fe485e1921f5889d417d219039e0"
# Manually read (left, top, right, bottom), x[0], x[400], (y0, value0), (y1, value1).
# Plot coordinates have the upper-left image pixel at (0, 0).
INPUTS = (
    (((222,493,656,799), 242,558,(495,50),(767,-50)),
     ((760,78,1173,384), 779,1080,(166,-100),(310,-200)),
     ((1272,77,1684,384), 1290,1591,(182,0),(329,-200)),
     ((1758,78,2199,384), 1778,2100,(167,400),(350,0))),
    (((215,1420,657,1726), 235,557,(1436,750),(1691,0)),
     ((760,1420,1173,1726), 779,1080,(1541,-100),(1670,-200)),
     ((1270,1420,1682,1726), 1288,1589,(1431,0),(1665,-300)),
     ((1765,1420,2200,1726), 1785,2101,(1500,20),(1680,-20))),
)
OUTPUTS = (
    (((248,76,657,370),266,564,(100,.25),(358,-.50)),
     ((719,492,1172,800),739,1070,(579,0),(720,-2)),
     ((1258,492,1683,800),1278,1586,(500,.4),(741,-.2)),
     ((1776,492,2201,800),1795,2104,(554,.2),(788,-.4))),
    (((198,1000,607,1297),215,513,(1022,1),(1266,-1)),
     ((719,1005,1172,1310),739,1070,(1010,2),(1286,-2)),
     ((1277,1008,1685,1305),1295,1592,(1020,.25),(1245,-.5)),
     ((1787,1008,2190,1309),1805,2098,(1022,.5),(1285,-.5))),
)


def figure(path):
    check(sha(path) == FIG_HASH, "expected exact v2 Fig. 10 PNG")
    with Image.open(path) as image:
        check(image.size == (2212, 1840), "wrong image dimensions")
        return np.asarray(image)[:, :, :3]


def geometry(img, axes):
    (left, top, right, bottom), x0, x400, (y0, value0), (y1, value1) = axes
    colors = img[top:bottom, left:right]
    y, x = np.nonzero(np.ptp(colors, axis=2) > 32)
    tree = cKDTree(np.column_stack([x+left, y+top]))
    abscissa = x0+np.arange(500)*(x400-x0)/400
    def distance(values):
        ordinate = y0 + (values-value0)*(y1-y0)/(value1-value0)
        return tree.query(np.column_stack([abscissa, ordinate]))[0]
    return distance


def run(src, png, dest):
    inputs = Pinned(src)
    dest = inputs.new(dest)
    image = figure(png)
    # The top-group J2 to J4 rows appear reversed in the original graphic.
    # Also check the literal row-label reading, with both original axes retained.
    literal = ((INPUTS[0][0], *OUTPUTS[0][1:]), INPUTS[1])
    rows, best = [], {}
    files = sorted(rel for rel in inputs.blobs
                   if rel.split("/")[1] in {"force_unlabeled", "force_sensor", "motor_condition", "weight"}
                   and "/test/" in rel)
    currents = {}
    for rel in files:
        d = pd.read_csv(inputs.path(rel), nrows=500)
        check(len(d) == 500, f"short input {rel}")
        currents[rel] = d[[f"current{j}" for j in range(1, 5)]].to_numpy().T
    for half, layout, axes in [("upper", "scale", INPUTS[0]), ("upper", "literal", literal[0]),
                              ("lower", "scale", INPUTS[1])]:
        distance_functions = [geometry(image, v) for v in axes]
        scores = []
        for rel, current in currents.items():
            dist = np.stack([fn(v) for fn, v in zip(distance_functions, current)])
            scores.append(dict(half=half, layout=layout, file=rel, points=dist.size,
                               mean_px=dist.mean(), p95_px=np.percentile(dist,95), max_px=dist.max(),
                               **{f"J{j+1}_mean_px": d.mean() for j, d in enumerate(dist)}))
        # Pure evidence of input identification. No comparison to any output.
        scores.sort(key=lambda item: item["mean_px"])
        rows.extend(scores)
        best[half+"_"+layout] = scores[:2]
    write_tsv(dest/"current_match.tsv", rows)
    write_json(dest/"identification.json", dict(image=URL, sha256=FIG_HASH, count=len(files),
               start_index=0, horizon=500, time_offset=0, grid_ticks=INPUTS, two_nearest=best))
    for key, top in best.items():
        print(key, [(z["file"], z["mean_px"], z["p95_px"], z["max_px"]) for z in top])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("source", "png", "new_output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    run(a.source, a.png, a.new_output)
