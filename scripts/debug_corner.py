#!/usr/bin/env python3
"""Debug: locate the worst-error points of the box scene and inspect the
algorithm state (facing, crossings, corner positions) around them."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from camera_sim import render, project, COLS, ROWS, PITCH, IMG_W, IMG_H, PPM, BOX
from exclude_sides_check import (CAM_H, OBJ_H, correct_contour,
                                 seg_dist_to_poly, extract_silhouettes, box_gts)

f = CAM_H * PPM
img = render(0.0, 0.0, CAM_H, "")
center = np.array([IMG_W / 2, IMG_H / 2])
sils = extract_silhouettes(img)

# box obj 0 = top-left box
i, j = 0, 0
cx = (i - (COLS - 1) / 2) * PITCH
cy = (j - (ROWS - 1) / 2) * PITCH
pts = np.array([
    [cx - BOX / 2, cy - BOX / 2, OBJ_H], [cx + BOX / 2, cy - BOX / 2, OBJ_H],
    [cx + BOX / 2, cy + BOX / 2, OBJ_H], [cx - BOX / 2, cy + BOX / 2, OBJ_H],
], dtype=float)
gt = project(pts, 0, 0, CAM_H, f, IMG_W / 2, IMG_H / 2).reshape(-1, 2)
gt_c = gt.mean(axis=0)

sil = None
for s in sils:
    if len(s) >= 100 and np.hypot(*(s.mean(axis=0) - gt_c)) < 80:
        sil = s
        break
print("silhouette pts:", len(sil), "gt corners (top-face):")
print(gt.astype(int).T.tolist())

corr = correct_contour(sil, center, OBJ_H, CAM_H)
errs = np.array([seg_dist_to_poly(p, gt) for p in corr])
worst = np.argsort(errs)[::-1][:12]
print("\nworst points (idx, err, raw, corrected, nearest gt dist):")
for k in worst:
    p = sil[k]
    c = corr[k]
    print(f"  idx {k:5d} err {errs[k]:6.2f}  raw ({p[0]:.0f},{p[1]:.0f})  corr ({c[0]:.0f},{c[1]:.0f})")

# facing + crossings around the worst point
n = len(sil)
cum = np.zeros(n + 1)
for i2 in range(n):
    cum[i2 + 1] = cum[i2] + float(np.hypot(*(sil[(i2 + 1) % n] - sil[i2])))
total = cum[n]
centroid = sil.mean(axis=0)

def point_at_pos(pos):
    target = pos % total
    idx = int(np.searchsorted(cum, target, side="right")) - 1
    idx = max(0, min(n - 1, idx))
    a, b = sil[idx], sil[(idx + 1) % n]
    l0, l1 = cum[idx], cum[idx + 1]
    t = (target - l0) / (l1 - l0) if l1 - l0 > 1e-12 else 0.0
    return a + (b - a) * t

WIN = 20
facing = np.zeros(n)
for i2 in range(n):
    p = sil[i2]
    r = p - center
    d = float(np.hypot(r[0], r[1]))
    if d < 1e-9:
        continue
    t = point_at_pos(cum[i2] + WIN) - point_at_pos(cum[i2] - WIN)
    nrm = np.array([-t[1], t[0]])
    nl = float(np.hypot(nrm[0], nrm[1]))
    if nl < 1e-12:
        continue
    nrm /= nl
    if np.dot(nrm, p - centroid) < 0:
        nrm = -nrm
    facing[i2] = float(np.dot(nrm, -r / d))

k0 = worst[0]
print(f"\naround worst point idx {k0} (arc positions):")
for dk in range(-30, 31, 3):
    i2 = (k0 + dk) % n
    print(f"  idx {i2:5d} pos {cum[i2] % total:8.1f}  f {facing[i2]:+.3f}  raw ({sil[i2][0]:.0f},{sil[i2][1]:.0f})")

# crossings
crossings = []
for i2 in range(n):
    j2 = (i2 + 1) % n
    f0, f1 = facing[i2], facing[j2]
    if (f0 > 0 and f1 < 0) or (f0 < 0 and f1 > 0):
        t = f0 / (f0 - f1)
        edge = (cum[j2] if j2 > 0 else total) - cum[i2]
        crossings.append(((cum[i2] + t * edge) % total, f0 > 0))
print("\ncrossings (pos, downward):", [(round(p, 1), d) for p, d in crossings])
print("worst point pos:", round(cum[k0] % total, 1))
