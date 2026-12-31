#!/usr/bin/env python3
"""Verify the exclude-sides geometric correction against rendered ground truth.

Scenes:
  1. A 5x4 grid of 60x60x20 mm boxes (sharp corners).
  2. A 3x2 grid of 100x80x20 mm rounded-rect "toast" slices, r=15 mm
     (rounded corners - the case that used to produce corner spikes).

Pipeline per scene:
 1. Render the straight top-down view (nadir pinhole camera, 600 mm).
 2. Simulate edge detection: threshold rendered image (object vs tray) and
    extract each object's silhouette contour with cv2.findContours.
  3. Apply the geometric correction (mirrors frontend/src/utils/geometry.ts):
     step gate (facing > 0 -> radial scaling P * H/(H-h)) plus per-corner
     handling at each facing-sign flip: the radial run around the flip
     (the projected 3D corner edge) is collapsed onto its top-face end,
     with reclassified extensions beyond the two corner kinks.
 4. Compare corrected contour to the true top-face boundary (projected at
    z=h) and save overlays: red = detected silhouette, green = corrected,
    blue = true top-face outline.
"""
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from camera_sim import (render, project, COLS, ROWS, PITCH, IMG_W, IMG_H,
                        PPM, FLOOR_COLOR, BOX, TOP_COLOR, SIDE_COLOR,
                        EDGE_COLOR)

CAM_H = 600.0
OBJ_H = 20.0


def _segs_cross(a, b, c, d):
    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    o1 = orient(c, d, a)
    o2 = orient(c, d, b)
    o3 = orient(a, b, c)
    o4 = orient(a, b, d)
    return ((o1 > 0 and o2 < 0) or (o1 < 0 and o2 > 0)) and \
           ((o3 > 0 and o4 < 0) or (o3 < 0 and o4 > 0))


def remove_self_intersections(pts):
    """Remove vertices until the closed contour is simple (mirrors the TS
    removeSelfIntersections). Crossings are local, so only nearby segment
    pairs are checked."""
    out = [np.asarray(p, dtype=float) for p in pts]
    for _ in range(200):
        n = len(out)
        if n < 4:
            break
        w = min(40, n - 2)
        victim = None
        for i in range(n):
            a, b = out[i], out[(i + 1) % n]
            for k in range(2, w + 1):
                j = (i + k) % n
                if not _segs_cross(a, b, out[j], out[(j + 1) % n]):
                    continue
                def excess(v):
                    p0, p1, p2 = out[(v - 1) % n], out[v], out[(v + 1) % n]
                    return (float(np.hypot(*(p1 - p0))) +
                            float(np.hypot(*(p2 - p1))) -
                            float(np.hypot(*(p2 - p0))))
                v1 = (i + 1) % n
                victim = j if excess(j) > excess(v1) else v1
                break
            if victim is not None:
                break
        if victim is None:
            break
        out.pop(victim)
    return out


def correct_contour(pts, center, obj_h, cam_h, win=20.0, ext=25.0,
                    ang=math.radians(10), turn_k=8.0):
    """New algorithm (mirrors frontend/src/utils/geometry.ts): denoised
    facing state + step gate + per-corner collapse of the radial run
    (projected 3D corner edge) onto its top end, with reclassified
    extensions beyond the two kinks; final sanitize resets displacement
    outliers, drops duplicate points and removes self-intersections."""
    pts = np.asarray(pts, dtype=float).reshape(-1, 2)
    n = len(pts)
    if n < 3 or cam_h <= obj_h:
        return pts
    scale = cam_h / (cam_h - obj_h)
    cum = np.zeros(n + 1)
    for i in range(n):
        cum[i + 1] = cum[i] + float(np.hypot(*(pts[(i + 1) % n] - pts[i])))
    total = cum[n]
    if total < 1e-9:
        return pts

    def point_at_pos(pos):
        target = pos % total
        idx = int(np.searchsorted(cum, target, side="right")) - 1
        idx = max(0, min(n - 1, idx))
        a, b = pts[idx], pts[(idx + 1) % n]
        l0, l1 = cum[idx], cum[idx + 1]
        f = (target - l0) / (l1 - l0) if l1 - l0 > 1e-12 else 0.0
        return a + (b - a) * f

    def point_at(i, off):
        return point_at_pos(cum[i] + off)

    centroid = pts.mean(axis=0)
    facing = np.zeros(n)
    for i in range(n):
        p = pts[i]
        r = p - center
        d = float(np.hypot(r[0], r[1]))
        if d < 1e-9:
            continue
        t = point_at(i, win) - point_at(i, -win)
        nrm = np.array([-t[1], t[0]])
        nl = float(np.hypot(nrm[0], nrm[1]))
        if nl < 1e-12:
            continue
        nrm /= nl
        if np.dot(nrm, p - centroid) < 0:  # make normal point outward
            nrm = -nrm
        facing[i] = float(np.dot(nrm, -r / d))  # >0: faces the image center

    def scaled(p):
        return center + (p - center) * scale

    # Facing state: +1 wall base, -1 top-face edge, 0 neutral (corner zone).
    # Median-filtered so noisy points on a real mask boundary cannot flip to
    # the wrong class.
    FACING_EPS = 0.05
    RAD = 7
    raw_state = np.where(facing > FACING_EPS, 1,
                         np.where(facing < -FACING_EPS, -1, 0)).astype(int)
    if n <= 2 * RAD + 1:
        state = raw_state.copy()
    else:
        state = np.zeros(n, dtype=int)
        for i in range(n):
            window = raw_state[(np.arange(i - RAD, i + RAD + 1)) % n]
            state[i] = int(np.median(window))

    out = np.empty_like(pts)
    for i in range(n):
        p = pts[i]
        d = float(np.hypot(*(p - center)))
        out[i] = p if (d < 1e-9 or state[i] != 1) else scaled(p)

    # Corners: transitions between wall (+1) and top (-1) state in contour
    # order; neutral (0) zones are the radial corner runs themselves.
    crossings = []  # (pos, point)
    first_sign, first_pos, first_pt = 0, 0.0, pts[0]
    last_sign = 0
    for i in range(n):
        s = int(state[i])
        if s == 0:
            continue
        if first_sign == 0:
            first_sign, first_pos, first_pt = s, cum[i], pts[i]
        if last_sign != 0 and s != last_sign:
            crossings.append((cum[i], pts[i]))
        last_sign = s
    if first_sign != 0 and last_sign != 0 and first_sign != last_sign:
        crossings.append((first_pos, first_pt))

    if crossings:
        def radial_dev(pos):
            """Undirected angle between the local silhouette direction and
            the radial line through the point (0 = radial either way)."""
            p = point_at_pos(pos)
            r = p - center
            rd = float(np.hypot(r[0], r[1]))
            if rd < 1e-9:
                return math.pi
            a = point_at_pos(pos - turn_k)
            b = point_at_pos(pos + turn_k)
            u = b - a
            ul = float(np.hypot(u[0], u[1]))
            if ul < 1e-9:
                return math.pi
            cos = float(np.dot(u, r)) / (ul * rd)
            a2 = math.acos(max(-1.0, min(1.0, cos)))
            return min(a2, math.pi - a2)

        def band_of(s, pflip):
            return float(np.hypot(*(pflip - center))) * (scale - 1)

        # Process flips in contour order; skip a flip that falls inside the
        # run+extension of an already-processed corner (a single corner can
        # produce several near-duplicate facing flips).
        covered = []  # (lo, hi) arc ranges in contour direction
        for s, pflip in sorted(crossings, key=lambda c: c[0]):
            if any(((s - lo) % total) <= ((hi - lo) % total)
                   for lo, hi in covered):
                continue

            # Walk the radial run out from the flip in both contour
            # directions (the run may be traversed toward or away from the
            # image center).
            max_walk = int(math.ceil(band_of(s, pflip))) + 15
            end_f = s
            end_b = s
            for q in range(1, max_walk + 1):
                pos = (s + q) % total
                if radial_dev(pos) > ang:
                    break
                end_f = pos
            for q in range(1, max_walk + 1):
                pos = (s - q) % total
                if radial_dev(pos) > ang:
                    break
                end_b = pos
            run_len = (end_f - end_b) % total
            if run_len < 6:
                continue  # no radial run: no corner

            # Top end = the end farther from the image center (the top-face
            # corner); the base end is the near end.
            p_f = point_at_pos(end_f)
            p_b = point_at_pos(end_b)
            if float(np.hypot(*(p_f - center))) >= float(np.hypot(*(p_b - center))):
                end_top, end_wall, top_dir = end_f, end_b, 1
            else:
                end_top, end_wall, top_dir = end_b, end_f, -1

            v_top = point_at_pos(end_top)
            collapse_len = ((end_top - end_wall) % total if top_dir == 1
                            else (end_wall - end_top) % total)
            for i in range(n):
                d = ((cum[i] - end_wall) % total if top_dir == 1
                     else (end_wall - cum[i]) % total)
                if d <= collapse_len:
                    out[i] = v_top

            for i in range(n):
                d_top = ((cum[i] - end_top) % total if top_dir == 1
                         else (end_top - cum[i]) % total)
                if 0.5 < d_top <= ext:
                    out[i] = pts[i]
                    continue
                d_wall = ((end_wall - cum[i]) % total if top_dir == 1
                          else (cum[i] - end_wall) % total)
                if 0.5 < d_wall <= ext:
                    out[i] = scaled(pts[i])

            if top_dir == 1:
                lo, hi = (end_wall - ext) % total, (end_top + ext) % total
            else:
                lo, hi = (end_top - ext) % total, (end_wall + ext) % total
            covered.append((lo, hi))

    # Final sanitize so the corrected boundary is clean:
    # (1) reset points whose correction displacement is a local outlier (a
    #     misclassification blip the state filter missed) back to raw;
    # (2) drop consecutive duplicates (the corner-collapse fan);
    # (3) remove self-intersections so the boundary can never cross itself.
    disp = np.zeros(n)
    for i in range(n):
        disp[i] = float(np.hypot(*(out[i] - pts[i])))
    max_band = (float(np.max(np.linalg.norm(pts - center, axis=1))) * (scale - 1)
                if n else 0.0)
    if max_band > 4 and n > 2 * RAD + 1:
        for i in range(n):
            window = disp[(np.arange(i - RAD, i + RAD + 1)) % n]
            med = float(np.median(window))
            if abs(disp[i] - med) > 0.6 * max_band:
                out[i] = pts[i]
    dedup = [out[0]]
    for i in range(1, n):
        if float(np.hypot(*(out[i] - dedup[-1]))) >= 0.5:
            dedup.append(out[i])
    if len(dedup) > 2 and float(np.hypot(*(dedup[0] - dedup[-1]))) < 0.5:
        dedup.pop()
    return np.array(remove_self_intersections(dedup), dtype=float)


def seg_dist_to_poly(pt, poly):
    best = 1e18
    m = len(poly)
    for i in range(m):
        a, b = poly[i], poly[(i + 1) % m]
        ab = b - a
        l2 = float(np.dot(ab, ab))
        t = 0.0 if l2 < 1e-12 else max(0.0, min(1.0, float(np.dot(pt - a, ab)) / l2))
        best = min(best, float(np.hypot(*(pt - (a + t * ab)))))
    return best


def extract_silhouettes(img, min_area=500):
    floor = np.array(FLOOR_COLOR, dtype=float)
    mask = (np.abs(img.astype(float) - floor).sum(axis=2) > 40).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return [c.reshape(-1, 2).astype(float) for c in contours
            if len(c) >= 20 and cv2.contourArea(c) > min_area]


def eval_scene(name, img, gts, overlay, errs_all):
    """gts: list of (gt_polygon, center_of_gt). Prints per-object + total stats."""
    center = np.array([IMG_W / 2, IMG_H / 2])
    sils = extract_silhouettes(img)
    errs = []
    for k, (gt, _gc) in enumerate(gts):
        gt_c = gt.mean(axis=0)
        sil = None
        for s in sils:
            if len(s) < 100:
                continue
            if np.hypot(*(s.mean(axis=0) - gt_c)) < 150:
                sil = s
                break
        if sil is None:
            print(f"{name} obj {k}: no contour found")
            continue
        corr = correct_contour(sil, center, OBJ_H, CAM_H)
        e = np.array([seg_dist_to_poly(p, gt) for p in corr])
        errs.append(e)
        print(f"{name} obj {k}: max {e.max():.2f}px  p95 {np.percentile(e, 95):.2f}px  mean {e.mean():.3f}px")
        cv2.polylines(overlay, [sil.astype(np.int32)], False, (0, 0, 255), 3)
        cv2.polylines(overlay, [corr.astype(np.int32)], False, (0, 200, 0), 3)
        cv2.polylines(overlay, [gt.astype(np.int32)], False, (255, 120, 0), 2)
    if errs:
        all_e = np.concatenate(errs)
        errs_all.append(all_e)
        print(f"{name} TOTAL: {len(all_e)} pts | max {all_e.max():.2f}px | "
              f"p95 {np.percentile(all_e, 95):.2f}px | mean {all_e.mean():.3f}px")


# ---------------------------------------------------------------- boxes
def box_gts():
    f = CAM_H * PPM
    gts = []
    for i in range(COLS):
        for j in range(ROWS):
            cx = (i - (COLS - 1) / 2) * PITCH
            cy = (j - (ROWS - 1) / 2) * PITCH
            pts = np.array([
                [cx - BOX / 2, cy - BOX / 2, OBJ_H], [cx + BOX / 2, cy - BOX / 2, OBJ_H],
                [cx + BOX / 2, cy + BOX / 2, OBJ_H], [cx - BOX / 2, cy + BOX / 2, OBJ_H],
            ], dtype=float)
            gts.append((project(pts, 0.0, 0.0, CAM_H, f, IMG_W / 2, IMG_H / 2).reshape(-1, 2),
                        project(np.array([[cx, cy, 0.0]]), 0, 0, CAM_H, f, IMG_W / 2, IMG_H / 2)[0]))
    return gts


# ---------------------------------------------------------------- toast
TOAST_W, TOAST_H, TOAST_R, TOAST_COLS, TOAST_ROWS, TOAST_PITCH = 100.0, 80.0, 15.0, 3, 2, 150.0


def rounded_rect_outline(w, h, r, seg=16):
    """Plan-view rounded-rectangle outline centered at the origin (mm)."""
    hw, hh = w / 2, h / 2
    pts = []
    corners = [(hw - r, hh - r, 0.0), (-hw + r, hh - r, 90.0),
               (-hw + r, -hh + r, 180.0), (hw - r, -hh + r, 270.0)]
    for ccx, ccy, a0 in corners:
        for k in range(seg + 1):
            a = math.radians(a0 + 90.0 * k / seg)
            pts.append([ccx + r * math.cos(a), ccy + r * math.sin(a)])
    return np.array(pts)


def render_toast_grid():
    f = CAM_H * PPM
    c_u, c_v = IMG_W / 2, IMG_H / 2
    outline = rounded_rect_outline(TOAST_W, TOAST_H, TOAST_R)
    m = len(outline)
    centroid = outline.mean(axis=0)

    faces = []  # (depth, img_pts, color)
    ext = 800.0
    floor = np.array([[-ext, -ext, 0], [ext, -ext, 0], [ext, ext, 0], [-ext, ext, 0]], dtype=float)
    faces.append((CAM_H, project(floor, 0, 0, CAM_H, f, c_u, c_v), FLOOR_COLOR))

    centers = []
    for i in range(TOAST_COLS):
        for j in range(TOAST_ROWS):
            ox = (i - (TOAST_COLS - 1) / 2) * TOAST_PITCH
            oy = (j - (TOAST_ROWS - 1) / 2) * TOAST_PITCH
            centers.append((ox, oy))
            plan = outline + np.array([ox, oy])
            top3d = np.hstack([plan, np.full((m, 1), OBJ_H)]).astype(float)
            bot3d = np.hstack([plan, np.zeros((m, 1))]).astype(float)
            img_top = project(top3d, 0, 0, CAM_H, f, c_u, c_v)
            img_bot = project(bot3d, 0, 0, CAM_H, f, c_u, c_v)
            cam = np.array([0.0, 0.0, CAM_H])
            depth_top = CAM_H - OBJ_H
            faces.append((depth_top, img_top, TOP_COLOR))
            for k in range(m):
                k2 = (k + 1) % m
                mid = (plan[k] + plan[k2]) / 2
                t = (plan[k2] - plan[k])
                tl = float(np.hypot(t[0], t[1]))
                if tl < 1e-9:
                    continue
                t = t / tl
                nrm = np.array([t[1], -t[0], 0.0])
                if np.dot(nrm[:2], mid - np.array([ox, oy])) < 0:
                    nrm = -nrm
                face_center = np.array([mid[0], mid[1], OBJ_H / 2])
                if np.dot(nrm, face_center - cam) < 0:  # visible
                    depth = CAM_H - OBJ_H / 2
                    quad = np.array([img_bot[k], img_bot[k2], img_top[k2], img_top[k]])
                    faces.append((depth, quad, SIDE_COLOR))

    faces.sort(key=lambda item: item[0], reverse=True)
    img = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
    for _, pts, color in faces:
        cv2.fillPoly(img, [pts.astype(np.int32)], color)
    return img, centers


def toast_gts():
    f = CAM_H * PPM
    outline = rounded_rect_outline(TOAST_W, TOAST_H, TOAST_R)
    gts = []
    for ox, oy in [( (i - (TOAST_COLS - 1) / 2) * TOAST_PITCH,
                     (j - (TOAST_ROWS - 1) / 2) * TOAST_PITCH)
                   for i in range(TOAST_COLS) for j in range(TOAST_ROWS)]:
        plan = outline + np.array([ox, oy])
        top3d = np.hstack([plan, np.full((len(plan), 1), OBJ_H)]).astype(float)
        gts.append((project(top3d, 0, 0, CAM_H, f, IMG_W / 2, IMG_H / 2).reshape(-1, 2),
                    project(np.array([[ox, oy, 0.0]]), 0, 0, CAM_H, f, IMG_W / 2, IMG_H / 2)[0]))
    return gts


def main():
    errs_all = []

    # scene 1: boxes
    img = render(0.0, 0.0, CAM_H, "")
    overlay = img.copy()
    eval_scene("boxes", img, box_gts(), overlay, errs_all)
    box_small = cv2.resize(overlay, (1500, int(1500 * IMG_H / IMG_W)), interpolation=cv2.INTER_AREA)

    # zoom crop of the top-left box
    f = CAM_H * PPM
    cx, cy = (-(COLS - 1) / 2) * PITCH, (-(ROWS - 1) / 2) * PITCH
    gt0 = np.array([
        [cx - BOX / 2, cy - BOX / 2, OBJ_H], [cx + BOX / 2, cy - BOX / 2, OBJ_H],
        [cx + BOX / 2, cy + BOX / 2, OBJ_H], [cx - BOX / 2, cy + BOX / 2, OBJ_H],
    ], dtype=float)
    gt0 = project(gt0, 0.0, 0.0, CAM_H, f, IMG_W / 2, IMG_H / 2).reshape(-1, 2)
    u0, u1 = int(gt0[:, 0].min()) - 80, int(gt0[:, 0].max()) + 80
    v0, v1 = int(gt0[:, 1].min()) - 80, int(gt0[:, 1].max()) + 120
    box_crop = overlay[max(0, v0):v1, max(0, u0):u1]
    box_crop = cv2.resize(box_crop, (1125, 1125), interpolation=cv2.INTER_CUBIC)

    # scene 2: toasts
    timg, _centers = render_toast_grid()
    toverlay = timg.copy()
    eval_scene("toasts", timg, toast_gts(), toverlay, errs_all)
    toast_small = cv2.resize(toverlay, (1500, int(1500 * IMG_H / IMG_W)), interpolation=cv2.INTER_AREA)

    # zoom crop of the top-left toast (corners point at/away from the center)
    ox, oy = (-(TOAST_COLS - 1) / 2) * TOAST_PITCH, (-(TOAST_ROWS - 1) / 2) * TOAST_PITCH
    toutline = rounded_rect_outline(TOAST_W, TOAST_H, TOAST_R) + np.array([ox, oy])
    ttop3d = np.hstack([toutline, np.full((len(toutline), 1), OBJ_H)]).astype(float)
    gt0t = project(ttop3d, 0, 0, CAM_H, f, IMG_W / 2, IMG_H / 2).reshape(-1, 2)
    u0, u1 = int(gt0t[:, 0].min()) - 80, int(gt0t[:, 0].max()) + 80
    v0, v1 = int(gt0t[:, 1].min()) - 80, int(gt0t[:, 1].max()) + 120
    toast_crop = toverlay[max(0, v0):v1, max(0, u0):u1]
    toast_crop = cv2.resize(toast_crop, (1125, 1125), interpolation=cv2.INTER_CUBIC)

    here = os.path.dirname(os.path.abspath(__file__))
    out = np.hstack([box_small, box_crop, toast_small, toast_crop])
    path = os.path.join(here, "exclude_sides_check.png")
    cv2.imwrite(path, out)
    print(f"wrote {path}")

    if errs_all:
        all_e = np.concatenate(errs_all)
        print(f"\nALL: {len(all_e)} pts | max {all_e.max():.2f}px | "
              f"p95 {np.percentile(all_e, 95):.2f}px | mean {all_e.mean():.3f}px")


if __name__ == "__main__":
    main()
