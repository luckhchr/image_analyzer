#!/usr/bin/env python3
"""Perspective simulation of the top-down box grid (exclude-sides starting point).

Scene: 5x4 grid of 60x60x20 mm boxes, 40 mm apart (100 mm pitch), sitting on a
flat tray. The camera looks straight down from `height` mm above the grid
center, with an optional lateral offset in mm. This renders the image the
camera would actually capture, so the visible-side (exclude-sides) behavior
can be inspected visually.

Usage:
  ./venv/bin/python scripts/camera_sim.py                        # 3 views + side-by-side preview
  ./venv/bin/python scripts/camera_sim.py --offset-x 200 --out out.png
"""
import argparse
import os

import cv2
import numpy as np

BOX = 60.0
BOX_H = 20.0
PITCH = 100.0
COLS, ROWS = 5, 4
IMG_W, IMG_H = 4000, 3000
PPM = 6.5

TOP_COLOR = (50, 50, 140)      # BGR: dark reddish-brown (top face)
SIDE_COLOR = (90, 170, 235)    # BGR: light tan (sides)
FLOOR_COLOR = (190, 190, 190)  # BGR: light gray tray
EDGE_COLOR = (40, 40, 60)

# faces: (corner indices, outward normal)
BOX_FACES = [
    ([4, 5, 6, 7], (0, 0, 1)),    # top
    ([0, 1, 2, 3], (0, 0, -1)),   # bottom
    ([1, 2, 6, 5], (1, 0, 0)),    # +x
    ([3, 0, 4, 7], (-1, 0, 0)),   # -x
    ([2, 3, 7, 6], (0, 1, 0)),    # +y
    ([0, 1, 5, 4], (0, -1, 0)),   # -y
]


def box_corners(cx, cy):
    h = BOX / 2
    z0, z1 = 0.0, BOX_H
    return np.array([
        [cx - h, cy - h, z0], [cx + h, cy - h, z0],
        [cx + h, cy + h, z0], [cx - h, cy + h, z0],
        [cx - h, cy - h, z1], [cx + h, cy - h, z1],
        [cx + h, cy + h, z1], [cx - h, cy + h, z1],
    ], dtype=float)


def project(pts, cam_x, cam_y, height, f, c_u, c_v):
    xc = pts[:, 0] - cam_x
    yc = pts[:, 1] - cam_y
    zc = height - pts[:, 2]
    u = c_u + f * xc / zc
    v = c_v + f * yc / zc
    return np.stack([u, v], axis=1).astype(np.float32)


def render(cam_x, cam_y, height, title, ppm=PPM, img_w=IMG_W, img_h=IMG_H):
    f = height * ppm
    cam = np.array([cam_x, cam_y, height], dtype=float)
    c_u, c_v = img_w / 2, img_h / 2

    faces = []  # (depth, img_pts, color)
    edges_by_box = []  # (img_pts, edge set)

    ext = 800.0
    floor = np.array([[-ext, -ext, 0], [ext, -ext, 0], [ext, ext, 0], [-ext, ext, 0]], dtype=float)
    faces.append((height, project(floor, cam_x, cam_y, height, f, c_u, c_v), FLOOR_COLOR))

    for i in range(COLS):
        for j in range(ROWS):
            cx = (i - (COLS - 1) / 2) * PITCH
            cy = (j - (ROWS - 1) / 2) * PITCH
            corners = box_corners(cx, cy)
            img_pts = project(corners, cam_x, cam_y, height, f, c_u, c_v)
            edges = set()
            for idx, normal in BOX_FACES:
                center = corners[idx].mean(axis=0)
                if np.dot(normal, center - cam) < 0:  # visible
                    depth = (height - corners[idx][:, 2]).mean()
                    faces.append((depth, img_pts[idx], TOP_COLOR if normal[2] > 0 else SIDE_COLOR))
                    for k in range(4):
                        edges.add(frozenset((idx[k], idx[(k + 1) % 4])))
            edges_by_box.append((img_pts, edges))

    faces.sort(key=lambda item: item[0], reverse=True)  # far first
    img = np.zeros((img_h, img_w, 3), dtype=np.uint8)
    for _, pts, color in faces:
        cv2.fillPoly(img, [pts.astype(np.int32)], color)
    for img_pts, edges in edges_by_box:
        for a, b in edges:
            p, q = img_pts[a].astype(int), img_pts[b].astype(int)
            cv2.line(img, p, q, EDGE_COLOR, max(1, int(2 * img_w / IMG_W)))

    scale = img_w / IMG_W
    cv2.circle(img, (img_w // 2, img_h // 2), max(3, int(8 * scale)), (0, 0, 255), -1)
    gc = project(np.array([[0.0, 0.0, 0.0]]), cam_x, cam_y, height, f, c_u, c_v)[0]
    cv2.drawMarker(img, tuple(gc.astype(int)), (255, 0, 0), cv2.MARKER_CROSS,
                   max(10, int(40 * scale)), max(1, int(3 * scale)))
    if title:
        cv2.putText(img, title, (int(30 * scale), int(60 * scale)), cv2.FONT_HERSHEY_SIMPLEX,
                    1.6 * scale, (0, 0, 0), max(1, int(4 * scale)))
        cv2.putText(img, title, (int(30 * scale), int(60 * scale)), cv2.FONT_HERSHEY_SIMPLEX,
                    1.6 * scale, (255, 255, 255), max(1, int(2 * scale)))
    return img


def main():
    ap = argparse.ArgumentParser(description="Simulate the top-down box-grid camera view.")
    ap.add_argument("--offset-x", type=float, default=None, help="camera X offset from grid center (mm)")
    ap.add_argument("--offset-y", type=float, default=None, help="camera Y offset from grid center (mm)")
    ap.add_argument("--height", type=float, default=600.0, help="camera height above tray (mm)")
    ap.add_argument("--out", type=str, default=None, help="output PNG path")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    if args.out:
        ox = args.offset_x or 0.0
        oy = args.offset_y or 0.0
        title = f"Camera {args.height:.0f} mm above tray, offset X {ox:+.0f} mm / Y {oy:+.0f} mm, looking straight down"
        cv2.imwrite(args.out, render(ox, oy, args.height, title))
        print(f"wrote {args.out}")
        return

    views = [
        (0.0, 0.0, "camera_sim_straight.png", "straight top: offset 0/0 - only thin center-facing slivers"),
        (200.0, 0.0, "camera_sim_offset_x.png", "offset X +200 mm: sides face the camera"),
        (150.0, 150.0, "camera_sim_offset_xy.png", "offset X +150 / Y +150 mm: diagonal"),
    ]
    tiles = []
    for ox, oy, fname, note in views:
        title = f"Camera {args.height:.0f} mm, offset X {ox:+.0f} / Y {oy:+.0f} mm - {note}"
        full = render(ox, oy, args.height, title)
        path = os.path.join(here, fname)
        cv2.imwrite(path, full)
        print(f"wrote {path}")
        tiles.append(render(ox, oy, args.height, note, ppm=PPM * 0.4, img_w=1600, img_h=1200))

    preview = cv2.resize(np.hstack(tiles), (2400, 600), interpolation=cv2.INTER_AREA)
    preview_path = os.path.join(here, "camera_sim_preview.png")
    cv2.imwrite(preview_path, preview)
    print(f"wrote {preview_path}")


if __name__ == "__main__":
    main()
