"""
core.py - satellite imagery, plot detection, exports and storage.
No Streamlit imports here, so everything can be tested on its own.

How detection works (all in the *same* Web-Mercator pixel grid as the map tiles,
so detected outlines line up with what the auditor sees on the satellite map):

1. Download the Esri World Imagery tiles that cover the drawn polygon and stitch them.
2. Cut the image into small colour-homogeneous superpixels (SLIC).
3. Merge neighbouring superpixels that look alike AND are not separated by a visible
   edge (field bund, track, canal) -> one region per field.
4. Keep regions that look like farmland - green crop OR ploughed / harvested / fallow ground - have a
   field-like size and shape, and lie inside the drawn polygon.
5. Convert region outlines back to longitude/latitude and compute areas.
"""
from __future__ import annotations

import json
import math
import sqlite3
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import requests
from scipy import ndimage as ndi
from skimage import graph, segmentation

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
TILE = 256
TILE_URL = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
)
HEADERS = {"User-Agent": "SugarMillPlotMapper/1.0 (field audit tool)"}

MAX_ZOOM = 18          # ~0.5 m/pixel in Pakistan
MIN_ZOOM = 16          # ~2 m/pixel
MAX_SIDE_PX = 2800     # largest imagery size (pixels) we are willing to download per side
PROC_MAX_PX = 2400     # retain smaller bund detail while keeping free-host memory bounded

M2_PER_ACRE = 4046.8564224
M2_PER_KANAL = M2_PER_ACRE / 8.0
M2_PER_HA = 10_000.0

VEG_T = 0.035          # excess-green threshold separating green crop from bare soil
EDGE_K = 0.6           # weight of visible edges when deciding whether to merge regions
MIN_SOLIDITY = 0.52    # rejects ragged / L-shaped / leaked regions
WALL_SIDE_T = 7.5      # colour difference across a line for it to count as a field edge
WALL_RIDGE_T = 8.0    # ...or the line itself differs from both sides (bund / track)
MIN_FIT_IOU = 0.68
CELL_FIT_IOU = 0.82     # wall-enclosed cells must be this close to a rectangle / quadrilateral
CELL_SPREAD_T = 22.0    # max colour spread (Lab std) inside one cell for it to count as a single plot     # a plot must be this close to its fitted quadrilateral


BARE_MIN_SUPPORT = 0.35  # a non-green plot must be outlined by visible bunds / tracks for at least this share


def _land_class(R, G, B, tex, include_bare: bool):
    """
    Is a region (given its mean colour and texture) farmland?  Returns (green_crop, bare_field).
    Farmland is NOT only green: ploughed, harvested, stubble, wet and fallow fields are brown / tan / grey-brown
    and smooth. What is excluded is what clearly is not a field: water or shadow (dark / bluish), grey
    concrete and tarmac (no colour), and rough surfaces such as trees and buildings (high texture).
    Open waste land looks the same as a bare field, so bare fields are additionally required to be
    enclosed by visible bunds (see BARE_MIN_SUPPORT and the wall checks).
    """
    R, G, B, tex = (np.asarray(a, np.float64) for a in (R, G, B, tex))
    tot = R + G + B + 1e-6
    r, g, b = R / tot, G / tot, B / tot
    exg = 2 * g - r - b
    bright = tot / 3.0
    green = (exg >= VEG_T) & (bright >= 35) & (tex < 32)
    mx, mn = np.maximum(np.maximum(R, G), B), np.minimum(np.minimum(R, G), B)
    sat = (mx - mn) / np.maximum(mx, 1.0)
    bare = (bool(include_bare) & (exg < VEG_T) & (r >= b) & (sat >= 0.10)
            & (bright >= 45) & (bright <= 235) & (tex < 22))
    return green, bare


class AreaTooLarge(ValueError):
    pass


class ImageryUnavailable(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# Web-Mercator helpers
# --------------------------------------------------------------------------- #
def lonlat_to_px(lon: float, lat: float, z: int) -> tuple[float, float]:
    n = TILE * (2 ** z)
    lat = max(min(lat, 85.0511287798), -85.0511287798)
    x = (lon + 180.0) / 360.0 * n
    s = math.sin(math.radians(lat))
    y = (0.5 - math.log((1 + s) / (1 - s)) / (4 * math.pi)) * n
    return x, y


def px_to_lonlat(x: float, y: float, z: int) -> tuple[float, float]:
    n = TILE * (2 ** z)
    lon = x / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
    return lon, lat


def metres_per_px(lat: float, z: int) -> float:
    return 156543.03392804097 * math.cos(math.radians(lat)) / (2 ** z)


def ring_area_m2(ring_lonlat: list[tuple[float, float]]) -> float:
    """Ground area of a lon/lat ring (local equirectangular projection, fine for a few km)."""
    lat0 = sum(p[1] for p in ring_lonlat) / len(ring_lonlat)
    kx = 111_320.0 * math.cos(math.radians(lat0))
    ky = 110_574.0
    pts = [(lon * kx, lat * ky) for lon, lat in ring_lonlat]
    a = 0.0
    for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]):
        a += x1 * y2 - x2 * y1
    return abs(a) / 2.0


# --------------------------------------------------------------------------- #
# Imagery
# --------------------------------------------------------------------------- #
@dataclass
class Imagery:
    img: np.ndarray      # H x W x 3, uint8, RGB
    z: int               # zoom level the pixels belong to
    ox: float            # global pixel x of img column 0
    oy: float            # global pixel y of img row 0
    mpp: float           # metres per pixel at the polygon's latitude
    missing: float = 0.0


def _fetch_tile(session: requests.Session, z: int, x: int, y: int):
    url = TILE_URL.format(z=z, x=x, y=y)
    for attempt in range(3):
        try:
            r = session.get(url, timeout=20)
            if r.status_code == 200:
                arr = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
                if arr is not None and arr.shape[:2] == (TILE, TILE):
                    rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
                    spread = (rgb.max(axis=2).astype(np.int16) - rgb.min(axis=2)).mean()
                    if spread < 4 and rgb.mean() > 170:   # Esri's grey "no data" tile
                        return None
                    return rgb
            elif r.status_code in (400, 404):
                return None
        except requests.RequestException:
            pass
        time.sleep(0.4 * (attempt + 1))
    return None


def _fetch_mosaic(z: int, tx0: int, ty0: int, tx1: int, ty1: int):
    coords = [(x, y) for y in range(ty0, ty1 + 1) for x in range(tx0, tx1 + 1)]
    def fetch_one(c):
        with requests.Session() as session:
            session.headers.update(HEADERS)
            return _fetch_tile(session, z, c[0], c[1])
    with ThreadPoolExecutor(max_workers=6) as pool:
        tiles = list(pool.map(fetch_one, coords))
    mosaic = np.full(((ty1 - ty0 + 1) * TILE, (tx1 - tx0 + 1) * TILE, 3), 128, np.uint8)
    missing = 0
    for (x, y), t in zip(coords, tiles):
        if t is None:
            missing += 1
            continue
        r, c = (y - ty0) * TILE, (x - tx0) * TILE
        mosaic[r:r + TILE, c:c + TILE] = t
    return mosaic, missing / max(1, len(coords))


def load_imagery(ring_lonlat: list[tuple[float, float]], progress=None) -> Imagery:
    """Download imagery covering the polygon at the best zoom level that is available."""
    cb = progress or (lambda f, m: None)
    lats = [p[1] for p in ring_lonlat]
    lat_c = sum(lats) / len(lats)
    too_big = False
    for z in range(MAX_ZOOM, MIN_ZOOM - 1, -1):
        pts = [lonlat_to_px(lon, lat, z) for lon, lat in ring_lonlat]
        minx, maxx = min(p[0] for p in pts), max(p[0] for p in pts)
        miny, maxy = min(p[1] for p in pts), max(p[1] for p in pts)
        if max(maxx - minx, maxy - miny) > MAX_SIDE_PX:
            too_big = True
            continue
        pad = 12
        ox, oy = math.floor(minx) - pad, math.floor(miny) - pad
        w, h = math.ceil(maxx) + pad - ox, math.ceil(maxy) + pad - oy
        tx0, ty0 = ox // TILE, oy // TILE
        tx1, ty1 = (ox + w - 1) // TILE, (oy + h - 1) // TILE
        cb(0.05, f"Downloading satellite imagery (zoom {z})...")
        mosaic, missing = _fetch_mosaic(z, tx0, ty0, tx1, ty1)
        if missing > 0.2:
            continue                       # imagery not available at this zoom -> try a lower one
        cx, cy = ox - tx0 * TILE, oy - ty0 * TILE
        img = np.ascontiguousarray(mosaic[cy:cy + h, cx:cx + w])
        return Imagery(img, z, float(ox), float(oy), metres_per_px(lat_c, z), missing)
    if too_big and MIN_ZOOM:
        raise AreaTooLarge(
            "The drawn area is too large to analyse in one go. Draw a smaller polygon "
            "(roughly up to 5 km x 5 km) and run detection again."
        )
    raise ImageryUnavailable("Satellite imagery could not be downloaded. Check the connection and retry.")


# --------------------------------------------------------------------------- #
# Plot detection
# --------------------------------------------------------------------------- #
@dataclass
class Params:
    min_area_acre: float = 0.5
    max_area_acre: float = 100.0
    strictness: float = 12.0        # lower = more, smaller plots; higher = merges more
    include_bare: bool = True       # also accept non-green fields (ploughed, harvested, fallow)
    min_width_m: float = 6.0       # narrower strips (roads, canals, bunds) are ignored


def _boundary_stats(labels: np.ndarray, edge: np.ndarray) -> dict:
    """Sum / count of edge strength along every boundary between two neighbouring labels."""
    k = int(labels.max()) + 1
    keys, vals = [], []
    for a, b, ea, eb in (
        (labels[:, :-1], labels[:, 1:], edge[:, :-1], edge[:, 1:]),
        (labels[:-1, :], labels[1:, :], edge[:-1, :], edge[1:, :]),
    ):
        m = a != b
        la, lb = a[m].astype(np.int64), b[m].astype(np.int64)
        keys.append(np.minimum(la, lb) * k + np.maximum(la, lb))
        vals.append(np.maximum(ea[m], eb[m]))
    keys, vals = np.concatenate(keys), np.concatenate(vals)
    if keys.size == 0:
        return {}
    uniq, inv = np.unique(keys, return_inverse=True)
    sums = np.bincount(inv, weights=vals)
    cnts = np.bincount(inv)
    return {(int(u // k), int(u % k)): (float(s), float(c)) for u, s, c in zip(uniq, sums, cnts)}


def _merge_nodes(g, src, dst):
    g.nodes[dst]["total color"] += g.nodes[src]["total color"]
    g.nodes[dst]["pixel count"] += g.nodes[src]["pixel count"]
    g.nodes[dst]["mean color"] = g.nodes[dst]["total color"] / g.nodes[dst]["pixel count"]


def _edge_weight(g, src, dst, n):
    es = ec = 0.0
    for a in (src, dst):
        if g.has_edge(a, n):
            d = g[a][n]
            es += d.get("esum", 0.0)
            ec += d.get("ecnt", 0.0)
    colour = float(np.linalg.norm(g.nodes[dst]["mean color"] - g.nodes[n]["mean color"]))
    return {"weight": colour + EDGE_K * (es / ec if ec else 0.0), "esum": es, "ecnt": ec}



def _find_walls(proc: np.ndarray, lab: np.ndarray, mpp: float, aoi: np.ndarray) -> np.ndarray:
    """Detect likely field separators using multi-scale edges and ridge evidence.

    This is deliberately a *candidate boundary* map, not a cadastral boundary model.
    Long LSD segments are combined with connected Canny/Lab-gradient ridges. Cross-edge
    contrast rejects many crop-row responses; a small morphological close bridges gaps.
    """
    h, w = aoi.shape
    gray = cv2.cvtColor(cv2.GaussianBlur(proc, (0, 0), 1.0), cv2.COLOR_RGB2GRAY)
    lab_smooth = cv2.GaussianBlur(lab.astype(np.float32), (0, 0), 0.8)
    segs = None
    try:
        segs = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    except Exception:
        segs = None
    if segs is None:
        can = cv2.Canny(gray, 35, 105)
        hl = cv2.HoughLinesP(can, 1, np.pi / 180, 32,
                             minLineLength=max(8, int(8 / max(mpp, 0.1))), maxLineGap=10)
        segs = hl.reshape(-1, 1, 4).astype(np.float32) if hl is not None else np.zeros((0, 1, 4), np.float32)
    segs = segs.reshape(-1, 4) if segs is not None else np.zeros((0, 4), np.float32)

    def samp(x, y):
        return lab_smooth[np.clip(np.round(y).astype(int), 0, h - 1),
                          np.clip(np.round(x).astype(int), 0, w - 1)]

    walls = np.zeros((h, w), np.uint8)
    min_len = max(8.0, 8.0 / max(mpp, 0.1))
    for x1, y1, x2, y2 in segs:
        length = math.hypot(x2 - x1, y2 - y1)
        if length < min_len:
            continue
        t = np.linspace(0, 1, max(8, int(length / 3)))
        px, py = x1 + (x2 - x1) * t, y1 + (y2 - y1) * t
        nx, ny = -(y2 - y1) / length, (x2 - x1) / length
        a = np.mean([samp(px + nx * d, py + ny * d) for d in (3, 5, 7)], axis=0)
        b = np.mean([samp(px - nx * d, py - ny * d) for d in (3, 5, 7)], axis=0)
        c = samp(px, py)
        side = float(np.median(np.linalg.norm(a - b, axis=1)))
        ridge = float(np.median(np.linalg.norm(c - (a + b) / 2, axis=1)))
        if side < WALL_SIDE_T and ridge < WALL_RIDGE_T:
            continue
        ext = min(18.0, 0.08 * length + 3.0)
        ux, uy = (x2 - x1) / length, (y2 - y1) / length
        cv2.line(walls, (int(round(x1 - ux * ext)), int(round(y1 - uy * ext))),
                 (int(round(x2 + ux * ext)), int(round(y2 + uy * ext))), 1, 2)

    # Multi-scale gradient ridges recover broken or slightly irregular bunds that LSD misses.
    gx = cv2.Sobel(lab_smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lab_smooth, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt((gx * gx + gy * gy).sum(axis=2))
    gray_edges = cv2.Canny(gray, 32, 100)
    lab_edge = (grad > max(18.0, float(np.percentile(grad[aoi > 0], 72)) if np.any(aoi) else 18.0)).astype(np.uint8) * 255
    ridge = cv2.bitwise_or(gray_edges, lab_edge)
    ridge[aoi == 0] = 0
    ridge = cv2.morphologyEx(ridge, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ridge, 8)
    min_component = max(12, int(5.0 / max(mpp, 0.1)))
    for i in range(1, n):
        x, y, ww, hh, area = stats[i]
        if area < min_component:
            continue
        length = max(ww, hh)
        thickness = max(1, min(ww, hh))
        if length < min_len or length / thickness < 2.5:
            continue
        component = (labels[y:y+hh, x:x+ww] == i).astype(np.uint8)
        # Ignore dense texture/vegetation patches; require a slender connected structure.
        if area / float(ww * hh) < 0.025:
            continue
        walls[y:y+hh, x:x+ww] |= component

    walls = cv2.morphologyEx(walls, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    walls[aoi == 0] = 0
    return walls


def _best_rect(pts: np.ndarray):
    """Rotated rectangle that best matches a pixel set (robust: ignores 1% outlying pixels)."""
    if len(pts) > 40000:
        stride = len(pts) // 40000 + 1
        pts_s, scale = pts[::stride], float(stride)
    else:
        pts_s, scale = pts, 1.0
    n_eff = len(pts_s) * scale

    def score(angle_deg):
        a = math.radians(angle_deg)
        u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
        pu, pv = pts_s @ u, pts_s @ v
        u0, u1 = np.percentile(pu, [0.3, 99.7])
        v0, v1 = np.percentile(pv, [0.3, 99.7])
        inside = float(((pu >= u0) & (pu <= u1) & (pv >= v0) & (pv <= v1)).sum()) * scale
        area = (u1 - u0 + 1) * (v1 - v0 + 1)
        return inside / (n_eff + area - inside), (u, v, u0 - 1.5, u1 + 1.5, v0 - 1.5, v1 + 1.5)

    best_iou, best_par, best_ang = -1.0, None, 0.0
    for ang in range(0, 180, 3):
        iou, par = score(ang)
        if iou > best_iou:
            best_iou, best_par, best_ang = iou, par, float(ang)
    for ang in np.arange(best_ang - 3, best_ang + 3.01, 0.5):
        iou, par = score(ang)
        if iou > best_iou:
            best_iou, best_par = iou, par
    u, v, u0, u1, v0, v1 = best_par
    corners = np.array([u0 * u + v0 * v, u1 * u + v0 * v, u1 * u + v1 * v, u0 * u + v1 * v], np.float32)
    return corners, best_iou


def _poly_iou(poly: np.ndarray, comp: np.ndarray) -> float:
    m1 = np.zeros(comp.shape, np.uint8)
    cv2.fillPoly(m1, [np.round(poly).astype(np.int32)], 1)
    inter = float((m1 & comp).sum())
    union = float((m1 | comp).sum())
    return inter / union if union else 0.0


def _close_notches(comp: np.ndarray) -> np.ndarray:
    """Fill bites and notches (a tree, a hut, a patch of different crop) so the plot's real shape shows."""
    ys, xs = np.nonzero(comp)
    if len(ys) == 0:
        return comp
    k = int(min(41, max(5, 0.15 * min(np.ptp(ys) + 1, np.ptp(xs) + 1)))) | 1
    padded = cv2.copyMakeBorder(comp, k, k, k, k, cv2.BORDER_CONSTANT, value=0)
    closed = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return closed[k:-k, k:-k]


def _fit_shape(comp: np.ndarray, contour: np.ndarray):
    """Return a simplified *observed contour*, never a forced rectangle or convex hull.

    A light close removes one/two-pixel segmentation holes. The contour itself is retained,
    including concavities and non-rectangular corners that are common in real farm parcels.
    The second return value is a compactness/shape score used only as a review signal.
    """
    cleaned = cv2.morphologyEx(
        comp.astype(np.uint8), cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if contours:
        contour = max(contours, key=cv2.contourArea)
    perimeter = cv2.arcLength(contour, True)
    if perimeter <= 0:
        return np.empty((0, 2), np.float32), 0.0
    # Try progressively finer approximations and retain enough vertices to preserve real corners.
    best = None
    for eps in (0.004, 0.006, 0.009, 0.012, 0.016, 0.020):
        approx = cv2.approxPolyDP(contour, max(0.8, eps * perimeter), True).reshape(-1, 2)
        if len(approx) >= 3:
            best = approx
            if len(approx) <= 36:
                break
    if best is None:
        best = contour.reshape(-1, 2)
    # score is a geometry regularity cue, not a claim that the field is rectangular.
    area = max(1.0, float(cv2.contourArea(contour)))
    hull_area = max(area, float(cv2.contourArea(cv2.convexHull(contour))))
    solidity = min(1.0, area / hull_area)
    score = 0.55 * solidity + 0.45 * min(1.0, len(best) / 8.0)
    return best.astype(np.float32), float(score)


def _split_two(lab_crop: np.ndarray, mask: np.ndarray, min_px: float):
    """Split one wall-enclosed area into two colour groups (e.g. two fields with no visible bund)."""
    ys, xs = np.nonzero(mask)
    if len(ys) < 400:
        return []
    data = lab_crop[ys, xs].astype(np.float32)
    samp = data[:: max(1, len(data) // 20000)]
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    _, _, centers = cv2.kmeans(samp, 2, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    if np.linalg.norm(centers[0] - centers[1]) < 16:
        return []
    side = (np.linalg.norm(data - centers[1], axis=1) < np.linalg.norm(data - centers[0], axis=1))
    g = np.zeros(mask.shape, np.uint8)
    g[ys, xs] = side.astype(np.uint8) * 255
    g = cv2.medianBlur(g, 15) > 127                       # remove speckle -> solid blocks
    ma = mask.astype(bool)
    groups = [ma & g, ma & ~g]
    if min(grp.sum() for grp in groups) < 0.25 * ma.sum():
        return []
    out = []
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for grp in groups:
        grp = cv2.morphologyEx(grp.astype(np.uint8), cv2.MORPH_OPEN, k5)
        n, cl = cv2.connectedComponents(grp, connectivity=4)
        for i in range(1, n):
            part = (cl == i).astype(np.uint8)
            if part.sum() >= min_px:
                out.append(part)
    return out


def detect_plots(imagery: Imagery, ring_lonlat, params: Params, progress=None, debug: dict | None = None):
    """Return (features, info). Features are GeoJSON-like dicts without IDs yet."""
    cb = progress or (lambda f, m: None)
    if not isinstance(imagery.img, np.ndarray) or imagery.img.ndim != 3 or imagery.img.shape[2] != 3:
        raise ValueError("Satellite imagery must be an RGB image with three channels.")
    if imagery.img.size == 0 or ring_lonlat is None or len(ring_lonlat) < 4:
        raise ValueError("A valid satellite image and closed audit polygon are required.")
    if not (0 < params.min_area_acre < params.max_area_acre):
        raise ValueError("Minimum plot area must be positive and smaller than maximum plot area.")
    img, z, ox, oy = imagery.img, imagery.z, imagery.ox, imagery.oy
    H, W = img.shape[:2]

    # ---- 1. working copy (down-scaled if big) --------------------------------
    s = min(1.0, PROC_MAX_PX / max(H, W))
    if s < 1.0:
        proc = cv2.resize(img, (max(1, round(W * s)), max(1, round(H * s))), interpolation=cv2.INTER_AREA)
    else:
        proc = img.copy()
    ph, pw = proc.shape[:2]
    sx, sy = pw / W, ph / H
    mpp_proc = imagery.mpp / ((sx + sy) / 2.0)

    # ---- 2. polygon mask in working-copy pixels ---------------------------------
    pts = []
    for lon, lat in ring_lonlat:
        gx, gy = lonlat_to_px(lon, lat, z)
        pts.append(((gx - ox) * sx, (gy - oy) * sy))
    aoi = np.zeros((ph, pw), np.uint8)
    cv2.fillPoly(aoi, [np.round(np.array(pts) * 16).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
    info = {"zoom": z, "mpp": round(imagery.mpp, 2), "regions": 0, "not_agricultural": 0,
            "too_small": 0, "too_large": 0, "bad_shape": 0,
            "engine": "Multi-cue CPU segmentation (SLIC + multi-scale edges + contour geometry)",
            "topology_overlaps": 0, "topology_review": 0,
            "accuracy_note": "Image-derived candidate boundaries; verify against field evidence and land records."}
    if int(aoi.sum()) < 2000:
        return [], info

    # ---- 3. superpixels --------------------------------------------------------
    cb(0.30, "Finding field boundaries...")
    smooth = cv2.bilateralFilter(proc, 5, 18, 5)
    lab = cv2.cvtColor(smooth, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_s = cv2.GaussianBlur(lab, (0, 0), 1.0)
    gx_ = cv2.Sobel(lab_s, cv2.CV_32F, 1, 0, ksize=3)
    gy_ = cv2.Sobel(lab_s, cv2.CV_32F, 0, 1, ksize=3)
    edge = np.sqrt((gx_ ** 2 + gy_ ** 2).sum(axis=2)) / 4.0

    cb(0.38, "Detecting straight field edges...")
    walls = _find_walls(proc, lab, mpp_proc, aoi).astype(bool)
    seg_in = smooth.copy()
    seg_in[walls] = 0                                      # walls steer the superpixel borders

    n_seg = int(np.clip(aoi.sum() / 650.0, 220, 5000))
    try:
        seg = segmentation.slic(seg_in, n_segments=n_seg, compactness=7.5, sigma=0.6, start_label=1,
                                enforce_connectivity=True, mask=aoi.astype(bool))
    except TypeError:                                      # very old scikit-image without mask=
        seg = segmentation.slic(seg_in, n_segments=n_seg, compactness=7.5, sigma=0.6, start_label=1)
        seg[aoi == 0] = 0
    seg = seg.astype(np.int64)
    seg[(aoi == 1) & (seg == 0)] = seg.max() + 1
    wall_label = int(seg.max()) + 1
    seg[walls & (aoi == 1)] = wall_label                   # one label for every wall pixel

    # ---- 4. merge look-alike neighbours that are not split by a visible edge ----
    cb(0.50, "Merging regions into plots...")
    lab_rag = lab.copy()
    lab_rag[aoi == 0] = -5000.0                            # outside polygon never merges with inside
    lab_rag[seg == wall_label] = -5000.0                   # walls never merge with fields
    rag = graph.rag_mean_color(lab_rag, seg, connectivity=1)
    bstats = _boundary_stats(seg, edge)
    for u, v, d in rag.edges(data=True):
        es, ec = bstats.get((min(u, v), max(u, v)), (0.0, 0.0))
        d["esum"], d["ecnt"] = es, ec
        d["weight"] = d["weight"] + EDGE_K * (es / ec if ec else 0.0)
    small_px = 150.0 / (mpp_proc ** 2)                     # ~150 m2: blotches / patches inside a field

    def weight_func(g, src, dst, n):
        d = _edge_weight(g, src, dst, n)
        smallest = min(g.nodes[dst]["pixel count"] + g.nodes[src]["pixel count"], g.nodes[n]["pixel count"])
        d["weight"] *= 0.45 + 0.55 * min(1.0, smallest / small_px)   # tiny patches merge into neighbours easily
        return d

    for u, v, d in rag.edges(data=True):
        smallest = min(rag.nodes[u]["pixel count"], rag.nodes[v]["pixel count"])
        d["weight"] *= 0.45 + 0.55 * min(1.0, smallest / small_px)
    merged = graph.merge_hierarchical(
        seg, rag, thresh=params.strictness, rag_copy=False, in_place_merge=True,
        merge_func=_merge_nodes, weight_func=weight_func,
    )
    lab_in = merged.astype(np.int64) + 1
    lab_in[aoi == 0] = 0
    lab_in[seg == wall_label] = 0                          # walls are not part of any plot

    # ---- 5. describe each region ----------------------------------------------
    cb(0.70, "Classifying regions...")
    n = int(lab_in.max()) + 1
    flat = lab_in.ravel()
    cnt = np.bincount(flat, minlength=n).astype(np.float64)
    safe = np.maximum(cnt, 1.0)

    def mean_of(ch):
        return np.bincount(flat, weights=ch.ravel().astype(np.float64), minlength=n) / safe

    R, G, B = (mean_of(smooth[..., i]) for i in range(3))
    gray = cv2.GaussianBlur(cv2.cvtColor(proc, cv2.COLOR_RGB2GRAY), (0, 0), 1.2).astype(np.float64)
    m1, m2 = mean_of(gray), mean_of(gray ** 2)
    tex = np.sqrt(np.maximum(m2 - m1 ** 2, 0.0))

    green, bare = _land_class(R, G, B, tex, params.include_bare)
    agri = green | bare

    px_per_m2 = 1.0 / (mpp_proc ** 2)
    min_px = params.min_area_acre * M2_PER_ACRE * px_per_m2
    max_px = params.max_area_acre * M2_PER_ACRE * px_per_m2

    present = cnt > 0
    present[0] = False
    info["regions"] = int(present.sum())
    not_agri = present & ~agri
    small = present & agri & (cnt < min_px)
    large = present & agri & (cnt > max_px)
    cand = present & agri & (cnt >= min_px) & (cnt <= max_px)
    info["not_agricultural"], info["too_small"], info["too_large"] = (
        int(not_agri.sum()), int(small.sum()), int(large.sum()))

    if debug is not None:
        debug.update(walls=walls, lab_in=lab_in, agri=agri, green=green, bare=bare, cnt=cnt, tex=tex,
                     min_px=min_px, max_px=max_px, proc=proc, aoi=aoi, mpp_proc=mpp_proc)
    # ---- 6. outlines: preserve actual region contours --------------------------
    cb(0.80, "Fitting plot shapes...")
    objs = ndi.find_objects(lab_in)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    pad = 2
    cands = []
    for L in np.where(cand)[0]:
        if L - 1 >= len(objs) or objs[L - 1] is None:
            continue
        sl = objs[L - 1]
        sub = (lab_in[sl] == L).astype(np.uint8)
        sub = cv2.copyMakeBorder(sub, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        sub = cv2.morphologyEx(sub, cv2.MORPH_OPEN, kernel)
        sub = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, kernel)
        cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in cnts:
            if len(c) < 5:
                continue
            comp = np.zeros_like(sub)
            cv2.drawContours(comp, [c], -1, 1, -1)
            area_px = float(comp.sum())
            if area_px > 0 and float((sub & comp).sum()) / area_px < 0.93:
                info["bad_shape"] += 1                         # ring / surround of other plots, not a plot
                continue
            if area_px < min_px or area_px > max_px:
                info["too_small" if area_px < min_px else "too_large"] += 1
                continue
            area_c = cv2.contourArea(c)
            hull_a = cv2.contourArea(cv2.convexHull(c))
            (_, _), (rw, rh), _ = cv2.minAreaRect(c)
            short_m, long_m = min(rw, rh) * mpp_proc, max(rw, rh) * mpp_proc
            if (hull_a <= 0 or area_c / hull_a < MIN_SOLIDITY or short_m < params.min_width_m
                    or short_m / max(long_m, 1e-6) < 0.12):
                info["bad_shape"] += 1
                continue
            poly, iou = _fit_shape(comp, c)
            if iou < MIN_FIT_IOU:                              # not rectangle-like: simplified outline
                poly = cv2.approxPolyDP(c, max(1.5, 0.02 * cv2.arcLength(c, True)), True).reshape(-1, 2)
                iou = 0.0
            poly = np.asarray(poly, np.float64) + [sl[1].start - pad, sl[0].start - pad]   # -> working-image px
            cands.append({"poly": poly, "iou": iou, "fit": iou, "green": bool(green[L])})

    # ---- 6b. areas enclosed by candidate field edges -> one plot each -----------------
    # Colour-based regions fragment when a field has patchy crop; an area bounded by straight edges
    # does not, so it is the more reliable plot outline whenever it looks like a single field.
    wall_c = cv2.morphologyEx(walls.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    free = ((aoi == 1) & (wall_c == 0)).astype(np.uint8)
    free = cv2.morphologyEx(free, cv2.MORPH_OPEN, kernel)
    n_cells, cell_lab = cv2.connectedComponents(free, connectivity=4)
    cflat = cell_lab.ravel()
    ccnt = np.bincount(cflat, minlength=n_cells).astype(np.float64)
    csafe = np.maximum(ccnt, 1.0)

    def cmean(a):
        return np.bincount(cflat, weights=a.ravel().astype(np.float64), minlength=n_cells) / csafe

    cR, cG, cB = (cmean(smooth[..., i]) for i in range(3))
    var_sum = np.zeros(n_cells)
    for ch in range(3):
        var_sum += np.maximum(cmean(lab[..., ch] ** 2) - cmean(lab[..., ch]) ** 2, 0.0)
    spread = np.sqrt(var_sum)
    ctex = np.sqrt(np.maximum(cmean(gray ** 2) - cmean(gray) ** 2, 0.0))
    cgreen, cbare = _land_class(cR, cG, cB, ctex, params.include_bare)
    cagri = cgreen | cbare
    sm = smooth.astype(np.float32)
    px_sum = sm.sum(axis=2) + 1e-6
    px_green = (((2 * sm[..., 1] - sm[..., 0] - sm[..., 2]) / px_sum >= VEG_T) & (px_sum / 3.0 >= 35)).astype(np.float64)
    cfrac = cmean(px_green)                                    # share of really green pixels in each cell
    ok_cells = (cagri & (~cgreen | (cfrac >= 0.6)) & (spread < 30.0)
                & (ccnt >= min_px) & (ccnt <= max_px))         # green OR bare: any farmland enclosed by bunds
    ok_cells[0] = False
    if debug is not None:
        debug.update(cell_lab=cell_lab, c_spread=spread, c_cnt=ccnt, c_agri=cagri, c_tex=ctex)
    cobjs = ndi.find_objects(cell_lab)
    info["cells"] = 0

    def emit_cell(comp_pad, off, is_green, split_part=False):
        cnts, _ = cv2.findContours(comp_pad, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            return
        c = max(cnts, key=cv2.contourArea)
        comp1 = np.zeros_like(comp_pad)
        cv2.drawContours(comp1, [c], -1, 1, -1)
        if comp1.sum() < min_px or comp_pad.sum() < 0.93 * comp1.sum():   # too small, or a ring around other plots
            return
        (_, _), (rw, rh), _ = cv2.minAreaRect(c)
        if min(rw, rh) * mpp_proc < params.min_width_m:
            return
        poly, iou = _fit_shape(comp1, c)
        if split_part:
            if iou < 0.70:                       # colour-split pieces have jagged edges: only keep clean fits
                return
        elif iou < CELL_FIT_IOU:
            # Not a rectangle / quadrilateral (e.g. five-sided field): use the enclosed area itself.
            # Its sides are straight field edges, so the outline stays clean. Grow it by the width
            # of the edge lines that were removed around it.
            grown = cv2.dilate(comp1, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            gc, _ = cv2.findContours(grown, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            big = max(gc, key=cv2.contourArea)
            hull_a = cv2.contourArea(cv2.convexHull(big))
            if hull_a <= 0 or cv2.contourArea(big) / hull_a < 0.7:
                return
            poly = cv2.approxPolyDP(big, max(1.5, 0.012 * cv2.arcLength(big, True)), True).reshape(-1, 2)
            if len(poly) < 3:
                return
        poly = np.asarray(poly, np.float64) + [off[0], off[1]]
        fit_val = iou if (split_part or iou >= CELL_FIT_IOU) else 0.0
        cands.append({"poly": poly, "iou": 1.0 + iou, "fit": fit_val, "green": is_green})   # cells outrank colour regions
        info["cells"] += 1
        return True

    t2 = np.zeros((ph, pw), np.int32)                           # colour-region plots found so far
    for i_c, d in enumerate(cands, start=1):
        cv2.fillPoly(t2, [np.round(d["poly"]).astype(np.int32)], i_c)
    wall_d = cv2.dilate(wall_c, np.ones((7, 7), np.uint8))
    aoi_area = float(aoi.sum())

    enclosed_ok = []
    for Lc in np.where(ok_cells)[0]:
        if Lc - 1 >= len(cobjs) or cobjs[Lc - 1] is None:
            continue
        sl = cobjs[Lc - 1]
        off = (sl[1].start - pad, sl[0].start - pad)
        raw = (cell_lab[sl] == Lc).astype(np.uint8)
        # (a) enclosed by real field edges (or the user drew exactly one plot)?
        border = raw - cv2.erode(raw, np.ones((3, 3), np.uint8))
        wall_frac = float((border & wall_d[sl]).sum()) / max(1.0, float(border.sum()))
        whole_aoi = ccnt[Lc] >= 0.9 * aoi_area
        if wall_frac < (0.5 if cgreen[Lc] else 0.6) and not (whole_aoi and spread[Lc] < 10.0):
            continue                                               # bare land needs clearer bunds than green crop
        enclosed_ok.append(Lc)
        # (b) colour analysis already found two or more clean separate plots in here -> keep those
        ids, counts = np.unique(t2[sl][raw > 0], return_counts=True)
        clean = [i for i, n_ in zip(ids, counts)
                 if i > 0 and n_ >= 0.3 * ccnt[Lc] and cands[i - 1]["iou"] >= MIN_FIT_IOU]
        if len(clean) >= 2:
            continue
        if spread[Lc] < 12.0:                                     # one uniform field
            emit_cell(cv2.copyMakeBorder(raw, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0), off, bool(cgreen[Lc]))
            continue
        parts = _split_two(lab[sl], raw, min_px)                  # two different fields without a visible bund?
        done = 0
        for part in parts:
            pm = cv2.copyMakeBorder(part, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
            sel = part > 0
            mr, mg, mb = (float(smooth[sl][..., i][sel].mean()) for i in range(3))
            p_tex = float(gray[sl][sel].std())
            pg, pb = _land_class([mr], [mg], [mb], [p_tex], params.include_bare)
            is_green = bool(pg[0]) and px_green[sl][sel].mean() >= 0.5
            if not (is_green or bool(pb[0])):
                continue                                           # this part is not farmland
            done += bool(emit_cell(pm, off, bool(is_green), split_part=True))
        if done == 0 and spread[Lc] < CELL_SPREAD_T:              # split not clean -> keep the area as one plot
            emit_cell(cv2.copyMakeBorder(raw, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0), off, bool(cgreen[Lc]))

    support = cv2.dilate(((edge > 8.0) | walls).astype(np.uint8), np.ones((5, 5), np.uint8))
    cov = []
    feats = _finish(cands, aoi, min_px, info, sx, sy, ox, oy, z, support=support, canvas_out=cov)
    info["review"] = sum(1 for f in feats if f["properties"]["review"])
    smf = smooth.astype(np.float32)
    tot_px = smf.sum(axis=2) + 1e-6
    green_px = (((2 * smf[..., 1] - smf[..., 0] - smf[..., 2]) / tot_px >= VEG_T) & (tot_px / 3.0 >= 35))
    green_px = cv2.morphologyEx(green_px.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    farmland = ((green[lab_in] & (lab_in > 0)) | (green_px > 0)).astype(np.uint8)
    if enclosed_ok:                                                      # bare fields enclosed by bunds count too
        farmland[np.isin(cell_lab, enclosed_ok)] = 1
    info["missed"] = _missed_areas(farmland, cov[0], aoi, min_px, sx, sy, ox, oy, z)
    cb(1.0, "Done")
    return feats, info


def _missed_areas(farmland: np.ndarray, canvas: np.ndarray, aoi: np.ndarray, min_px: float,
                  sx: float, sy: float, ox: float, oy: float, z: int) -> list:
    """Farmland-looking areas inside the drawn polygon that no detected plot covers: likely missed plots."""
    gap = (farmland > 0) & (aoi > 0) & (cv2.dilate(canvas, np.ones((7, 7), np.uint8)) == 0)
    gap = cv2.morphologyEx(gap.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab = cv2.connectedComponents(gap, connectivity=4)
    out = []
    for i in range(1, n):
        comp = (lab == i).astype(np.uint8)
        px = float(comp.sum())
        if px < 0.3 * min_px:
            continue
        c = max(cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
        poly = cv2.approxPolyDP(c, 2.0, True).reshape(-1, 2)
        if len(poly) < 3:
            continue
        ring = []
        for x, y in poly:
            lon, lat = px_to_lonlat(ox + (x + 0.5) / sx, oy + (y + 0.5) / sy, z)
            ring.append([round(float(lon), 7), round(float(lat), 7)])
        ring.append(ring[0])
        ys, xs = np.nonzero(comp)
        c_lat = px_to_lonlat(ox + (xs.mean() + 0.5) / sx, oy + (ys.mean() + 0.5) / sy, z)[1]
        acre = (px / (sx * sy)) * metres_per_px(c_lat, z) ** 2 / M2_PER_ACRE
        out.append({"ring": ring, "area_acre": round(acre, 2), "status": "unverified farmland-like gap"})
    out.sort(key=lambda g: -g["area_acre"])
    return out[:25]


REVIEW_BELOW = 0.75    # plots with a lower confidence are flagged "needs review"


def _confidence(outline: np.ndarray, fit: float, support, aoi_free: np.ndarray):
    """
    0..1 score of how much a detected outline can be trusted:
      - shape: does it fit a clean rectangle / quadrilateral? (irregular outlines score low)
      - edge support: how much of the outline lies on a real, visible field edge in the image?
    Parts of the outline that run along the user's drawn polygon are ignored.
    """
    h, w = aoi_free.shape
    x0, y0 = np.floor(outline.min(0)).astype(int) - 4
    x1, y1 = np.ceil(outline.max(0)).astype(int) + 5
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    sf = 0.5
    if support is not None and x1 > x0 and y1 > y0:
        bm = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.polylines(bm, [np.round(outline - [x0, y0]).astype(np.int32)], True, 1, 2)
        sel = (bm > 0) & (aoi_free[y0:y1, x0:x1] > 0)
        if sel.sum() >= 20:
            sf = float((support[y0:y1, x0:x1][sel] > 0).mean())
    fs = 0.35 if fit < 0.6 else min(1.0, (fit - 0.6) / 0.3)
    return 0.45 * fs + 0.55 * sf, sf


def _bund_sides(outline: np.ndarray, support: np.ndarray, aoi_free: np.ndarray) -> int:
    """How many sides of a plot outline lie on a visible bund / track / canal (ignoring sides on the drawn border)."""
    h, w = support.shape
    n = 0
    pts = np.asarray(outline, np.float64)
    for p, q in zip(pts, np.roll(pts, -1, axis=0)):
        length = float(np.hypot(*(q - p)))
        if length < 12:
            continue
        t = np.linspace(0, 1, max(8, int(length / 2)))
        xs = np.clip(np.round(p[0] + (q[0] - p[0]) * t).astype(int), 0, w - 1)
        ys = np.clip(np.round(p[1] + (q[1] - p[1]) * t).astype(int), 0, h - 1)
        free = aoi_free[ys, xs] > 0                      # not on the drawn polygon's own border
        if free.sum() < 8:
            continue
        if float((support[ys, xs][free] > 0).mean()) >= 0.6:
            n += 1
    return n


def _finish(cands: list, aoi: np.ndarray, min_px: float, info: dict, sx: float, sy: float,
            ox: float, oy: float, z: int, support: np.ndarray | None = None,
            canvas_out: list | None = None) -> list:
    """Clip candidates to AOI, remove duplicate/overlap pixels, and flag topology repairs.

    Higher-priority candidates are processed first. Later candidates lose only pixels already
    occupied by an accepted plot; if a material part is removed, the result is flagged for review.
    This guarantees non-overlapping exported plot masks, but does NOT claim that the shared edge
    is legally or physically correct.
    """
    ph, pw = aoi.shape
    aoi_free = cv2.erode(aoi, np.ones((13, 13), np.uint8))
    aoi_total = float(aoi.sum())
    polys = [np.asarray(d["poly"], np.float32).reshape(-1, 1, 2) for d in cands]
    areas = [abs(cv2.contourArea(p)) for p in polys]
    swallow = set()
    for i, p in enumerate(polys):
        inside = [j for j in range(len(cands)) if j != i and areas[j] * 2.5 < areas[i]
                  and cands[j].get("fit", 0.0) >= 0.78
                  and areas[j] >= 0.3 * min_px * sx * sy
                  and cv2.pointPolygonTest(p, tuple(float(v) for v in polys[j].reshape(-1, 2).mean(0)), False) >= 0]
        if len(inside) >= 2:
            swallow.add(i)
    cands = [d for i, d in enumerate(cands) if i not in swallow]
    # Strong enclosed-cell candidates outrank ordinary colour regions; within a class prefer fit.
    cands.sort(key=lambda d: (float(d.get("iou", 0.0)), float(d.get("fit", 0.0))), reverse=True)

    canvas = np.zeros((ph, pw), np.uint8)
    feats = []
    for d in cands:
        poly = np.asarray(d["poly"], np.float64)
        if len(poly) < 3 or not np.isfinite(poly).all():
            continue
        x0, y0 = np.floor(poly.min(0)).astype(int) - 2
        x1, y1 = np.ceil(poly.max(0)).astype(int) + 3
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, pw), min(y1, ph)
        if x1 <= x0 or y1 <= y0:
            continue
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(m, [np.round((poly - [x0, y0]) * 16).astype(np.int32)], 1,
                     lineType=cv2.LINE_8, shift=4)
        full_area = float(m.sum())
        m &= aoi[y0:y1, x0:x1]
        clipped_area = float(m.sum())
        if clipped_area < min_px or full_area <= 0:
            info["too_small"] += 1
            continue
        occupied = canvas[y0:y1, x0:x1] > 0
        overlap_px = int((m > 0)[occupied].sum())
        overlap_pct = 100.0 * overlap_px / max(1.0, clipped_area)
        if overlap_px:
            m[occupied] = 0
        area_px = float(m.sum())
        if area_px < min_px:
            info["topology_overlaps"] += 1
            continue
        if overlap_pct >= 1.0:
            info["topology_overlaps"] += 1
        # Extract the actual surviving contour after AOI clipping and overlap subtraction.
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        contour = contours[0]
        component_count = len(contours)
        if len(contour) < 3:
            continue
        # Preserve concave/irregular edges; do not replace with a rectangle or convex hull.
        outline_local = cv2.approxPolyDP(contour, 0.8, True).reshape(-1, 2)
        if len(outline_local) < 3:
            outline_local = contour.reshape(-1, 2)
        outline = outline_local.astype(np.float64) + [x0, y0]
        conf, sf = _confidence(outline, d.get("fit", 0.0), support, aoi_free)
        topology_review = bool(overlap_pct > 0.0 or component_count > 1)
        if topology_review:
            conf = min(conf, 0.69)
        if (support is not None and not d["green"] and area_px < 0.85 * aoi_total
                and (sf < BARE_MIN_SUPPORT or _bund_sides(outline, support, aoi_free) < 2)):
            info["not_agricultural"] += 1
            continue

        # Update occupied mask only after candidate passes all filters.
        canvas[y0:y1, x0:x1] |= m
        ring = []
        for x, y in outline:
            lon, lat = px_to_lonlat(ox + (x + 0.5) / sx, oy + (y + 0.5) / sy, z)
            ring.append([round(lon, 7), round(lat, 7)])
        if ring and ring[0] != ring[-1]:
            ring.append(ring[0])
        ys, xs = np.nonzero(m)
        cx_p, cy_p = float(xs.mean()) + x0, float(ys.mean()) + y0
        c_lon, c_lat = px_to_lonlat(ox + (cx_p + 0.5) / sx, oy + (cy_p + 0.5) / sy, z)
        area_m2 = (area_px / (sx * sy)) * metres_per_px(c_lat, z) ** 2
        feats.append({
            "type": "Feature",
            "properties": {
                "area_acre": round(area_m2 / M2_PER_ACRE, 3),
                "area_kanal": round(area_m2 / M2_PER_KANAL, 2),
                "area_ha": round(area_m2 / M2_PER_HA, 3),
                "land_cover": "Green crop" if d["green"] else "Bare / ploughed / fallow",
                "confidence": int(round(conf * 100)),
                "review": bool(conf < REVIEW_BELOW or topology_review),
                "topology_review": topology_review,
                "overlap_removed_pct": round(overlap_pct, 2),
                "component_count": int(component_count),
                "boundary_support": round(float(sf), 2),
                "centroid_lat": round(c_lat, 6),
                "centroid_lon": round(c_lon, 6),
                "_sort": (int(cy_p // 160), cx_p),
            },
            "geometry": {"type": "Polygon", "coordinates": [ring]},
        })
    feats.sort(key=lambda f: f["properties"]["_sort"])
    for f in feats:
        f["properties"].pop("_sort", None)
    info["plots"] = len(feats)
    info["topology_review"] = sum(bool(f["properties"].get("topology_review")) for f in feats)
    if canvas_out is not None:
        canvas_out.append(canvas)
    return feats



def assign_ids(features: list, prefix: str, run_code: str) -> list:
    """Unique ID per plot: PREFIX-RUNCODE-0001 (run code is unique per detection run)."""
    for i, f in enumerate(features, start=1):
        pid = f"{prefix}-{run_code}-{i:04d}"
        props = f["properties"]
        f["properties"] = {"plot_id": pid, **{k: v for k, v in props.items() if k != "plot_id"}}
    return features


def new_run_code() -> str:
    return uuid.uuid4().hex[:4].upper()



# --------------------------------------------------------------------------- #
# Place search & names (OpenStreetMap Nominatim - free, please keep usage light)
# --------------------------------------------------------------------------- #
NOMINATIM = "https://nominatim.openstreetmap.org"


def search_places(query: str, limit: int = 6) -> list[dict]:
    """Search a place name in Pakistan. Returns [{name, lat, lon, bbox:(s,w,n,e)}]."""
    query = (query or "").strip()
    if not query:
        return []
    try:
        r = requests.get(f"{NOMINATIM}/search", headers=HEADERS, timeout=15, params={
            "q": query, "format": "jsonv2", "limit": limit, "countrycodes": "pk",
            "addressdetails": 0, "accept-language": "en"})
        r.raise_for_status()
    except requests.RequestException:
        return []
    out = []
    for it in r.json():
        bb = it.get("boundingbox") or []
        out.append({
            "name": it.get("display_name", query),
            "lat": float(it["lat"]), "lon": float(it["lon"]),
            "bbox": tuple(float(v) for v in bb) if len(bb) == 4 else None,   # (south, north, west, east)
        })
    return out


def place_name(lat: float, lon: float) -> dict:
    """Village / tehsil / district name for a point. Returns {} when it cannot be looked up."""
    try:
        r = requests.get(f"{NOMINATIM}/reverse", headers=HEADERS, timeout=15, params={
            "lat": lat, "lon": lon, "format": "jsonv2", "zoom": 14, "addressdetails": 1,
            "accept-language": "en"})
        r.raise_for_status()
        a = r.json().get("address", {})
    except (requests.RequestException, ValueError):
        return {}
    village = (a.get("village") or a.get("hamlet") or a.get("suburb") or a.get("town")
               or a.get("neighbourhood") or a.get("city") or "")
    tehsil = a.get("county") or a.get("city_district") or a.get("municipality") or ""
    district = a.get("state_district") or a.get("district") or ""
    province = a.get("state") or ""
    parts = [p for p in (village, tehsil, district, province) if p]
    dedup = [p for i, p in enumerate(parts) if p not in parts[:i]]
    return {"village": village, "tehsil": tehsil, "district": district, "province": province,
            "label": ", ".join(dedup)}


# --------------------------------------------------------------------------- #
# Exports
# --------------------------------------------------------------------------- #
def to_geojson(features: list, ring_lonlat=None, meta: dict | None = None) -> dict:
    fc = {"type": "FeatureCollection", "features": features}
    if meta:
        fc["properties"] = meta
    if ring_lonlat:
        fc["aoi"] = {"type": "Polygon", "coordinates": [[list(p) for p in ring_lonlat]]}
    return fc


def to_rows(features: list) -> list[dict]:
    rows = []
    for f in features:
        ring = f["geometry"]["coordinates"][0]
        wkt = "POLYGON((" + ", ".join(f"{x} {y}" for x, y in ring) + "))"
        rows.append({**f["properties"], "geometry_wkt": wkt})
    return rows


# --------------------------------------------------------------------------- #
# Storage (SQLite). NOTE: Streamlit Community Cloud's disk is ephemeral - use the
# download buttons for permanent copies, or point DB_PATH at a persistent volume.
# --------------------------------------------------------------------------- #
DB_PATH = Path(__file__).parent / "data" / "audits.db"


def _conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.execute(
        """CREATE TABLE IF NOT EXISTS audits (
               audit_id TEXT PRIMARY KEY, saved_at TEXT, mill TEXT, auditor TEXT, notes TEXT,
               n_plots INTEGER, total_acres REAL, aoi_json TEXT, plots_json TEXT, location TEXT)"""
    )
    try:
        con.execute("ALTER TABLE audits ADD COLUMN location TEXT")   # upgrade older databases
    except sqlite3.OperationalError:
        pass
    return con


def save_audit(audit_id: str, mill: str, auditor: str, notes: str, features: list, ring_lonlat,
               location: str = "") -> None:
    total = round(sum(f["properties"]["area_acre"] for f in features), 3)
    with _conn() as con:
        con.execute(
            "INSERT OR REPLACE INTO audits (audit_id, saved_at, mill, auditor, notes, n_plots, total_acres, "
            "aoi_json, plots_json, location) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (audit_id, datetime.now().strftime("%Y-%m-%d %H:%M"), mill, auditor, notes,
             len(features), total, json.dumps([list(p) for p in ring_lonlat]), json.dumps(features), location),
        )


def list_audits() -> list[dict]:
    with _conn() as con:
        cur = con.execute(
            "SELECT audit_id, saved_at, mill, auditor, location, n_plots, total_acres, notes FROM audits "
            "ORDER BY saved_at DESC")
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]


def load_audit(audit_id: str):
    with _conn() as con:
        row = con.execute(
            "SELECT mill, auditor, notes, aoi_json, plots_json, location FROM audits WHERE audit_id=?",
            (audit_id,)).fetchone()
    if not row:
        return None
    return {"mill": row[0], "auditor": row[1], "notes": row[2],
            "ring": [tuple(p) for p in json.loads(row[3])], "features": json.loads(row[4]),
            "location": row[5] or ""}


def delete_audit(audit_id: str) -> None:
    with _conn() as con:
        con.execute("DELETE FROM audits WHERE audit_id=?", (audit_id,))
