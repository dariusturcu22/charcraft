"""Character artwork -> cookie cutter + embosser stamp (two watertight STL meshes).

STL orientation = print orientation, working face up:
  * cutter: support flange on the bed (z=0), cutting edge on top.
  * stamp : flat back on the bed (z=0), embossing lines on top (no supports needed).
Both parts are flipped over for use, which mirrors X, so the 2D geometry is mirrored
before extrusion and the imprint on the dough matches the original artwork.
"""
from __future__ import annotations

import base64
import io
from dataclasses import dataclass

import cv2
import manifold3d as m3d
import numpy as np
import trimesh
from PIL import Image
from shapely import affinity
from shapely.geometry import LineString, MultiPolygon, Polygon, box
from shapely.ops import unary_union
from skimage.measure import find_contours
from skimage.morphology import remove_small_objects, skeletonize

from .imageprep import Prepared, line_art_mask


@dataclass
class CutterCfg:
    target_mm: float = 85.0
    upsample: int = 3
    close_r: float = 0.9
    open_r: float = 0.9
    base_round_r: float = 4.0
    base_sag: float = 0.03
    simplify_tol: float = 0.04
    solid_dark_L: float = 45.0
    min_stroke_mm: float = 1.6
    line_w: float = 0.9
    line_edge_margin: float = 0.8
    min_print_w: float = 0.8
    cut_h: float = 15.0
    wall_base: float = 1.2
    wall_edge: float = 0.6
    taper_h: float = 3.0
    taper_steps: int = 15
    flange_w: float = 4.0
    flange_t: float = 2.5
    clearance: float = 0.8
    plate_t: float = 2.5
    emboss_h: float = 3.5
    handle: bool = False
    handle_h: float = 12.0
    handle_t: float = 3.0
    handle_len_frac: float = 0.45
    handle_round_r: float = 1.0


# ----------------------------------------------------------------------------- geometry helpers
def largest(geom):
    if isinstance(geom, MultiPolygon):
        return max(geom.geoms, key=lambda g: g.area)
    return geom


def polys(geom):
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    return [g for g in getattr(geom, "geoms", []) if isinstance(g, Polygon) and not g.is_empty]


def rings_from_raster(field: np.ndarray, level: float = 0.5):
    padded = np.pad(field, 1, constant_values=0)
    region = Polygon()
    for c in find_contours(padded, level):
        if len(c) < 4:
            continue
        p = Polygon(np.c_[c[:, 1] - 1, c[:, 0] - 1]).buffer(0)
        if p.area > 1:
            region = region.symmetric_difference(p)
    return region.buffer(0)


def disk(r_px: float):
    r = max(1, int(round(r_px)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def mirror(g):
    return affinity.scale(g, -1, 1, origin=(0, 0))


def to_cross_section(geom) -> m3d.CrossSection:
    contours = []
    for p in polys(geom):
        for pp in polys(p.buffer(0)):
            contours.append(np.asarray(pp.exterior.coords)[:-1])
            contours.extend(np.asarray(r.coords)[:-1] for r in pp.interiors)
    return m3d.CrossSection(contours, m3d.FillRule.EvenOdd)


def extrude(geom, z0: float, z1: float) -> m3d.Manifold:
    return m3d.Manifold.extrude(to_cross_section(geom), z1 - z0).translate((0, 0, z0))


def to_trimesh(man: m3d.Manifold) -> trimesh.Trimesh:
    mesh = man.to_mesh()
    return trimesh.Trimesh(vertices=np.asarray(mesh.vert_properties)[:, :3],
                           faces=np.asarray(mesh.tri_verts), process=True)


# ----------------------------------------------------------------------------- 2D extraction
def extract_2d(p: Prepared, cfg: CutterCfg):
    rgb, fg = p.rgb, p.mask
    U = cfg.upsample
    up = cv2.resize(rgb, None, fx=U, fy=U, interpolation=cv2.INTER_CUBIC)
    ys, xs = np.where(fg)
    y_top, y_bot = ys.min(), ys.max()
    H = y_bot - y_top

    # Bust cropped by the image edge -> cut at the neck (narrowest row in the lower third)
    y_cut = y_bot + 1
    if p.cut_bottom:
        widths = np.array([np.ptp(np.where(r)[0]) if r.any() else 0 for r in fg])
        lo = int(y_top + 0.65 * H)
        if y_bot - 1 > lo:
            y_neck = lo + int(np.argmin(widths[lo:y_bot - 1]))
            y_cut = y_neck
            while y_cut + 1 < y_bot and widths[y_cut + 1] <= 1.05 * widths[y_neck]:
                y_cut += 1

    fg_up = cv2.resize(fg * 255, None, fx=U, fy=U, interpolation=cv2.INTER_LINEAR)
    fg_up = cv2.GaussianBlur(fg_up.astype(np.float32) / 255, (0, 0), U * 0.6)
    sil_px = largest(rings_from_raster(fg_up))
    sag = cfg.base_sag * H * U if p.cut_bottom else 0.0
    if p.cut_bottom:
        x0, x1 = xs.min() * U - 10, (xs.max() + 1) * U + 10
        xx = np.linspace(x0, x1, 200)
        yy = y_cut * U + sag * (1 - ((xx - (x0 + x1) / 2) / ((x1 - x0) / 2)) ** 2)
        keep = Polygon([(x0, -10)] + list(zip(xx, yy)) + [(x1, -10)])
        sil_px = largest(sil_px.intersection(keep))

    def px_to_mm(g, s):
        return affinity.affine_transform(g, [s, 0, 0, -s, 0, 0])

    b = sil_px.bounds
    s = cfg.target_mm / max(b[2] - b[0], b[3] - b[1])
    sil = px_to_mm(sil_px, s)
    sil = largest(sil.buffer(cfg.close_r, quad_segs=8).buffer(-cfg.close_r, quad_segs=8))
    sil = largest(sil.buffer(-cfg.open_r, quad_segs=8).buffer(cfg.open_r, quad_segs=8))
    if p.cut_bottom:
        minx, miny, maxx, maxy = sil.bounds
        band = box(minx - 1, miny - 1, maxx + 1, miny + (sag / U) * s + 2 * cfg.base_round_r + 1)
        opened = sil.buffer(-cfg.base_round_r, quad_segs=16).buffer(cfg.base_round_r, quad_segs=16)
        sil = largest(sil.difference(band.difference(opened)).buffer(0))
    sil = Polygon(sil.exterior).simplify(cfg.simplify_tol, preserve_topology=True)

    minx, miny, maxx, maxy = sil.bounds
    f = cfg.target_mm / max(maxx - minx, maxy - miny)
    s *= f
    sil = affinity.scale(sil, f, f, origin=(0, 0))
    mm_per_px = s

    # interior lines: uniform-width strokes from the skeleton + solid dark areas (nose, pupils)
    L = cv2.cvtColor(up, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32) * (100 / 255)
    lines = line_art_mask(up, kernel_px=3 * U)
    solid = L < cfg.solid_dark_L
    r_half = cfg.line_w / 2 / mm_per_px
    solid = cv2.morphologyEx(solid.astype(np.uint8), cv2.MORPH_OPEN, disk(r_half)).astype(bool)
    lines |= solid
    lines = cv2.morphologyEx(lines.astype(np.uint8), cv2.MORPH_CLOSE, disk(U * 0.5)).astype(bool)
    lines = remove_small_objects(lines, max_size=max(4, int((0.6 / mm_per_px) ** 2)))
    skel = skeletonize(lines)
    skel = remove_small_objects(skel, max_size=int(cfg.min_stroke_mm / mm_per_px), connectivity=2)
    dist = cv2.distanceTransform((~skel).astype(np.uint8), cv2.DIST_L2, 5)
    field = np.maximum((dist <= r_half).astype(np.float32), solid.astype(np.float32))
    field = cv2.GaussianBlur(field, (0, 0), U * 0.35)
    lines_mm = px_to_mm(rings_from_raster(field), s)

    plate = largest(sil.buffer(-cfg.clearance, quad_segs=8))
    lines_mm = lines_mm.intersection(plate.buffer(-cfg.line_edge_margin, quad_segs=8))
    lines_mm = lines_mm.simplify(cfg.simplify_tol, preserve_topology=True).buffer(0)
    lines_mm = unary_union([Polygon(q.exterior, [h for h in q.interiors if Polygon(h).area > 3.0])
                            for q in polys(lines_mm)])
    r = cfg.min_print_w / 2
    lines_mm = lines_mm.buffer(-r, quad_segs=8).buffer(r, quad_segs=8)
    lines_mm = unary_union([q for q in polys(lines_mm)
                            if q.area >= cfg.line_w * cfg.min_stroke_mm]).buffer(0)

    cx, cy = sil.centroid.x, sil.centroid.y
    sil, plate, lines_mm = (affinity.translate(g, -cx, -cy) for g in (sil, plate, lines_mm))
    # placement of the source image in mm (for the preview underlay)
    img_box = (-cx, -cy - rgb.shape[0] * s * U, rgb.shape[1] * s * U, rgb.shape[0] * s * U)
    return sil, plate, lines_mm, img_box


# ----------------------------------------------------------------------------- 3D
def build_cutter(sil, cfg: CutterCfg) -> m3d.Manifold:
    z_taper = cfg.cut_h - cfg.taper_h
    parts = [extrude(sil.buffer(cfg.wall_base, quad_segs=8).difference(sil), 0, z_taper)]
    n, dz = cfg.taper_steps, cfg.taper_h / cfg.taper_steps
    for i in range(n):
        t = cfg.wall_base - (cfg.wall_base - cfg.wall_edge) * (i + 1) / n
        parts.append(extrude(sil.buffer(t, quad_segs=8).difference(sil),
                             z_taper + i * dz, z_taper + (i + 1) * dz))
    parts.append(extrude(sil.buffer(cfg.wall_base + cfg.flange_w, quad_segs=8).difference(sil),
                         0, cfg.flange_t))
    return m3d.Manifold.batch_boolean(parts, m3d.OpType.Add)


def _stadium(cx, cy, length, width):
    r = width / 2
    return LineString([(cx, cy - length / 2 + r), (cx, cy + length / 2 - r)]).buffer(r, quad_segs=6)


def build_stamp(plate, lines, cfg: CutterCfg) -> m3d.Manifold:
    z_plate = cfg.handle_h if cfg.handle else 0.0
    plate_m = extrude(plate, z_plate, z_plate + cfg.plate_t)
    emb = extrude(lines, z_plate + cfg.plate_t - 0.01, z_plate + cfg.plate_t + cfg.emboss_h)
    parts = [plate_m, emb] if not lines.is_empty else [plate_m]
    if cfg.handle:
        c = plate.centroid if plate.contains(plate.centroid) else plate.representative_point()
        length = cfg.handle_len_frac * (plate.bounds[3] - plate.bounds[1])
        safe = plate.buffer(-2.0)
        while length > 3 * cfg.handle_t and not safe.contains(_stadium(c.x, c.y, length, cfg.handle_t)):
            length *= 0.95
        rr, k, layers = cfg.handle_round_r, 8, []
        for i in range(k + 1):
            a = np.pi / 2 * i / k
            inset, z = rr * (1 - np.sin(a)), rr * (1 - np.cos(a))
            st = _stadium(c.x, c.y, length - 2 * inset, cfg.handle_t - 2 * inset)
            layers.append(extrude(st, z, z + 1e-3) if i < k else extrude(st, z, z_plate + 0.01))
        parts.append(m3d.Manifold.batch_hull(layers))
    return m3d.Manifold.batch_boolean(parts, m3d.OpType.Add)


# ----------------------------------------------------------------------------- outputs
def _svg_path(geom) -> str:
    d = []
    for q in polys(geom):
        for ring in [q.exterior, *q.interiors]:
            c = np.asarray(ring.coords)
            d.append("M" + "L".join(f"{x:.2f},{-y:.2f}" for x, y in c) + "Z")
    return "".join(d)


def preview_svg(sil, plate, lines, rgb, img_box) -> str:
    minx, miny, maxx, maxy = sil.bounds
    pad = 3
    vb = f"{minx - pad:.2f} {-maxy - pad:.2f} {maxx - minx + 2 * pad:.2f} {maxy - miny + 2 * pad:.2f}"
    thumb = Image.fromarray(rgb)
    thumb.thumbnail((400, 400))
    buf = io.BytesIO()
    thumb.convert("RGB").save(buf, "JPEG", quality=70)
    href = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    ix, iy, iw, ih = img_box
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{vb}">'
        f'<image href="{href}" x="{ix:.2f}" y="{-(iy + ih):.2f}" width="{iw:.2f}" height="{ih:.2f}" '
        f'opacity="0.35" preserveAspectRatio="none"/>'
        f'<path d="{_svg_path(lines)}" fill="#2f9e55" fill-rule="evenodd"/>'
        f'<path d="{_svg_path(plate)}" fill="none" stroke="#2f6fde" stroke-width="0.35" stroke-dasharray="1.2 0.8"/>'
        f'<path d="{_svg_path(sil)}" fill="none" stroke="#e03c31" stroke-width="0.5"/>'
        "</svg>"
    )


def _check(tm: trimesh.Trimesh, expect_h: float) -> dict:
    return dict(watertight=bool(tm.is_watertight), winding_consistent=bool(tm.is_winding_consistent),
                outward_normals=bool(tm.is_volume and tm.volume > 0), single_body=bool(tm.body_count == 1),
                height_ok=bool(abs(tm.extents[2] - expect_h) < 1e-3),
                size_mm=[round(float(v), 2) for v in tm.extents], triangles=int(len(tm.faces)))


def make_cutter(p: Prepared, cfg: CutterCfg) -> dict:
    sil, plate, lines, img_box = extract_2d(p, cfg)
    if lines.is_empty or lines.area < 20:
        from .imageprep import UnsuitableImage
        raise UnsuitableImage("We couldn't find enough face details in this artwork. "
                              "Try a drawing with clearer outlines.")
    svg = preview_svg(sil, plate, lines, p.rgb, img_box)
    cutter = to_trimesh(build_cutter(mirror(sil), cfg))
    stamp = to_trimesh(build_stamp(mirror(plate), mirror(lines), cfg))
    stamp_h = (cfg.handle_h if cfg.handle else 0) + cfg.plate_t + cfg.emboss_h
    checks = {"cutter": _check(cutter, cfg.cut_h), "stamp": _check(stamp, stamp_h)}
    ok = all(v for part in checks.values() for k, v in part.items() if isinstance(v, bool))
    w, h = sil.bounds[2] - sil.bounds[0], sil.bounds[3] - sil.bounds[1]
    return dict(
        svg=svg,
        cutter_stl=cutter.export(file_type="stl"),
        stamp_stl=stamp.export(file_type="stl"),
        checks=checks, all_ok=ok,
        stats=dict(shape_mm=[round(w, 1), round(h, 1)], clearance_mm=cfg.clearance,
                   line_width_mm=cfg.line_w, handle=cfg.handle,
                   line_parts=len(polys(lines))),
    )
