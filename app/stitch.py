"""Image -> simplified cross-stitch pattern (thread palette, preview PNG, printable PDF chart)."""
from __future__ import annotations

import io
import math

import cv2
import numpy as np
from PIL import Image
from skimage.color import deltaE_ciede2000, rgb2lab

from .imageprep import UnsuitableImage, foreground_mask, line_art_mask
from .threads import BRAND_INFO, Thread, palette_lab

SYMBOLS = "123456789ABCDEFGHJKLMNPRSTUVWXYZ#%&@+=?<>*$abdeghkmnqrty"
K_STEPS = [3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 21, 24, 28, 32]
STITCHES_PER_SKEIN = 1800       # rough: 14-count Aida, 2 strands, 8 m skein
FABRIC_COUNTS = [11, 14, 16, 18]


def _isolated_cleanup(lbl: np.ndarray, passes: int = 2) -> np.ndarray:
    """Replace single stitches that touch no neighbour of the same colour (\"confetti\")."""
    H, W = lbl.shape
    for _ in range(passes):
        p = np.pad(lbl, 1, constant_values=-1)
        nb = np.stack([p[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
                       for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx], -1)
        iso = (lbl >= 0) & ((nb == lbl[..., None]).sum(-1) == 0)
        if not iso.any():
            break
        new = lbl.copy()
        for y, x in zip(*np.where(iso)):
            v = nb[y, x]
            v = v[v >= 0]
            if len(v):
                new[y, x] = np.bincount(v).argmax()
        lbl = new
    return lbl


def _choose_threads(centers_lab: np.ndarray, brands: list[str], primary: str) -> list[Thread]:
    out = []
    for c in centers_lab:
        best: dict[str, tuple[float, Thread]] = {}
        for b in brands:
            threads, lab = palette_lab(b)
            d = deltaE_ciede2000(np.broadcast_to(c, lab.shape), lab)
            i = int(np.argmin(d))
            best[b] = (float(d[i]), threads[i])
        choice = best.get(primary, min(best.values(), key=lambda t: t[0]))
        for b, (d, t) in best.items():
            if b != primary and d < choice[0] - 3.0:   # only switch brand for a visibly better match
                choice = (d, t)
        out.append(choice[1])
    return out


def make_pattern(rgb: np.ndarray, alpha: np.ndarray | None, width: int = 100,
                 keep_background: bool = True, brands: list[str] | None = None,
                 primary: str = "DMC", detail: int = 5) -> dict:
    brands = [b for b in (brands or ["DMC"]) if b in BRAND_INFO] or ["DMC"]
    if primary not in brands:
        primary = brands[0]
    width = int(np.clip(width, 20, 300))
    detail = int(np.clip(detail, 1, 10))

    # --- what to stitch
    if keep_background:
        mask = (alpha >= 128).astype(np.uint8) if alpha is not None else np.ones(rgb.shape[:2], np.uint8)
    else:
        try:
            mask, _ = foreground_mask(rgb, alpha)
        except UnsuitableImage as e:
            raise UnsuitableImage(f"{e} (Or switch \"Keep background\" on.)")
    ys, xs = np.where(mask)
    if len(ys) == 0:
        raise UnsuitableImage("The image looks empty.")
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    rgb, mask = rgb[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    h, w = mask.shape
    W = width
    H = max(1, round(W * h / w))
    if H > 400:
        H = 400
        W = max(1, round(H * w / h))

    # --- simplify: edge-preserving smoothing at ~6 px per stitch, then average per stitch
    cp = 6
    interp = cv2.INTER_AREA if W * cp < w else cv2.INTER_CUBIC
    work = cv2.resize(rgb, (W * cp, H * cp), interpolation=interp)
    wmask = cv2.resize(mask.astype(np.float32), (W * cp, H * cp), interpolation=cv2.INTER_AREA)
    sigma = 18 + (10 - detail) * 6
    smooth = cv2.bilateralFilter(work, 9, sigma, 7)
    cells = cv2.resize(smooth.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
    cmask = cv2.resize(wmask, (W, H), interpolation=cv2.INTER_AREA) >= 0.5

    # keep outlines: stitches covered by enough line art take the line colour
    lines = line_art_mask(work).astype(np.float32) * (wmask > 0.5)
    lfrac = cv2.resize(lines, (W, H), interpolation=cv2.INTER_AREA)
    lsum = cv2.resize(work.astype(np.float32) * lines[..., None], (W, H), interpolation=cv2.INTER_AREA)
    is_line = (lfrac >= 0.22) & cmask
    cells[is_line] = lsum[is_line] / lfrac[is_line][:, None]

    lab = rgb2lab(np.clip(cells, 0, 255) / 255)
    pts = lab[cmask].astype(np.float32)
    if len(pts) < 4:
        raise UnsuitableImage("The pattern would be too small. Increase the width.")

    # --- fewest colours that keep the picture: grow k until the mean error is small enough
    # 90th-percentile error, so small but important areas (eyes...) still get their colour
    target = 22 - (detail - 1) * (16 / 9)          # detail 1 -> 22 dE, detail 10 -> 6 dE
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    cv2.setRNGSeed(7)
    best = None
    for k in K_STEPS:
        k = min(k, len(pts))
        _, lbl, centers = cv2.kmeans(pts, k, None, crit, 2, cv2.KMEANS_PP_CENTERS)
        err = float(np.percentile(np.linalg.norm(pts - centers[lbl.ravel()], axis=1), 90))
        best = (lbl.ravel(), centers)
        if err <= target or k >= len(pts):
            break
    lbl, centers = best

    # --- snap to real threads, merge clusters that land on the same thread
    chosen = _choose_threads(centers.astype(np.float64), brands, primary)
    uniq: dict[tuple[str, str], int] = {}
    threads: list[Thread] = []
    remap = np.zeros(len(chosen), int)
    for i, t in enumerate(chosen):
        key = (t.brand, t.code)
        if key not in uniq:
            uniq[key] = len(threads)
            threads.append(t)
        remap[i] = uniq[key]
    grid = np.full((H, W), -1, int)
    grid[cmask] = remap[lbl]
    grid = _isolated_cleanup(grid)

    # --- drop rarely used threads (merge into the closest remaining one)
    tlab = rgb2lab(np.array([t.rgb for t in threads], float)[None] / 255)[0]
    total = int((grid >= 0).sum())
    while True:
        counts = np.bincount(grid[grid >= 0], minlength=len(threads))
        used = np.where(counts > 0)[0]
        rare = [i for i in used if counts[i] < max(4, 0.001 * total)]
        if not rare or len(used) <= 2:
            break
        i = min(rare, key=lambda j: counts[j])
        others = [j for j in used if j != i]
        d = deltaE_ciede2000(np.broadcast_to(tlab[i], (len(others), 3)), tlab[others])
        grid[grid == i] = others[int(np.argmin(d))]

    counts = np.bincount(grid[grid >= 0], minlength=len(threads))
    order = [i for i in np.argsort(-counts) if counts[i] > 0]
    new_index = {old: new for new, old in enumerate(order)}
    final = np.full_like(grid, -1)
    for old, new in new_index.items():
        final[grid == old] = new
    threads = [threads[i] for i in order]
    counts = [int(counts[i]) for i in order]

    legend = [dict(symbol=SYMBOLS[i % len(SYMBOLS)], brand=t.brand, code=t.code, name=t.name,
                   hex=t.hex, stitches=c, skeins=max(1, math.ceil(c / STITCHES_PER_SKEIN)))
              for i, (t, c) in enumerate(zip(threads, counts))]
    stats = dict(width=W, height=H, colors=len(threads), stitches=int(sum(counts)),
                 brands=brands, primary=primary, keep_background=keep_background, detail=detail,
                 size_cm={str(ct): [round(W / ct * 2.54, 1), round(H / ct * 2.54, 1)] for ct in FABRIC_COUNTS})
    preview = render_preview(final, legend)
    pdf = render_pdf(final, legend, stats, preview)
    buf = io.BytesIO()
    preview.save(buf, "PNG", optimize=True)
    return dict(preview_png=buf.getvalue(), pdf=pdf, legend=legend, stats=stats)


def render_preview(grid: np.ndarray, legend: list[dict]) -> Image.Image:
    H, W = grid.shape
    px = int(np.clip(1400 // max(W, H), 4, 14))
    colors = np.array([[int(l["hex"][i:i + 2], 16) for i in (1, 3, 5)] for l in legend] + [[246, 242, 232]],
                      np.uint8)
    img = colors[grid]                                      # -1 -> fabric colour (last row)
    img = np.repeat(np.repeat(img, px, 0), px, 1)
    if px >= 6:                                             # subtle stitch grid
        img[::px] = (img[::px] * 0.86).astype(np.uint8)
        img[:, ::px] = (img[:, ::px] * 0.86).astype(np.uint8)
    return Image.fromarray(img)


def _ink(hex_color: str) -> tuple[float, float, float]:
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return (0, 0, 0) if 0.299 * r + 0.587 * g + 0.114 * b > 140 else (1, 1, 1)


def render_pdf(grid: np.ndarray, legend: list[dict], stats: dict, preview: Image.Image) -> bytes:
    from reportlab.lib.colors import Color, HexColor
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas

    H, W = grid.shape
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    PW, PH = A4
    M = 12 * mm
    c.setTitle("CharCraft cross-stitch pattern")

    # ---------------- cover + legend
    def header(title):
        c.setFont("Helvetica-Bold", 16)
        c.drawString(M, PH - M - 4 * mm, title)
        c.setFont("Helvetica", 8)
        c.setFillGray(0.4)
        c.drawRightString(PW - M, PH - M - 4 * mm, "made with CharCraft")
        c.setFillGray(0)

    header("Cross-stitch pattern")
    y = PH - M - 14 * mm
    c.setFont("Helvetica", 10)
    sz = stats["size_cm"]
    lines = [f"{W} x {H} stitches  ·  {stats['colors']} colours  ·  {stats['stitches']} stitches total",
             "Finished size: " + "   ".join(f"{ct}ct Aida {sz[str(ct)][0]} x {sz[str(ct)][1]} cm"
                                            for ct in FABRIC_COUNTS),
             "Full cross stitches, 2 strands on 14ct. Skein counts are rough estimates."]
    for t in lines:
        c.drawString(M, y, t)
        y -= 5 * mm
    pw_ = PW - 2 * M
    ph_ = min(95 * mm, pw_ * preview.height / preview.width)
    iw = ph_ * preview.width / preview.height
    c.drawImage(ImageReader(preview), M + (pw_ - iw) / 2, y - ph_, iw, ph_)
    y -= ph_ + 8 * mm

    def legend_header(y):
        c.setFont("Helvetica-Bold", 9)
        for x, t in [(0, "Sym"), (14, "Thread"), (48, "Name"), (128, "Stitches"), (152, "Skeins")]:
            c.drawString(M + x * mm, y, t)
        return y - 5 * mm

    y = legend_header(y)
    for l in legend:
        if y < M + 6 * mm:
            c.showPage()
            header("Colour key (continued)")
            y = legend_header(PH - M - 14 * mm)
        c.setFillColor(HexColor(l["hex"]))
        c.rect(M, y - 1.2 * mm, 8 * mm, 4.6 * mm, stroke=1, fill=1)
        c.setFillColorRGB(*_ink(l["hex"]))
        c.setFont("Helvetica-Bold", 9)
        c.drawCentredString(M + 4 * mm, y, l["symbol"])
        c.setFillGray(0)
        c.setFont("Helvetica", 9)
        c.drawString(M + 14 * mm, y, f"{l['brand']} {l['code']}")
        c.drawString(M + 48 * mm, y, (l["name"] or "")[:44])
        c.drawRightString(M + 145 * mm, y, str(l["stitches"]))
        c.drawRightString(M + 163 * mm, y, str(l["skeins"]))
        y -= 6 * mm
    c.showPage()

    # ---------------- chart pages
    cell = 3.2 * mm
    cols, rows = 50, 75
    px_, py_ = math.ceil(W / cols), math.ceil(H / rows)
    page_no, n_pages = 0, px_ * py_
    fills = [HexColor(l["hex"]) for l in legend]
    inks = [_ink(l["hex"]) for l in legend]
    for pr in range(py_):
        for pc in range(px_):
            page_no += 1
            cx0, cy0 = pc * cols, pr * rows
            cw, ch = min(cols, W - cx0), min(rows, H - cy0)
            header(f"Chart {page_no}/{n_pages}")
            c.setFont("Helvetica", 8)
            c.drawString(M, PH - M - 9 * mm,
                         f"columns {cx0 + 1}-{cx0 + cw}, rows {cy0 + 1}-{cy0 + ch}")
            ox, top = M + 6 * mm, PH - M - 14 * mm
            c.setFont("Helvetica-Bold", 0.68 * cell)
            for r in range(ch):
                for k in range(cw):
                    v = grid[cy0 + r, cx0 + k]
                    if v < 0:
                        continue
                    x, yb = ox + k * cell, top - (r + 1) * cell
                    c.setFillColor(fills[v])
                    c.rect(x, yb, cell, cell, stroke=0, fill=1)
                    c.setFillColorRGB(*inks[v])
                    c.drawCentredString(x + cell / 2, yb + 0.27 * cell, legend[v]["symbol"])
            # grid
            for k in range(cw + 1):
                bold = (cx0 + k) % 10 == 0 or k in (0, cw)
                c.setStrokeColor(Color(0, 0, 0, alpha=0.85 if bold else 0.3))
                c.setLineWidth(0.8 if bold else 0.2)
                c.line(ox + k * cell, top, ox + k * cell, top - ch * cell)
            for r in range(ch + 1):
                bold = (cy0 + r) % 10 == 0 or r in (0, ch)
                c.setStrokeColor(Color(0, 0, 0, alpha=0.85 if bold else 0.3))
                c.setLineWidth(0.8 if bold else 0.2)
                c.line(ox, top - r * cell, ox + cw * cell, top - r * cell)
            c.setFillGray(0.25)
            c.setFont("Helvetica", 6)
            for k in range(0, cw + 1):
                if (cx0 + k) % 10 == 0:
                    c.drawCentredString(ox + k * cell, top + 1.2 * mm, str(cx0 + k))
            for r in range(0, ch + 1):
                if (cy0 + r) % 10 == 0:
                    c.drawRightString(ox - 1 * mm, top - r * cell - 0.8 * mm, str(cy0 + r))
            c.setFillGray(0)
            c.showPage()
    c.save()
    return buf.getvalue()
