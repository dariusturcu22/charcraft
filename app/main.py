"""CharCraft web API + static frontend."""
from __future__ import annotations

import base64
import gc
import logging
import threading
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from .cutter import CutterCfg, make_cutter
from .imageprep import UnsuitableImage, check_line_art, load_image, prepare_character
from .stitch import make_pattern
from .threads import BRAND_INFO, palettes

log = logging.getLogger("charcraft")
logging.basicConfig(level=logging.INFO)

MAX_UPLOAD = 15 * 1024 * 1024
STATIC = Path(__file__).resolve().parent.parent / "static"

app = FastAPI(title="CharCraft", docs_url=None, redoc_url=None)
_busy = threading.Semaphore(1)          # one job at a time keeps memory low on the free tier


def _b64(b: bytes) -> str:
    return base64.b64encode(b).decode()


async def _read(file: UploadFile) -> bytes:
    data = await file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise UnsuitableImage("That file is too big. Please keep uploads under 15 MB.")
    if not data:
        raise UnsuitableImage("The uploaded file is empty.")
    return data


def _run(fn):
    if not _busy.acquire(timeout=90):
        raise HTTPException(503, "The server is busy with another image. Please try again in a moment.")
    try:
        return fn()
    finally:
        _busy.release()
        gc.collect()


@app.exception_handler(UnsuitableImage)
async def _unsuitable(_, exc: UnsuitableImage):
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/brands")
def brands():
    p = palettes()
    return [{"id": b, "label": BRAND_INFO[b], "colors": len(p[b])} for b in BRAND_INFO]


@app.post("/api/cutter")
async def cutter(file: UploadFile = File(...), size_mm: float = Form(85.0), handle: bool = Form(False)):
    data = await _read(file)
    size_mm = float(min(max(size_mm, 40.0), 160.0))

    def job():
        t = time.time()
        rgb, alpha = load_image(data)
        prep = prepare_character(rgb, alpha)
        metrics = check_line_art(prep)
        res = make_cutter(prep, CutterCfg(target_mm=size_mm, handle=handle))
        log.info("cutter ok in %.1fs %s", time.time() - t, metrics)
        return {
            "svg": res["svg"],
            "cutter_stl": _b64(res["cutter_stl"]),
            "stamp_stl": _b64(res["stamp_stl"]),
            "checks": res["checks"], "all_ok": res["all_ok"],
            "stats": {**res["stats"], "background": prep.bg_source, **metrics},
        }

    return await run_in_threadpool(_run, job)


@app.post("/api/stitch")
async def stitch(file: UploadFile = File(...), width: int = Form(100), keep_background: bool = Form(True),
                 brands: str = Form("DMC"), primary: str = Form("DMC"), detail: int = Form(5)):
    data = await _read(file)
    brand_list = [b.strip() for b in brands.split(",") if b.strip()]

    def job():
        t = time.time()
        rgb, alpha = load_image(data)
        res = make_pattern(rgb, alpha, width=width, keep_background=keep_background,
                           brands=brand_list, primary=primary, detail=detail)
        log.info("stitch ok in %.1fs %sx%s %s colours", time.time() - t,
                 res["stats"]["width"], res["stats"]["height"], res["stats"]["colors"])
        return {"preview_png": _b64(res["preview_png"]), "pdf": _b64(res["pdf"]),
                "legend": res["legend"], "stats": res["stats"]}

    return await run_in_threadpool(_run, job)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/", StaticFiles(directory=STATIC), name="static")
