# CharCraft

Turn character artwork into:

- **Cookie cutter** — a 3D-printable outline cutter plus a face stamp that fits inside it (two watertight STL files, food-safe PLA, no supports needed).
- **Cross-stitch pattern** — a simplified pattern in real thread colours (DMC, Anchor) with a printable PDF chart and colour key.

## Run locally

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/uvicorn app.main:app --reload --port 8765
```

Open http://localhost:8765.

## Deploy (Render, free)

The repo has a `render.yaml` blueprint. In Render: **New → Blueprint → pick this repo → Apply**.
Free instances sleep after 15 minutes without traffic; the first request afterwards takes about a minute.

## How it works

- `app/imageprep.py` — loading, background removal (transparent or plain backgrounds), one-character and line-art checks.
- `app/cutter.py` — silhouette + line extraction, neck cut, mirroring, cutter/stamp meshes (shapely + manifold3d).
- `app/stitch.py` — edge-preserving simplification, automatic colour count, thread matching (CIEDE2000), PDF chart.
- `app/threads.py` — thread palettes. Data sources and licenses: `app/data/README.md`.
- `static/` — the web page (vanilla JS + three.js).
