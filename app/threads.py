"""Embroidery thread palettes (stranded cotton)."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from skimage.color import rgb2lab

DATA = Path(__file__).parent / "data"


@dataclass(frozen=True)
class Thread:
    brand: str
    code: str
    name: str
    hex: str

    @property
    def rgb(self) -> tuple[int, int, int]:
        h = self.hex.lstrip("#")
        return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _hex(h: str) -> str:
    h = h.strip().lstrip("#").upper()
    return "#" + h


@lru_cache
def palettes() -> dict[str, list[Thread]]:
    dmc, anchor = [], {}
    with open(DATA / "dmc_anchor_chartastitch.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            dmc.append(Thread("DMC", r["dmc_code"].strip(), r["dmc_name"].strip(), _hex(r["dmc_hex"])))
            code = r["anchor_code"].strip()
            if code and code not in anchor:
                anchor[code] = Thread("Anchor", code, "", _hex(r["anchor_hex"]))
    return {"DMC": dmc, "Anchor": sorted(anchor.values(), key=lambda t: t.code)}


BRAND_INFO = {
    "DMC": "DMC Mouliné Spécial (stranded cotton)",
    "Anchor": "Anchor Stranded Cotton — nearest matches to DMC shades",
}


@lru_cache
def palette_lab(brand: str) -> tuple[list[Thread], np.ndarray]:
    threads = palettes()[brand]
    rgb = np.array([t.rgb for t in threads], np.float64)[None] / 255
    return threads, rgb2lab(rgb)[0]
