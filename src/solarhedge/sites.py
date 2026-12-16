"""Site distances and the regional-index variants used in the sensitivities (M7)."""

from __future__ import annotations

from typing import Any

import numpy as np

EARTH_RADIUS_KM = 6371.0
MAIN_INDEX = "six_sites"


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km between two points given in decimal degrees."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return float(2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a)))


def distances_to_plant(cfg: dict[str, Any]) -> dict[str, float]:
    """Distance (km) from the plant to each index site."""
    plant = cfg["plant"]
    return {
        s["name"]: round(haversine_km(plant["lat"], plant["lon"], s["lat"], s["lon"]), 1)
        for s in cfg["index_sites"]
    }


def index_variants(cfg: dict[str, Any], nearest_k: list[int]) -> dict[str, list[str]]:
    """Site lists for each index variant.

    ``six_sites`` is the main index (all index sites, plant excluded); ``with_plant``
    adds the plant's own site; ``nearest_<k>`` uses the k index sites nearest to the
    plant.
    """
    names = [s["name"] for s in cfg["index_sites"]]
    dist = distances_to_plant(cfg)
    by_distance = sorted(names, key=dist.get)
    variants = {f"nearest_{k}": by_distance[:k] for k in sorted(nearest_k)}
    variants[MAIN_INDEX] = names
    variants["with_plant"] = names + [cfg["plant"]["name"]]
    return variants
