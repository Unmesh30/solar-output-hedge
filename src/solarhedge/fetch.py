"""Cached, throttled HTTP downloads for public data APIs."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import requests

USER_AGENT = "solarhedge-research/0.1 (non-commercial academic project)"

# Time of the last request per host, so consecutive calls respect the provider's
# published rate limit.
_last_request: dict[str, float] = {}


def cache_path(cache_dir: Path, url: str, params: dict[str, Any]) -> Path:
    """Return a deterministic cache file name for a URL and its query parameters."""
    key = url + "?" + "&".join(f"{k}={params[k]}" for k in sorted(params))
    digest = hashlib.sha256(key.encode()).hexdigest()[:16]
    stem = url.rstrip("/").split("/")[-1] or "root"
    return cache_dir / f"{stem}_{digest}.json"


def get_json(
    url: str,
    params: dict[str, Any],
    cache_dir: Path,
    min_interval_s: float = 31.0,
    max_retries: int = 3,
    timeout_s: float = 120.0,
) -> tuple[Any, Path, bool]:
    """Fetch JSON with an on-disk cache, a minimum gap between requests and 429 handling.

    Returns ``(data, cache_file, from_cache)``. A cached response is returned without
    any network call. Otherwise the call waits until ``min_interval_s`` has passed since
    the previous request to the same host, and on HTTP 429 sleeps for the server's
    ``Retry-After`` value before retrying.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_path(cache_dir, url, params)
    if path.exists():
        return json.loads(path.read_text()), path, True

    host = requests.utils.urlparse(url).netloc
    for _ in range(max_retries):
        wait = _last_request.get(host, 0.0) + min_interval_s - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_request[host] = time.monotonic()
        resp = requests.get(
            url, params=params, timeout=timeout_s, headers={"User-Agent": USER_AGENT}
        )
        if resp.status_code == 429:
            time.sleep(float(resp.headers.get("Retry-After", 60)))
            continue
        resp.raise_for_status()
        data = resp.json()
        path.write_text(json.dumps(data))
        return data, path, False
    raise RuntimeError(f"Rate limited after {max_retries} attempts: {url} {params}")
