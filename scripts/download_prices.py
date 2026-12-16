"""Download (or confirm cached) IT-North day-ahead prices, one request per year.

Requests are spaced by ``min_interval_s`` (Energy-Charts allows 2 per minute for
``/price``) and each response's licence is checked before it is used.
"""

from __future__ import annotations

from solarhedge import prices
from solarhedge.config import load_config
from solarhedge.data import price_response


def main() -> None:
    cfg = load_config()
    ec = cfg["energy_charts"]
    for year in range(ec["start_year"], ec["end_year"] + 1):
        data = price_response(year, cfg)
        prices.check_licence(data)
        print(
            f"{year} {data['resolution']} {data['available_from']} .. "
            f"{data['available_until']} n={len(data['data'])}"
        )


if __name__ == "__main__":
    main()
