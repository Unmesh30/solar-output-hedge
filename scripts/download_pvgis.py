"""Download (or confirm cached) PVGIS hourly series for the plant and all index sites."""

from __future__ import annotations

from solarhedge.config import load_config
from solarhedge.data import all_sites, site_response


def main() -> None:
    cfg = load_config()
    for site in all_sites(cfg):
        data = site_response(site, cfg)
        meteo = data["inputs"]["meteo_data"]
        print(
            f"{site['name']:<8} {meteo['radiation_db']} {meteo['year_min']}-{meteo['year_max']} "
            f"{len(data['outputs']['hourly'])} hours"
        )


if __name__ == "__main__":
    main()
