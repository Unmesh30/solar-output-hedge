"""Energy-Charts ``/v2/price`` parsing, licence checks and hourly aggregation."""

from __future__ import annotations

from typing import Any

import pandas as pd

# The project publishes statistics derived from prices, so every response must
# carry an open licence. Energy-Charts marks other zones "private and internal use".
REQUIRED_LICENCE = "CC BY 4.0"


def price_params(bzn: str, start: str, end: str) -> dict[str, str]:
    """Return query parameters for one request (``start``/``end`` are local days)."""
    return {"bzn": bzn, "start": start, "end": end}


def check_licence(data: dict[str, Any]) -> str:
    """Return the response's licence string, or raise if it is not CC BY 4.0."""
    licence = str(data.get("license", ""))
    if REQUIRED_LICENCE not in licence:
        raise ValueError(f"Price data licence is not {REQUIRED_LICENCE}: {licence!r}")
    return licence


def parse_prices(data: dict[str, Any]) -> pd.Series:
    """Parse day-ahead prices (EUR/MWh) into a series indexed by UTC interval start.

    Time stamps carry their UTC offset (for example ``+02:00`` in summer), so
    converting them to UTC removes the daylight-saving ambiguity of local time.
    """
    if data.get("unit") != "EUR / MWh":
        raise ValueError(f"Unexpected price unit: {data.get('unit')!r}")
    records = data["data"]
    stamps = pd.to_datetime([r["timestamp"] for r in records], utc=True)
    values = [r["values"].get("day_ahead_price") for r in records]
    s = pd.Series(values, index=pd.DatetimeIndex(stamps, name="time_utc"), dtype="float64")
    return s.rename("price_eur_mwh")


def to_hourly(prices: pd.Series) -> pd.Series:
    """Average sub-hourly prices to hourly means; hourly input is returned unchanged.

    An hour with fewer than its full set of quarter-hour prices is still averaged
    over the values present; gaps are reported by the quality checks.
    """
    return prices.groupby(prices.index.floor("h")).mean().rename(prices.name)
