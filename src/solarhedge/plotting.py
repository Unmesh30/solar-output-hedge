"""Shared figure style: slide-readable sizes, neutral text, a source caption line."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Categorical colours in fixed order (blue, orange, aqua); text stays neutral.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
TEXT = "#0b0b0b"
TEXT_MUTED = "#52514e"
GRID = "#d9d8d4"
BAND = "#c9daf2"

PVGIS_SOURCE = "Data: PVGIS-SARAH3, © European Union, Joint Research Centre; own calculations."
MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def apply_style() -> None:
    """Set matplotlib defaults used by every figure."""
    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.titlesize": 14,
            "axes.labelsize": 12,
            "axes.edgecolor": TEXT_MUTED,
            "axes.labelcolor": TEXT,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "legend.frameon": False,
            "lines.linewidth": 2.0,
            "figure.dpi": 100,
        }
    )


def save(fig: plt.Figure, path: Path, caption: str) -> None:
    """Add the caption line under the axes and save as PNG."""
    fig.text(0.01, 0.01, caption, fontsize=9, color=TEXT_MUTED, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
