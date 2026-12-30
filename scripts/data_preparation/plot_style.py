"""IEEE two-column-friendly matplotlib style for the movie-ratings paper.

Usage
-----
    from plot_style import apply_ieee_style, save_ieee_fig, IEEE_SINGLE_COL, OKABE_ITO
    apply_ieee_style()
    fig, ax = plt.subplots(figsize=IEEE_SINGLE_COL)
    ...
    save_ieee_fig(fig, r"05_paper_assets/figures/rq05_dispersion")
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple, Union

import matplotlib as mpl
import matplotlib.pyplot as plt

# IEEE column widths (inches): single column 3.5 in; double column 7.16 in.
IEEE_SINGLE_COL = (3.5, 2.6)
IEEE_DOUBLE_COL = (7.16, 3.2)

# Colorblind-safe Okabe-Ito palette.
OKABE_ITO = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "bluish_green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "reddish_purple": "#CC79A7",
    "grey": "#999999",
}

# Ordered color cycle for multi-series plots.
OKABE_ITO_CYCLE = [
    OKABE_ITO["blue"],
    OKABE_ITO["orange"],
    OKABE_ITO["bluish_green"],
    OKABE_ITO["vermillion"],
    OKABE_ITO["sky_blue"],
    OKABE_ITO["reddish_purple"],
    OKABE_ITO["yellow"],
    OKABE_ITO["black"],
]


def apply_ieee_style() -> None:
    """Apply clean IEEE-friendly typography, thin spines, and subtle grid."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8.0,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "legend.title_fontsize": 8.0,
        "axes.linewidth": 0.55,
        "axes.edgecolor": "#333333",
        "axes.labelcolor": "#222222",
        "text.color": "#222222",
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "both",
        "grid.color": "#CCCCCC",
        "grid.linestyle": "-",
        "grid.linewidth": 0.35,
        "grid.alpha": 0.35,
        "axes.axisbelow": True,
        "lines.linewidth": 1.15,
        "lines.markersize": 3.2,
        "patch.linewidth": 0.5,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.prop_cycle": mpl.cycler(color=OKABE_ITO_CYCLE),
        "mathtext.fontset": "dejavusans",
    })


def save_ieee_fig(fig: mpl.figure.Figure, path_without_ext: Union[str, Path]) -> Tuple[Path, Path]:
    """Save a vector PDF and a 300-DPI PNG preview with bbox_inches='tight'.

    Parameters
    ----------
    fig : matplotlib Figure
    path_without_ext : str or Path
        Output path without extension. Parent directories are created.
    Returns
    -------
    (pdf_path, png_path)
    """
    base = Path(path_without_ext)
    base.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = base.parent / (base.name + ".pdf")
    png_path = base.parent / (base.name + ".png")
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
    return pdf_path, png_path


if __name__ == "__main__":
    apply_ieee_style()
    fig, ax = plt.subplots(figsize=IEEE_SINGLE_COL)
    ax.plot([0, 1, 2], [0, 1, 4], color=OKABE_ITO["blue"], marker="o")
    ax.set_xlabel("Example x")
    ax.set_ylabel("Example y")
    ax.set_title("IEEE style smoke test")
    print("plot_style import/style smoke test OK; no figure saved from __main__.")
    plt.close(fig)
