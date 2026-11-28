"""
Paper Style Configuration
=========================

Reusable matplotlib style settings for Nature-quality figures.
Codifies the rcParams from ``joseph_paper/composite-figure-workflow.md``
so every plotting script can call :func:`apply_paper_style` instead of
duplicating boilerplate.

This configuration targets the **editable-text** workflow ("Mode A"): figures
are exported as SVG with text kept as ``<text>`` elements so they can be
edited, re-typed, and homogenised in Inkscape (e.g. with the Scientific
Inkscape extensions). This requires ``text.usetex`` to be **False**, which the
``no-latex`` scienceplots sheet enforces (see :func:`apply_paper_style`).

If you ever need pixel-perfect typographic parity with a LaTeX manuscript
instead ("Mode B"), drop ``no-latex`` from the style list and add a sans-serif
font package to the LaTeX preamble in ``plotting_utils.setup_latex_preamble`` --
but note that usetex output renders text as vector paths, which are no longer
editable in Inkscape.

Usage
-----
>>> from irondeficiency.paper_style import apply_paper_style, get_figsize
>>> apply_paper_style()
>>> fig, ax = plt.subplots(figsize=get_figsize(0.5, 0.5, "double"))
"""

import matplotlib.pyplot as plt
from cycler import cycler

from irondeficiency.plotting_utils import setup_latex_preamble

# =============================================================================
# CONSTANTS
# =============================================================================

# Wong (2011) colour-blind-safe palette — Nature recommended
WONG_COLORS = [
    "#0072B2",  # blue
    "#E69F00",  # orange
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#D55E00",  # vermillion
    "#56B4E9",  # sky blue
    "#F0E442",  # yellow
]

# Marker shapes for double-encoding (alongside colour)
MARKERS = ["o", "s", "^", "v", "D"]

# Line styles for double-encoding
LINESTYLES = ["-", "--", "-.", ":", (0, (3, 1, 1, 1))]

# Named font sizes (pt) — Nature spec: 5-7 pt body, 8 pt bold panel labels
FONT_SM = 5       # small: annotations, sample-size labels
FONT_MD = 6       # medium: secondary annotations
FONT_LG = 7       # large: axis labels, tick labels, legends (Nature body text)
FONT_TITLE = 8    # titles: subplot titles, panel labels

# Nature dimension limits (mm)
SINGLE_COL_MM = 89
DOUBLE_COL_MM = 183
MAX_HEIGHT_MM = 170

# Derived inch equivalents
MM_PER_INCH = 25.4
SINGLE_COL_INCHES = SINGLE_COL_MM / MM_PER_INCH
DOUBLE_COL_INCHES = DOUBLE_COL_MM / MM_PER_INCH
MAX_HEIGHT_INCHES = MAX_HEIGHT_MM / MM_PER_INCH

# Shared colour scale for the equalised-odds heatmaps, so that the INTERVAL
# (ID / NAID) and external-validation (Cluster A / Cluster B) panels are read
# against one another rather than each against its own range. The stages run as
# separate DVC invocations and cannot see each other's outputs, so the limits
# are pinned here rather than computed; they span the pooled observed range of
# ``equalized_odds_diff`` across all four heatmaps (0.016-0.623 at the time of
# writing), rounded outward. ``check_heatmap_scale`` warns if new data escapes
# them.
FAIRNESS_HEATMAP_VMIN = 0.0
FAIRNESS_HEATMAP_VMAX = 0.65
FAIRNESS_HEATMAP_CMAP = "coolwarm"


# =============================================================================
# PUBLIC API
# =============================================================================


def get_figsize(width_frac=1.0, height_frac=1.0, columns="single"):
    """Return ``(width_inches, height_inches)`` sized as a fraction of Nature
    column dimensions.

    Parameters
    ----------
    width_frac : float
        Fraction of the chosen column width (e.g. 0.25 = quarter-width panel).
    height_frac : float
        Fraction of Nature's max height 170 mm (1.0 = full height).
    columns : {"single", "double"}
        Which column width to use: single (89 mm) or double (183 mm).

    Returns
    -------
    tuple[float, float]
        ``(width_inches, height_inches)``

    Notes
    -----
    Because :func:`apply_paper_style` enables constrained layout (rather than
    ``bbox_inches="tight"``), the saved SVG canvas equals exactly this figsize.
    That determinism is what lets these dimensions survive into Inkscape and
    gives the Scientific Inkscape Scaler clean numbers to work with.

    Examples
    --------
    >>> get_figsize()                          # single-column, full height
    (3.503937007874016, 6.692913385826772)
    >>> get_figsize(0.25, 1.0, "double")       # 25% double-col, full height
    (1.8011811023622048, 6.692913385826772)
    """
    if columns == "double":
        base_width = DOUBLE_COL_INCHES
    else:
        base_width = SINGLE_COL_INCHES

    return (base_width * width_frac, MAX_HEIGHT_INCHES * height_frac)


def check_heatmap_scale(values, label):
    """Warn if equalised-odds values fall outside the shared heatmap scale.

    The scale is pinned as a constant so that heatmaps rendered by separate DVC
    stages remain comparable; that pinning silently clips if a re-run produces
    larger disparities, so callers pass their values through here first.

    Parameters
    ----------
    values : array-like
        The ``equalized_odds_diff`` values about to be plotted. NaNs are ignored.
    label : str
        Name of the calling figure, used in the warning message.
    """
    import warnings

    import numpy as np

    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return

    lo, hi = float(finite.min()), float(finite.max())
    if lo < FAIRNESS_HEATMAP_VMIN or hi > FAIRNESS_HEATMAP_VMAX:
        warnings.warn(
            f"{label}: equalised-odds values span [{lo:.3f}, {hi:.3f}], outside "
            f"the shared heatmap scale [{FAIRNESS_HEATMAP_VMIN}, "
            f"{FAIRNESS_HEATMAP_VMAX}]; colours will be clipped. Widen "
            "FAIRNESS_HEATMAP_VMIN/VMAX in paper_style.py and re-run every "
            "fairness heatmap stage so they stay on one scale.",
            stacklevel=2,
        )


def apply_paper_style():
    """Apply Nature-quality matplotlib style settings (Mode A: editable text).

    1. Loads the ``science`` + ``nature`` style sheets, then ``no-latex`` to
       disable usetex (the ``science`` sheet enables it by default).
    2. Applies all rcParams from the composite-figure workflow guide.
    3. Sets the Wong colour cycle.
    4. Calls :func:`setup_latex_preamble` (a no-op while usetex is False; kept
       so a Mode B switch needs only the style list changed).

    Ordering note: ``plt.rcParams.update`` runs *after* ``plt.style.use`` so the
    font and layout settings below override the scienceplots sheets. In
    particular this restores the Arial sans-serif family, which the ``no-latex``
    sheet would otherwise reset to DejaVu Serif.
    """
    import scienceplots  # noqa: F401 — registers style sheets

    # "no-latex" MUST come last so it overrides the usetex=True set by
    # "science". This is the single switch that distinguishes Mode A
    # (editable text) from Mode B (LaTeX paths).
    plt.style.use(["science", "nature", "no-latex"])

    plt.rcParams.update({
        # --- Text output: keep text EDITABLE in SVG/PDF (Mode A) ---
        # svg.fonttype "none" emits text as <text> rather than vector paths,
        # so Inkscape can re-flow, re-type, and homogenise it. This only
        # takes effect with text.usetex False, which "no-latex" guarantees.
        "svg.fonttype": "none",
        "pdf.fonttype": 42,   # embed TrueType (editable) if exporting PDF
        "ps.fonttype": 42,
        # --- Maths rendering without LaTeX ---
        # mathtext handles $...$ in no-latex mode. The dejavusans fontset
        # provides full symbol coverage (<=, >=, Greek, etc.) so labels render
        # even where Arial lacks the glyph; "regular" keeps ordinary
        # characters/numerals in the body font (Arial) for visual consistency.
        "mathtext.fontset": "dejavusans",
        "mathtext.default": "regular",
        "axes.formatter.use_mathtext": True,
        # --- Resolution (only affects rasterised layers, e.g. imshow / dense
        #     scatter exported with rasterized=True) ---
        "savefig.dpi": 600,
        "figure.dpi": 150,
        # --- Layout: deterministic canvas for multi-panel assembly ---
        # constrained_layout adjusts spacing WITHIN a fixed figure size, so the
        # saved SVG canvas stays exactly equal to figsize. This replaces
        # savefig.bbox="tight", which trimmed the canvas to content and broke
        # the get_figsize() determinism needed for precise Inkscape placement.
        "figure.constrained_layout.use": True,
        # Fonts
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": FONT_LG,
        "axes.labelsize": FONT_LG,
        "axes.titlesize": FONT_TITLE,
        "xtick.labelsize": FONT_LG,
        "ytick.labelsize": FONT_LG,
        # Axes and ticks
        "axes.linewidth": 0.5,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.top": True,
        "ytick.right": True,
        # No grid
        "axes.grid": False,
        # Lines
        "lines.linewidth": 1.0,
        "lines.markersize": 3,
        # Legend
        "legend.frameon": False,
        "legend.fontsize": FONT_LG,
    })

    # Wong colour cycle
    plt.rcParams["axes.prop_cycle"] = cycler(color=WONG_COLORS)

    # LaTeX preamble (siunitx etc.) — inactive in Mode A because usetex is
    # False; retained so switching to Mode B needs only the style list edited.
    setup_latex_preamble()