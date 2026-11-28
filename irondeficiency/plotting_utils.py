"""
Plotting Utilities
==================

Shared utilities for matplotlib/seaborn plotting across the project.

These helpers are engine-aware: they produce labels that render correctly
whether ``text.usetex`` is True (Mode B, LaTeX) or False (Mode A, the default
editable-text workflow). In Mode A, special symbols are routed through
matplotlib's mathtext ($...$), which renders reliably via the mathtext fontset
configured in ``paper_style.apply_paper_style`` regardless of body-font glyph
coverage.
"""

import matplotlib


# =============================================================================
# LATEX PREAMBLE CONFIGURATION
# =============================================================================

LATEX_PREAMBLE = r"""
\usepackage{siunitx}
\sisetup{per-mode=symbol}
\sisetup{range-phrase=--, range-units=single}
\sisetup{group-minimum-digits=4, group-separator={,}}
\sisetup{separate-uncertainty=true}
\sisetup{detect-all}
\DeclareSIUnit\litre{L}
"""


def setup_latex_preamble():
    """
    Configure matplotlib's LaTeX preamble with siunitx and other packages.

    Call this after setting plt.style.use() but before creating figures.
    Only has effect if text.usetex is True (i.e. Mode B). In the default
    Mode A (no-latex) this is a no-op, since units come from the plain-text
    fallbacks in :data:`SI_UNITS`.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> plt.style.use(["science", "nature"])
    >>> setup_latex_preamble()
    """
    if matplotlib.rcParams.get("text.usetex", False):
        # Get existing preamble and append our settings
        existing = matplotlib.rcParams.get("text.latex.preamble", "")
        if r"\usepackage{siunitx}" not in existing:
            matplotlib.rcParams["text.latex.preamble"] = existing + LATEX_PREAMBLE


def latex_safe(text):
    """
    Convert a label so its special symbols render correctly in the active
    matplotlib text engine.

    The math snippets produced (``$\\leq$``, ``$\\log_{10}$`` etc.) are valid
    in *both* engines, so the same label looks consistent regardless of mode:

    - **usetex True (Mode B)**: symbols become LaTeX math, and the literal
      characters ``% & # _`` are escaped for LaTeX.
    - **usetex False (Mode A)**: symbols are routed through mathtext so they
      render via the mathtext fontset even where the body font (Arial) lacks
      the glyph. No LaTeX escaping is applied, because matplotlib's normal text
      renderer already treats ``% & # _`` literally — escaping them here would
      show a stray backslash.

    Parameters
    ----------
    text : str
        The text to convert.

    Returns
    -------
    str
        Label string with symbols in math markup; LaTeX-escaped only when
        usetex is enabled.

    Examples
    --------
    >>> latex_safe('<1.0')        # same in both modes
    '$<$1.0'
    >>> latex_safe('≥30')
    '$\\geq$30'
    """
    usetex = matplotlib.rcParams.get("text.usetex", False)
    result = str(text)

    # Compound patterns first — most specific (longest) match must come first,
    # otherwise the shorter 'log₁₀' fires and 'log₁₀(' can never match.
    compound_replacements = [
        ("log₁₀(", r"$\log_{10}($"),   # log with opening paren
        ("log₁₀", r"$\log_{10}$"),
        ("log₂", r"$\log_{2}$"),
    ]
    for old, new in compound_replacements:
        result = result.replace(old, new)

    # Unicode symbols -> math markup (valid in mathtext and LaTeX alike)
    math_replacements = [
        ("≤", r"$\leq$"),
        ("≥", r"$\geq$"),
        ("±", r"$\pm$"),
        ("×", r"$\times$"),
        ("÷", r"$\div$"),
        ("°", r"$^\circ$"),
        ("µ", r"$\mu$"),
        ("α", r"$\alpha$"),
        ("β", r"$\beta$"),
        ("γ", r"$\gamma$"),
        ("δ", r"$\delta$"),
        ("λ", r"$\lambda$"),
        ("σ", r"$\sigma$"),
        ("ρ", r"$\rho$"),
        ("²", r"$^2$"),
        ("³", r"$^3$"),
        ("₂", r"$_2$"),
        ("₁₀", r"$_{10}$"),
    ]
    for old, new in math_replacements:
        result = result.replace(old, new)

    # Comparison operators: wrap in math mode, but only when they sit OUTSIDE
    # an existing $...$ span (odd-indexed split parts are already math).
    for char, replacement in [("<", r"$<$"), (">", r"$>$")]:
        if char in result:
            parts = result.split("$")
            for i, part in enumerate(parts):
                if i % 2 == 0 and char in part:
                    parts[i] = part.replace(char, replacement)
            result = "$".join(parts)

    # LaTeX-only text escaping. Skipped in Mode A: matplotlib's normal text
    # renders %, &, # literally, and '_' is only special inside math mode.
    if usetex:
        for old, new in [("%", r"\%"), ("&", r"\&"), ("#", r"\#")]:
            result = result.replace(old, new)

        # Underscores outside math mode need escaping for LaTeX
        if "_" in result:
            parts = result.split("$")
            for i, part in enumerate(parts):
                if i % 2 == 0 and "_" in part:
                    parts[i] = part.replace("_", r"\_")
            result = "$".join(parts)

    return result


def apply_latex_safe_to_labels(ax, which="both"):
    """
    Apply latex_safe conversion to existing tick labels on an axis.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes object to modify.
    which : str, optional
        Which axis to modify: 'x', 'y', or 'both'. Default is 'both'.
    """
    if which in ("x", "both"):
        labels = [latex_safe(label.get_text()) for label in ax.get_xticklabels()]
        ax.set_xticklabels(labels)

    if which in ("y", "both"):
        labels = [latex_safe(label.get_text()) for label in ax.get_yticklabels()]
        ax.set_yticklabels(labels)


# =============================================================================
# SI UNITS
# =============================================================================

# Common SI unit strings (LaTeX siunitx format and plain-text fallback).
# In Mode A the plain-text form is used: µ, ², etc. are within Arial's glyph
# coverage, so they need no math markup.
SI_UNITS = {
    "ug/L": (r"\si{\micro\gram\per\litre}", "µg/L"),
    "mg/L": (r"\si{\milli\gram\per\litre}", "mg/L"),
    "g/L": (r"\si{\gram\per\litre}", "g/L"),
    "g/dL": (r"\si{\gram\per\deci\litre}", "g/dL"),
    "ng/mL": (r"\si{\nano\gram\per\milli\litre}", "ng/mL"),
    "pg": (r"\si{\pico\gram}", "pg"),
    "fL": (r"\si{\femto\litre}", "fL"),
    "kg/m2": (r"\si{\kilo\gram\per\metre\squared}", "kg/m²"),
    "mmol/L": (r"\si{\milli\mol\per\litre}", "mmol/L"),
    "umol/L": (r"\si{\micro\mol\per\litre}", "µmol/L"),
    "years": (r"\si{\year}", "years"),
    "percent": (r"\si{\percent}", "%"),
}


def si_unit(unit_key):
    """
    Get properly formatted SI unit string based on current LaTeX setting.

    Parameters
    ----------
    unit_key : str
        Key for the unit (e.g., 'ug/L', 'g/dL', 'fL').
        See SI_UNITS dictionary for available units.

    Returns
    -------
    str
        LaTeX siunitx command if usetex is True, otherwise plain text.

    Examples
    --------
    >>> matplotlib.rcParams['text.usetex'] = True
    >>> si_unit('ug/L')
    '\\si{\\micro\\gram\\per\\litre}'
    >>> matplotlib.rcParams['text.usetex'] = False
    >>> si_unit('ug/L')
    'µg/L'
    """
    if unit_key not in SI_UNITS:
        return unit_key

    latex_form, plain_form = SI_UNITS[unit_key]

    if matplotlib.rcParams.get("text.usetex", False):
        return latex_form
    else:
        return plain_form


def format_with_unit(value_text, unit_key, in_parentheses=True):
    """
    Format a value/label with its SI unit.

    Parameters
    ----------
    value_text : str
        The value or label text (e.g., 'Ferritin', 'log₁₀ Ferritin').
    unit_key : str
        Key for the unit (e.g., 'ug/L').
    in_parentheses : bool, optional
        Whether to wrap the unit in parentheses. Default True.

    Returns
    -------
    str
        Formatted string with unit.

    Examples
    --------
    >>> format_with_unit('Ferritin', 'ug/L')
    'Ferritin (µg/L)'
    """
    unit = si_unit(unit_key)
    value_text = latex_safe(value_text)

    if in_parentheses:
        return f"{value_text} ({unit})"
    else:
        return f"{value_text} {unit}"