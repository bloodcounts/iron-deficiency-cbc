"""Shared ordering, palette and tag parsing for the external-validation panel.

Consolidates the constants and the ``parse_model`` / ``leg_label`` helpers that
were copy-pasted into each of the four off-repo ``render_*`` scripts. Colours are
taken from the canonical :data:`irondeficiency.paper_style.WONG_COLORS` rather
than re-hardcoding hex strings, so the external-validation figures share one
palette with the rest of the paper.
"""

from __future__ import annotations

from irondeficiency.paper_style import WONG_COLORS

# Model rows (in plotting order) and the two validation sites. SITE_ORDER holds
# the site *keys*: they name the per-site input directories under
# external_validation_results/ and the rendered filenames, and they set the
# left-to-right plotting order. They are never shown to a reader -- see
# SITE_LABELS below.
MODEL_ORDER = ["EHR-CBC", "HD-CBC", "R-CBC"]
SITE_ORDER = ["Barts", "UCLH"]

# De-identified labels for the manuscript. The paper introduces each cohort by
# name once in the Methods and then refers to it as a cluster throughout, so no
# figure may carry the trust name.
SITE_LABELS = {"Barts": "Cluster A", "UCLH": "Cluster B"}

# Colour = model (shared with the main results panel's assignments); line style
# = zero-shot vs fine-tuned variant.
EXT_MODEL_COLORS = {
    "EHR-CBC": WONG_COLORS[0],  # blue     #0072B2
    "HD-CBC": WONG_COLORS[2],   # green    #009E73
    "R-CBC": WONG_COLORS[4],    # vermillion #D55E00
}
CONV_COLOR = "#000000"
TREAT_ALL_COLOR = "#999999"

VARIANT_LS = {"Zero-shot": "-", "Fine-tuned": "--"}
VARIANTS = ["Zero-shot", "Fine-tuned"]


def parse_model(tag: str) -> tuple[str, bool]:
    """Map a raw model tag to its ``(display_label, is_finetuned)``.

    Parameters
    ----------
    tag:
        A ``y_pred_proba_<tag>`` model identifier as written by
        ``package_plot_data.py`` (e.g.
        ``ferrlessthan15_..._standard_FBC_alltimepoints`` or
        ``deepcbc_ferr15_finetuned``).

    Returns
    -------
    tuple[str, bool]
        The paper display label (``"EHR-CBC"``, ``"HD-CBC"``, ``"R-CBC"``,
        ``"Conventional"``, or the raw tag if unrecognised) and whether the
        ``_finetuned`` suffix was present.
    """
    finetuned = tag.endswith("_finetuned")
    base = tag[: -len("_finetuned")] if finetuned else tag
    if "standard_FBC" in base:
        label = "EHR-CBC"
    elif "HD_FBC" in base:
        label = "HD-CBC"
    elif base.startswith("deepcbc"):
        label = "R-CBC"
    elif base == "conventional_screening":
        label = "Conventional"
    else:
        label = base
    return label, finetuned


def site_label(site: str) -> str:
    """Map a validation-site key to its de-identified display label.

    The site-name counterpart of :func:`leg_label`: everything rendered into a
    figure goes through here, while directory lookups, output filenames and sort
    keys stay on the raw :data:`SITE_ORDER` key.

    Parameters
    ----------
    site:
        A site key as used for the per-site input directory (e.g. ``"Barts"``).

    Returns
    -------
    str
        The manuscript label (e.g. ``"Cluster A"``), or *site* unchanged if it
        has no mapping, so that a newly added site still renders.
    """
    return SITE_LABELS.get(site, site)


def leg_label(model: str, variant: str | None = None) -> str:
    """Legend text for *model*, expanding ``R-CBC`` to ``"R-CBC (DeepCBC)"`` and
    optionally appending the ``· <variant>`` suffix."""
    name = "R-CBC (DeepCBC)" if model == "R-CBC" else model
    return name if variant is None else f"{name} · {variant}"
