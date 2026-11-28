"""Figure initialisation and saving helpers.

Replaces the ~100 bespoke ``plt.savefig(..., bbox_inches="tight")`` calls and
the competing ``apply_paper_style()`` initialisations scattered across scripts.

Usage::

    from irondeficiency.figures import init_paper_figures, save_figure
    init_paper_figures(use_tight_layout=True)   # scripts that call tight_layout()
    fig, ax = plt.subplots()
    ...
    save_figure(fig, "outs/figures/my_plot.pdf", svg=True)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from irondeficiency.paper_style import apply_paper_style


def init_paper_figures(*, use_tight_layout: bool = False) -> None:
    """Apply paper style and configure layout mode.

    Parameters
    ----------
    use_tight_layout:
        If ``True``, disables ``constrained_layout`` after applying the paper
        style. Use this for scripts that call ``fig.tight_layout()`` manually
        or that use GridSpec / colorbars (which conflict with constrained
        layout).  If ``False`` (default), ``constrained_layout`` remains
        enabled for deterministic canvas sizing.
    """
    apply_paper_style()
    if use_tight_layout:
        plt.rcParams["figure.constrained_layout.use"] = False


def save_figure(
    fig: plt.Figure,
    path: str | Path,
    *,
    svg: bool = False,
    bbox_inches: str = "tight",
    dpi: int | None = None,
) -> None:
    """Save *fig* to *path* and optionally also as SVG.

    Creates parent directories automatically. Closes the figure after saving.

    Parameters
    ----------
    fig:
        The matplotlib ``Figure`` to save.
    path:
        Output path (PDF, PNG, or any format matplotlib accepts). If *svg* is
        ``True`` the SVG is written to the same directory with the same stem.
    svg:
        Also write an SVG alongside the main output.
    bbox_inches:
        Passed directly to ``fig.savefig()``. Defaults to ``"tight"`` to match
        the legacy behaviour. For scripts that use ``constrained_layout`` set
        this to ``None`` or omit it so the canvas stays deterministic.
    dpi:
        Override figure DPI (defaults to the rcParam ``savefig.dpi``).
    """
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    kwargs: dict = {}
    if bbox_inches is not None:
        kwargs["bbox_inches"] = bbox_inches
    if dpi is not None:
        kwargs["dpi"] = dpi

    fig.savefig(dest, **kwargs)
    if svg and dest.suffix.lower() != ".svg":
        fig.savefig(dest.with_suffix(".svg"), **kwargs)

    plt.close(fig)
