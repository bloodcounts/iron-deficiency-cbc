"""Iron-status classification from ferritin.

Extracted verbatim from the four identical nested ``iron_class`` definitions in
``ML_results_panel.main`` (applied row-wise via ``df.apply``).
"""

from __future__ import annotations


def iron_class(row) -> int:
    """Return the iron-status class for a row by its ``FERR`` value.

    - ``0`` — iron-deficient (ferritin < 15 µg/L)
    - ``1`` — low iron stores (15 ≤ ferritin ≤ 30 µg/L)
    - ``2`` — replete (ferritin > 30 µg/L)
    """
    if row["FERR"] < 15:
        return 0
    elif row["FERR"] >= 15 and row["FERR"] <= 30:
        return 1
    else:
        return 2
