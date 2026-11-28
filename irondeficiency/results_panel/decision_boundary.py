"""Linear SVM decision-boundary diagnostics for the Hb–ferritin scatter panels.

Extracted behaviour-preserving from the two identical inline blocks in
``ML_results_panel.main`` that fit a linear SVM to a 2-D (ferritin, Hb) scatter
and print the separating line's equation and angle. The decision-boundary
contour itself is commented out in the original (only the printed slope/angle
are produced), so this helper returns those three diagnostics and reproduces the
two ``print`` lines exactly.

The mesh-grid / ``decision_function`` computation is retained verbatim even
though its only consumer (the contour plot) is commented out, to keep the
extraction a pure move.
"""

from __future__ import annotations

import numpy as np
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_class_weight


def fit_svm_line_diagnostic(x_dots, y_dots, svm_kernel, svm_gamma):
    """Fit a linear SVM to ``(x_dots, y_dots)`` and return ``(slope, intercept, angle)``.

    Reproduces the inline block: balanced class weights (computed but, as in the
    original, not passed to ``fit``), a mesh-grid decision-function evaluation
    (unused — the contour is commented out), and the separating-line slope,
    intercept, and lower-corner angle, with the same two ``print`` statements.
    """
    # Create a SVM classifier
    clf = SVC(kernel=svm_kernel, probability=False, gamma=svm_gamma)
    # Calculate class weights for balanced sample weighting
    y_unique = np.unique(y_dots)
    class_weights = compute_class_weight(
        class_weight="balanced", classes=y_unique, y=y_dots
    )
    sample_weights = np.ones(len(y_dots))
    for idx, cls in enumerate(y_unique):
        sample_weights[y_dots == cls] = class_weights[idx]

    # Fit the SVM model with balanced sample weights
    clf.fit(
        x_dots, y_dots
    )  # , sample_weight=sample_weights)  # not necessary for this plot

    # Get the limits for the decision boundary
    xx_min, xx_max = 0, 45
    yy_min, yy_max = 120, 160

    # Create a mesh grid for visualization
    x_mesh, y_mesh = np.meshgrid(
        np.linspace(xx_min, xx_max, 100), np.linspace(yy_min, yy_max, 100)
    )
    xy_mesh = np.vstack([x_mesh.ravel(), y_mesh.ravel()]).T

    # Get the decision function values
    Z = clf.decision_function(xy_mesh)
    Z = Z.reshape(x_mesh.shape)

    # Extract the weights and intercept
    w = clf.coef_[0]  # This gives you [w_0, w_1] for 2D
    b = clf.intercept_[0]

    # The separating line equation: w[0]*x + w[1]*y + b = 0
    # Rearranged to: y = (-w[0]/w[1])*x - b/w[1]
    slope = -w[0] / w[1]
    intercept = -b / w[1]

    print(f"Line equation: y = {slope:.4f}x + {intercept:.4f}")

    angle = np.arctan(slope) * 180 / np.pi
    angle_lower_corner = 180 - 90 - np.abs(angle)
    print(f"Angle (lower corner): {angle_lower_corner:.2f} degrees")

    return slope, intercept, angle_lower_corner


def fit_svm_decision_grid(
    x_dots,
    y_dots,
    *,
    svm_kernel,
    svm_gamma,
    x_limits,
    y_limits,
    n: int = 100,
):
    """Fit a balanced SVM and evaluate its decision function on a mesh grid.

    Extracted behaviour-preserving from the four identical iron-biomarker scatter
    blocks in ``ML_results_panel.main`` (TSAT / Hepcidin / sTfR / ratio vs Hb).
    Each fitted an SVM with balanced sample weights, then evaluated the decision
    function on a 100×100 grid spanning the per-panel limits to draw the level-0
    contour. The computation is reproduced exactly so the rendered contours are
    byte-identical.

    Parameters
    ----------
    x_dots, y_dots:
        The 2-D feature array and integer labels to fit.
    svm_kernel, svm_gamma:
        Passed straight to :class:`sklearn.svm.SVC` (``probability=False``).
    x_limits, y_limits:
        ``(min, max)`` grid extents for the first and second feature axes.
    n:
        Grid resolution per axis (100, as in the original).

    Returns
    -------
    tuple
        ``(x_mesh, y_mesh, Z)`` — the mesh grids and the reshaped decision
        function values.
    """
    # Create a SVM classifier
    clf = SVC(kernel=svm_kernel, probability=False, gamma=svm_gamma)
    # Calculate class weights for balanced sample weighting
    y_unique = np.unique(y_dots)
    class_weights = compute_class_weight(
        class_weight="balanced", classes=y_unique, y=y_dots
    )
    sample_weights = np.ones(len(y_dots))
    for idx, cls in enumerate(y_unique):
        sample_weights[y_dots == cls] = class_weights[idx]

    # Fit the SVM model with balanced sample weights
    clf.fit(x_dots, y_dots, sample_weight=sample_weights)

    # Create a mesh grid for visualization
    xx_min, xx_max = x_limits
    yy_min, yy_max = y_limits
    x_mesh, y_mesh = np.meshgrid(
        np.linspace(xx_min, xx_max, n), np.linspace(yy_min, yy_max, n)
    )
    xy_mesh = np.vstack([x_mesh.ravel(), y_mesh.ravel()]).T

    # Get the decision function values
    Z = clf.decision_function(xy_mesh)
    Z = Z.reshape(x_mesh.shape)

    return x_mesh, y_mesh, Z


def draw_svm_contour(ax, x_mesh, y_mesh, Z):
    """Draw the SVM decision boundary (the level-0 contour) in the panel style.

    Reproduces the gray dashed contour kwargs used by every iron-biomarker
    scatter block.
    """
    # Plot the decision boundary (contour at 0)
    ax.contour(
        x_mesh,
        y_mesh,
        Z,
        levels=[0],
        colors=["gray"],
        linestyles=["--"],
        linewidths=2,
    )
