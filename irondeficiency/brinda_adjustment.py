"""
BRINDA Adjustment for Ferritin using CRP and Albumin

This module provides functions to adjust ferritin measurements for inflammation
using the BRINDA (Biomarkers Reflecting Inflammation and Nutritional Determinants
of Anemia) methodology with CRP and Albumin as biomarkers.

The adjustment accounts for:
- CRP (C-reactive protein): acute inflammation marker
- Albumin: nutritional status and chronic inflammation marker (inverse relationship)

Author: Generated from INTERVAL cohort analysis
Date: January 2026
"""

import numpy as np
import pandas as pd
from typing import Union


class BRINDAModel:
    """
    BRINDA adjustment model for ferritin using CRP and Albumin.

    Parameters were fitted using linear regression on the INTERVAL cohort:
    ln(ferritin) = beta0 - beta1*Albumin + beta2*ln(CRP)

    Attributes:
        beta1 (float): Albumin coefficient
        beta2 (float): ln(CRP) coefficient
        albumin_ref (float): Reference Albumin value (90th percentile)
        crp_ref (float): Reference CRP value (10th percentile)
    """

    def __init__(self):
        # Fitted parameters from INTERVAL cohort (n=37,905)
        self.beta1 = -3.192216  # Albumin coefficient (negative = inverse relationship)
        self.beta2 = 0.071273  # ln(CRP) coefficient

        # Reference values
        self.albumin_ref = 0.1065  # g/L (90th percentile)
        self.crp_ref = 0.2500  # mg/L (10th percentile)

    def adjust_ferritin(
        self,
        ferritin: Union[float, np.ndarray, pd.Series],
        crp: Union[float, np.ndarray, pd.Series],
        albumin: Union[float, np.ndarray, pd.Series],
    ) -> Union[float, np.ndarray]:
        """
        Apply BRINDA adjustment to ferritin measurements.

        According to BRINDA methodology:
        - Albumin adjustment is only applied if observed < reference
        - CRP adjustment is only applied if ln(observed) > ln(reference)

        The adjustment formula is:
        ln(Ferritin_adjusted) = ln(Ferritin_observed)
                                + beta1 * (Albumin_observed - Albumin_ref)  [if Albumin_observed < Albumin_ref]
                                - beta2 * (ln(CRP_observed) - ln(CRP_ref))  [if ln(CRP_observed) > ln(CRP_ref)]

        Parameters:
            ferritin: Observed ferritin values (µg/L)
            crp: Observed CRP values (mg/L)
            albumin: Observed albumin values (g/L)

        Returns:
            Adjusted ferritin values (µg/L)

        Examples:
            >>> model = BRINDAModel()
            >>> adjusted = model.adjust_ferritin(ferritin=50.0, crp=2.0, albumin=0.10)
            >>> print(f"Adjusted ferritin: {adjusted:.2f} µg/L")
        """
        # Convert to numpy arrays for consistent handling
        ferritin = np.asarray(ferritin, dtype=float)
        crp = np.asarray(crp, dtype=float)
        albumin = np.asarray(albumin, dtype=float)

        # Check for invalid values
        if np.any(ferritin <= 0):
            raise ValueError("Ferritin must be positive for log transformation")
        if np.any(crp <= 0):
            raise ValueError("CRP must be positive for log transformation")

        # Calculate log-transformed values
        ln_ferritin_observed = np.log(ferritin)
        ln_crp_observed = np.log(crp)
        ln_crp_ref = np.log(self.crp_ref)

        # Conditional adjustments per BRINDA methodology:
        # 1. Albumin adjustment: only if observed < reference
        albumin_adjustment = np.where(
            albumin < self.albumin_ref, self.beta1 * (albumin - self.albumin_ref), 0
        )

        # 2. CRP adjustment: only if ln(observed) > ln(reference)
        crp_adjustment = np.where(
            ln_crp_observed > ln_crp_ref, self.beta2 * (ln_crp_observed - ln_crp_ref), 0
        )

        # Total adjustment factor
        adjustment_factor = albumin_adjustment - crp_adjustment

        # Apply adjustment
        ln_ferritin_adjusted = ln_ferritin_observed + adjustment_factor
        ferritin_adjusted = np.exp(ln_ferritin_adjusted)

        return ferritin_adjusted

    def adjust_dataframe(
        self,
        df: pd.DataFrame,
        ferritin_col: str = "FERR_bl",
        crp_col: str = "CRP_bl",
        albumin_col: str = "Albumin_bl",
        output_col: str = "FERR_adjusted",
        inplace: bool = False,
    ) -> pd.DataFrame:
        """
        Apply BRINDA adjustment to a pandas DataFrame.

        Parameters:
            df: DataFrame containing ferritin, CRP, and albumin measurements
            ferritin_col: Column name for ferritin values
            crp_col: Column name for CRP values
            albumin_col: Column name for albumin values
            output_col: Column name for adjusted ferritin values
            inplace: If True, add column to original DataFrame; if False, return copy

        Returns:
            DataFrame with adjusted ferritin column added

        Examples:
            >>> model = BRINDAModel()
            >>> df_adjusted = model.adjust_dataframe(df, ferritin_col='ferritin',
            ...                                       crp_col='crp', albumin_col='albumin')
        """
        if not inplace:
            df = df.copy()

        # Filter valid rows (positive values for log transformation)
        valid_mask = (
            (df[ferritin_col] > 0)
            & (df[crp_col] > 0)
            & df[ferritin_col].notna()
            & df[crp_col].notna()
            & df[albumin_col].notna()
        )

        # Apply adjustment to valid rows
        df.loc[valid_mask, output_col] = self.adjust_ferritin(
            ferritin=df.loc[valid_mask, ferritin_col].values,
            crp=df.loc[valid_mask, crp_col].values,
            albumin=df.loc[valid_mask, albumin_col].values,
        )

        return df

    def get_parameters(self) -> dict:
        """
        Get the model parameters as a dictionary.

        Returns:
            Dictionary containing beta coefficients and reference values
        """
        return {
            "beta1": self.beta1,
            "beta2": self.beta2,
            "albumin_ref": self.albumin_ref,
            "crp_ref": self.crp_ref,
        }

    def __repr__(self):
        return (
            f"BRINDAModel(beta1={self.beta1:.6f}, beta2={self.beta2:.6f}, "
            f"albumin_ref={self.albumin_ref:.4f}, crp_ref={self.crp_ref:.4f})"
        )


def adjust_ferritin(
    ferritin: Union[float, np.ndarray, pd.Series],
    crp: Union[float, np.ndarray, pd.Series],
    albumin: Union[float, np.ndarray, pd.Series],
) -> Union[float, np.ndarray]:
    """
    Convenience function to adjust ferritin using the default BRINDA model.

    This is a shortcut for creating a BRINDAModel instance and calling adjust_ferritin.

    Parameters:
        ferritin: Observed ferritin values (µg/L)
        crp: Observed CRP values (mg/L)
        albumin: Observed albumin values (g/L)

    Returns:
        Adjusted ferritin values (µg/L)

    Examples:
        >>> from irondeficiency.brinda_adjustment import adjust_ferritin
        >>> adjusted = adjust_ferritin(ferritin=50.0, crp=2.0, albumin=0.10)
    """
    model = BRINDAModel()
    return model.adjust_ferritin(ferritin, crp, albumin)
