"""Curated Sysmex features that are protected from correlation-based filtering.

The ``HD_FBC_uncorr`` feature set is built by removing blood features that are
highly correlated (``|corr| >= 0.8``) with the standard EHR-CBC panel (see
``make_decrypted_long.py``). That rule, applied blindly, discards clinically
important Sysmex parameters purely because they track a standard parameter at a
single cross-section — e.g. ``RET_He_pg`` (reticulocyte haemoglobin) correlates
~0.86 with ``MCH``, yet it is one of the main reasons to run the RET channel and
carries early functional-iron-deficiency signal that ``MCH`` does not.

The features below (specified from a Sysmex parameter document) are therefore
**immune** to the correlation filter: they are always retained, regardless of
their correlation with the EHR-CBC panel. The correlation filter still applies
to every *other* feature.

Ordering contract (see ``make_decrypted_long.build_uncorr_feature_list``):
the final uncorr feature list begins with these features **in this exact order**
(those present in the data), followed by all other retained features in their
natural data order. This makes the list deterministic across runs (no
``list(set(...))`` ordering) and keeps related Sysmex feature groups together.

Each entry is the resolved column name (unsuffixed, i.e. without
``_bl``/``_24m``/``_48m``); the trailing comment is the Sysmex label it maps to.
All 64 names were verified to exist in the INTERVAL decrypted feature universe.
EHR-CBC parameters are included here too (so they appear first, in this order).
"""

from __future__ import annotations

CURATED_UNCORR_FEATURES: list[str] = [
    "RBC_10_12_L",       # RBC
    "MCV_fL",            # MCV
    "HCT_PCT",           # HCT
    "RDW_CV_PCT",        # RDW-CV
    "RDW_SD_fL",         # RDW-SD
    "MicroR_PCT",        # MicroR
    "MacroR_PCT",        # MacroR
    "PLT_10_9_L",        # PLT
    "PLT_I_10_9_L",      # PLT-I
    "MPV_fL",            # MPV
    "PCT_PCT",           # PCT
    "PDW_fL",            # PDW
    "P_LCR_PCT",         # P-LCR
    "HGB_g_L",           # HGB
    "MCH_pg",            # MCH
    "MCHC_g_dL",         # MCHC
    "WBC_10_9_L",        # WBC
    "BASO_10_9_L",       # BASO (count)
    "BASO_PCT",          # BASO (percent)
    "NRBC_10_9_L",       # NRBC (count)
    "NRBC_PCT",          # NRBC (percent)
    "TNC_N_10_9_L",      # TNC-N
    "LYMPH_10_9_L",      # LYMPH (count)
    "LYMPH_PCT",         # LYMPH (percent)
    "MONO_10_9_L",       # MONO (count)
    "MONO_PCT",          # MONO (percent)
    "EO_10_9_L",         # EO (count)
    "EO_PCT",            # EO (percent)
    "NEUT_10_9_L",       # NEUT (count)
    "NEUT_PCT",          # NEUT (percent)
    "IG_10_9_L",         # IG (count)
    "IG_PCT",            # IG (percent)
    "NEUT-GI(SI)",       # NEUT-GI
    "NEUT-RI(FI)",       # NEUT-RI
    "RE-LYMP#(10^3/uL)", # RE-LYMP (count)
    "RE-LYMP%(%)",       # RE-LYMP (percent)
    "AS-LYMP#(10^3/uL)", # AS-LYMP (count)
    "AS-LYMP%(%)",       # AS-LYMP (percent)
    "WBC_D_10_9_L",      # WBC-D
    "BA_D_10_9_L",       # BA-D (count)
    "BA_D_PCT",          # BA-D (percent)
    "TNC_D_10_9_L",      # TNC-D
    "HFLC#(10^3/uL)",    # HFLC (count)
    "HFLC%(%)",          # HFLC (percent)
    "RET_10_6_uL",       # RET (count)
    "RET_PCT",           # RET (percent)
    "LFR_PCT",           # LFR%
    "MFR_PCT",           # MFR%
    "HFR_PCT",           # HFR%
    "IRF_PCT",           # IRF%
    "PLT_O_10_9_L",      # PLT-O
    "RET_He_pg",         # RET-He
    "RBC_He_pg",         # RBC-He
    "Delta_He_pg",       # Delta-He
    "HYPO_He_PCT",       # HYPO-He
    "HYPER_He_PCT",      # HYPER-He
    "FRC#(10^6/uL)",     # FRC (count)
    "FRC%(%)",           # FRC (percent)
    "RBC_O_10_12_L",     # RBC-O
    "RET_TNC",           # RET-TNC
    "PLT_F_10_9_L",      # PLT-F
    "IPFx_10_9_L",       # IPF (count)
    "IPF",               # IPF (percent)
    "H_IPF",             # H-IPF%
]
