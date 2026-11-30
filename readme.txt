================================================================================
A foundation model for blood enables non-anaemic iron deficiency detection
using complete blood count data
Analysis code -- Nature Communications, NCOMMS-25-80174
================================================================================

This repository contains the custom code behind the figures, tables and numbers in
the manuscript, together with the trained model weights.

Our human-written custom code from the original submission has been cleaned up,
 byte-to-byte verified against our original pipeline, and shipped to this archive
 partially with the help of AI tools.

The participant data are access-controlled (see section 2), so the code cannot be
 run as shipped. It is here so that the analysis can be read: the pipeline
 definition states exactly which script ran with which arguments, on which inputs,
 to produce which output, and section 5 maps each of those steps onto the figure it produced.


--------------------------------------------------------------------------------
1. HOW THE ANALYSIS IS ORGANISED
--------------------------------------------------------------------------------

The analysis is a DVC pipeline (https://dvc.org). `dvc.yaml` declares 36 stages
(44 after the two `foreach` expansions), each one a command with its declared
dependencies and outputs; `dvc.lock` records the state of the run that produced
the submitted results. DVC was used purely for orchestration and reproducibility:
it decides what must be recomputed when an input or a script changes, and
`dvc repro` rebuilds everything downstream of the raw data in dependency order.
This workflow turned out to be very practical as it enabled reproducing all figures
in the paper with one simple command should anything in the code or pre-processing
have changed. We recommend others to use such a pipeline implementation.

After installing the Python environment using e.g.
`uv venv`
`uv pip install -r requirements.txt`

the following read-only commands work in this archive as unpacked, with no data present
(run `git init` first since DVC requires a repo):

    dvc dag                      # print the dependency graph
    dvc dag --mermaid            # the same, as a mermaid flowchart
    dvc dag --outs               # the graph keyed by output file
    dvc stage list               # every stage with its declared dependencies
    dvc status                   # what would need rebuilding

`dvc status` reports every stage as needing a rebuild, because none of the inputs
are here. It also lists `ML_results_panel.py`, `subgroup_evaluation.py` and
`train_test_split_script.py` as modified: those three are the files whose
hard-coded storage paths were replaced by placeholders for this release, so their
content no longer hashes to what `dvc.lock` recorded. Nothing else in the pipeline
was touched.

The one part of the analysis that is NOT in the pipeline is DeepCBC, the
foundation model behind the R-CBC results. It was pretrained on R-CBC
data and fine-tuned for ferritin separately, outside this repository, because it
needs GPUs and a different data layout. Its per-sample predictions were then
wired into the pipeline as an ordinary input file: the DVC stages
`Generate ML results` and `Subgroup evaluation` declare
`<out_dir>/deltadahl_ferritin_results/250501_{test,val}_predictions.csv` among
their dependencies and consume it like any other table. The DeepCBC code and its
pretrained encoder checkpoint are released separately (section 7).

Figures are copied from the pipeline's output tree into the manuscript by

    python -m irondeficiency.scripts.sync_manuscript_figures

driven by the explicit manifest `manuscript_figures.yaml`, which is also the
source of the mapping in section 5.


--------------------------------------------------------------------------------
2. NO DATA IS INCLUDED
--------------------------------------------------------------------------------

Individual-level data from the INTERVAL, COMPARE and STRIDES blood donor trials
are governed by the Blood Donor Studies Data Access Committee under research
ethics approval REC 20/EE/0115 and cannot be redistributed. Applications are made
to the Data Access Committee; see the manuscript's Data Availability statement for
the current contact route.

Two additional notes:

  * Intermediate tables in the pipeline are `cryptpandas` encrypted `.crypt`
    files. The passphrase is read from the `IRON_PASSWORD` environment variable
    (`irondeficiency/io.py`) and appears nowhere in this archive.

  * The external-validation results (manuscript Fig. 7 and the external
    ROC/PR/learning-curve/fairness supplementary figures) are computed from
    aggregate tables produced INSIDE the two hospital sites' secure environments
    by `external_validation_package/`. Those aggregates are not included here, and
    unlike everything else they cannot be recomputed from the trial data either:
    the patient-level antenatal records they summarise never left the sites. The
    code that produced them is included (section 6).

Every path in `params.yaml` is a placeholder (`/path/to/...`). The real locations
on our institutional storage have been removed because the directory layout of
the secure environment is not ours to publish and is not needed to understand the
analysis; only the file names and the role each input plays are informative. The
same substitution was applied to `dvc.yaml`, `dvc.lock`, `.dvc/config` and the
notebooks.


--------------------------------------------------------------------------------
3. CONTENTS
--------------------------------------------------------------------------------

    readme.txt                      this file
    LICENSE                         MIT licence for the code in this repository
                                    (DeepCBC is licensed separately -- see 7)

    dvc.yaml                        the pipeline: 36 stage definitions
    dvc.lock                        the recorded state of the submitted run
    params.yaml                     pipeline parameters and input locations
                                    (paths replaced by placeholders)
    manuscript_figures.yaml         figure -> manuscript sync manifest

    requirements.txt                direct dependencies, pinned
    environment.yml                 the same, as a conda environment
    env_lock.txt                    full freeze of the analysis environment

    irondeficiency/                 the pipeline package
      scripts/                      one module per DVC stage
      training/                     model fitting, feature resolution, SHAP
      results_panel/                the Fig. 3 panel components
      external_validation/          rendering of the external-validation panels
      _feature_lists_*.py           the EHR-CBC / HD-CBC / R-CBC feature sets
      gam_functions.py              GAM adjustment for technical covariates
      flow_gating_pipeline.py       flow-cytometry gating
      io.py, metrics.py, ...        shared helpers

    notebooks/                      six notebooks producing figures that no DVC
                                    stage covers (outputs stripped), plus
                                    RawFlowCyto_Gaussians.py, which fits the
                                    per-channel Gaussian mixtures used by HD-CBC

    external_validation_package/    the self-contained code deployed inside the
                                    two hospital sites (section 6), with its
                                    model artefacts under artifacts/

    outs/models/                    trained model weights (section 4)
    outs/*/.gitignore               empty placeholders, kept so the shape of the
                                    output tree the pipeline writes is visible


--------------------------------------------------------------------------------
4. INSTALLING, AND WHAT THE MODEL WEIGHTS ARE
--------------------------------------------------------------------------------

Python 3.12. No GPU is needed for anything in this archive except retraining
DeepCBC.

    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

or

    conda env create -f environment.yml && conda activate irondeficiency

`env_lock.txt` is a complete freeze of the environment the submitted results were
produced in, for anyone who needs to reconstruct it exactly. Two pins in
`requirements.txt` carry comments explaining why they are what they are (a
fairlearn floor and a pathspec ceiling); both are load-bearing. On macOS,
XGBoost's wheel needs the OpenMP runtime (`brew install libomp`, or conda's
`llvm-openmp`, which `environment.yml` already requests).
`external_validation_package/` declares its own dependencies and can be
installed independently.

Three imports in the pipeline resolve to nothing in this environment, all by
design: `tabpfn` and `tabpfn_extensions` are alternative model backends that no
manuscript result uses (as we found XGBoost to still work better), and `h5py` is needed only by the DeepCBC HDF5 route
(the DeepCBC release asks for it). They are listed, commented out, at the
foot of `requirements.txt`.

Bundled weights:

  outs/models/
    ferrlessthan15_alltimepoints_xgboost_standard_FBC_alltimepoints_model.pkl
        EHR-CBC iron-deficiency classifier      (Fig. 3, Fig. 4a)
    ferrlessthan15_alltimepoints_xgboost_HD_FBC_uncorr_alltimepoints_model.pkl
        HD-CBC iron-deficiency classifier       (Fig. 3, Fig. 4b)
    ferrlessthan15_alltimepoints_xgboost_standard_FBC_RetHe_alltimepoints_model.pkl
        EHR-CBC + RET-He variant                (supplementary)
    sexclasser_xgboost_HD_FBC_uncorr_alltimepoints_model.pkl
    ABOclasser_xgboost_HD_FBC_uncorr_alltimepoints_model.pkl
    RhDclasser_xgboost_HD_FBC_uncorr_alltimepoints_model.pkl
        sex / ABO / RhD from R-CBC              (supplementary)
    gam_model_F.pkl, gam_model_M.pkl
        pygam models adjusting CBC parameters for venepuncture-to-analysis delay

  external_validation_package/artifacts/
    models/*_multilevel_noRET_noPLTF_*.pkl
        the two classifiers actually deployed to the hospital sites (the channel
        subset both sites had), plus their feature-name lists and the operating
        thresholds chosen on the INTERVAL validation split
    impedance/impedence_embedding_model.pt + impedance_train_max.json
        the 1D-CNN autoencoder compressing the RBC impedance histogram
    flow_gates/{RET,PLTF,WNR,WDF}_gates.pkl
        the manually drawn flow-cytometry gates
    deepcbc/deepcbc_latent_probe.{pkl,json}
        linear probe on DeepCBC latent representations

  The pretrained DeepCBC encoder (203 MB) is not in this repository; it is part
  of the separate DeepCBC release (section 7).

Weights for the channel-ablation variants (the supplementary ablation figure) are
not bundled, to keep the archive to a reasonable size; the four DVC stages that
train them are in `dvc.yaml`, and the weights are available on request.


--------------------------------------------------------------------------------
5. WHICH STEP PRODUCED WHICH FIGURE
--------------------------------------------------------------------------------

"DVC <name>" means the stage of that name in `dvc.yaml`; run one on its own with
`dvc repro -s '<name>'`. Stage names containing `@` are `foreach` instances.
Panel letters follow the manuscript.

MAIN TEXT

  Fig. 1      study design
              not code -- schematic

  Fig. 2a     three CBC parameters by iron status
              DVC "Make three CBC distribution plots by iron status"
  Fig. 2b     how R-CBC data is generated
              not code -- schematic
  Fig. 2c,d   haemoglobin-ferritin splines, male / female
              DVC "Make Hb vs Ferritin at baseline spline plot"
  Fig. 2e     example raw RET scattergram
              not code -- one-off render of a single Sysmex sample
  Fig. 2f     multi-parameter CBC vs ferritin splines
              DVC "Make Multi-CBC vs Ferritin at baseline spline plot"

  Fig. 3      all panels: boxplot, calibration, ROC/PR for ID and NAID,
              sensitivity by haemoglobin
              DVC "Generate ML results@{male,female}_{notNAID,NAID}_withoutRETHe"
              -> irondeficiency/scripts/ML_results_panel.py
              Model predictions come from DVC "Ferritin less than 15 (all
              timepoints) classifier" (EHR-CBC, HD-CBC) and from DeepCBC (R-CBC).

  Fig. 4a,b   SHAP beeswarms, EHR-CBC and HD-CBC
              DVC "Ferritin less than 15 (all timepoints) classifier"
              (the --shap_explanations flag on that stage)
  Fig. 4c     R-CBC force plot
              not code -- composite

  Fig. 5      polygenic score vs MCV distributions (not in the manuscript anymore, for details see https://doi.org/10.17863/CAM.130320 chapter 8.1)
              notebook notebooks/pgs_plots.ipynb

  Fig. 6      investigation of R-CBC model predictions
              DVC "Generate ML results@female_notNAID_withoutRETHe"

  Fig. 7      external validation: matched sensitivity, decision curve
              DVC "External validation panel"

SUPPLEMENTARY (appendix figure numbers as of the current draft; the LaTeX label
is the stable identifier)

  A1  fig:interval_methods          not code -- trial-arm diagram + PRISMA
  A2  fig:raw_rbc                   notebook notebooks/RawImpedence_CNN.ipynb
  A3  fig:1d_cnn_arch               not code -- architecture diagram
  A4  fig:flowcyto_WDF_gaussian     notebook notebooks/flow_gating.ipynb
  A5  fig:gam                       not code -- GAM adjustment illustration
  B6  fig:interval_ancestry         not code -- ancestry principal components
  C7  fig:RCBC_power                not code -- composite
  C8  fig:supp_rcbc_confusion       notebook
                                    notebooks/predict_sex_RhD_ABO_standardFBC.ipynb
                                    models from DVC "Sex classification on HD-FBC
                                    classifier", "Blood type O classification on
                                    HD-FBC classifier", "Rhd positive
                                    classification on HD-FBC classifier"
  C9  fig:supp_sankeys              all-arm panel: DVC "Make Sankey plot of iron
                                    status distribution + tables";
                                    per-trial-arm panels: notebook
                                    notebooks/supp_sankeys.ipynb
  C10 fig:supp_id_confusion         DVC "Generate ML
                                    results@female_notNAID_withoutRETHe"
  C11 fig:supp_ml_results_panel     DVC "Generate ML results@*_withRETHe"
  C12 fig:supp_ext_roc              DVC "External validation panel"
  C13 fig:supp_ext_pr               DVC "External validation panel"
  C14 fig:supp_ext_learning         DVC "External validation panel"
  C15 fig:supp_fairness             DVC "Subgroup evaluation@not_naid"
  C16 fig:supp_fairness_NAID        DVC "Subgroup evaluation@naid"
  C17 fig:supp_ext_fairness         DVC "External validation fairness"
  C18 fig:supp_ext_fairness_B       DVC "External validation fairness"
  C19 fig:supp_ext_fairness_heatmap DVC "External validation fairness"
                                    (C17-C19 consume per-site tables produced by
                                    external_validation_package/
                                    fairness_evaluation.py inside the sites)
  C20 fig:supp_misclassifications   DVC "Generate ML
                                    results@female_notNAID_withoutRETHe"
  C21 fig:supp_multiiron            not code -- composite
  C22 fig:supp_ablation             notebook notebooks/supp_ablation.ipynb;
                                    models from the four DVC "Ferritin less than
                                    15 (all timepoints) classifier (multilevel,
                                    ...)" stages

TABLES

  Table 1, iron status by sex and time point
      DVC "Make Sankey plot of iron status distribution + tables"
  Per-model and per-subgroup performance tables
      DVC "Generate ML results"      -> outs/csv_outs/results_final*/
      DVC "Subgroup evaluation"      -> subgroup_metrics.csv, fairness_metrics.csv
  External-validation metrics and operating points
      DVC "External validation panel" -> combined_metrics.csv, operating_points.csv
  Haematology by genetic ancestry
      DVC "External validation fairness" -> ancestry_summary.tex (pasted into the
      manuscript by hand: the Springer Nature template forbids \input)

FIGURES NOT PRODUCED BY CODE

Hand-drawn schematics, Illustrator/Inkscape composites and manually edited
figures are listed under `manual:` in `manuscript_figures.yaml`, so that the sync
script's coverage check accounts for them without copying them. Those are the
entries marked "not code" in the tables above, with one exception:
`INTERVAL_cohort-rawRETexample_Sysmex` (Fig. 2e) sits in the `figures:` list and
is synced like a pipeline output, but no code in this archive produces it. It is
a one-off render of one sample's RET scattergram with no surviving script.

The six notebooks in `notebooks/` produce the figures no DVC stage covers. They
read the same restricted inputs as the pipeline and so cannot be executed here
either; they are included because they are the code that made those figures.
Their outputs have been stripped, since cell outputs would have contained data.
`notebooks/RawFlowCyto_Gaussians.py` alongside them is not a figure script: it
fits the per-channel Gaussian mixtures that become HD-CBC features.


--------------------------------------------------------------------------------
6. THE EXTERNAL-VALIDATION PACKAGE
--------------------------------------------------------------------------------

`external_validation_package/` is a self-contained copy of the code that was sent
to the two antenatal validation sites and run by them inside their own secure,
non-networked environments. Each site returned only aggregate tables.

    validate_external.py        entry point: reads a site's Sysmex exports,
                                rebuilds the model features, scores the bundled
                                classifiers, optionally fine-tunes them locally,
                                and writes per-sample predictions and metrics
    feature_extract/            per-source feature construction: XN_SAMPLE
                                readouts, RBC impedance histograms, flow-cytometry
                                events, and the DeepCBC HDF5 route
    inference/                  prediction, calibration, metrics, local
                                fine-tuning, SHAP diagnostics
    fairness_evaluation.py      subgroup and equalised-odds analysis of the
                                predictions, run on-site; produced the inputs to
                                supplementary figures C17-C19
    package_plot_data.py        collects the de-identified aggregate tables the
                                sites returned
    artifacts/                  the model weights and gates it needs (section 4)

Typical on-site invocation, for reference; the paths were site-local:

    python -m external_validation_package.validate_external \
        --dataset-root <site Sysmex export root> \
        --metadata-csv <site metadata csv> \
        --output-dir <site output dir> \
        --finetune

`--help` lists the rest, including the scoring passes (NAID, alternative ferritin
thresholds, confident-decile) and the local fine-tuning sweep.

Two parts of this package are non-functional as shipped, both by design: the
DeepCBC HDF5 route imports the vendored DeepCBC preprocessing code, which is not
part of this release, and the fine-tuned DeepCBC checkpoint is not bundled.


--------------------------------------------------------------------------------
7. DEEPCBC
--------------------------------------------------------------------------------

DeepCBC, the BloodCounts! CBC encoder, is released separately from this
repository: https://github.com/bloodcounts/DeepCBC-release. That release holds the model definition, the
fine-tuning, latent-probe and inference scripts, and the pretrained encoder
checkpoint, with its own README, requirements and licence.

The R-CBC results depend on it: the R-CBC curves in Fig. 3, all of Fig. 6, the
R-CBC rows of Fig. 7 and of the external-validation supplementary figures, and
supplementary figures C10 and C20.


Correspondence: Daniel Kreuter <d.kreuter@qmul.ac.uk>
