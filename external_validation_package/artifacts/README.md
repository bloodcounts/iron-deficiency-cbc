Bundled artifacts:

- `models/ferrlessthan15_alltimepoints_multilevel_noRET_noPLTF_xgboost_standard_FBC_alltimepoints_model.pkl`
- `models/ferrlessthan15_alltimepoints_multilevel_noRET_noPLTF_xgboost_HD_FBC_noRET_noPLTF_model.pkl`
- `models/operating_thresholds.json`
- `impedance/impedence_embedding_model.pt`
- `impedance/impedance_train_max.json`
- `flow_gates/RET_gates.pkl`
- `flow_gates/PLTF_gates.pkl`
- `flow_gates/WNR_gates.pkl`
- `flow_gates/WDF_gates.pkl`
- `deepcbc/deepcbc_latent_probe.pkl` and `.json` -- the linear probe fitted on
  DeepCBC latent representations. It consumes latents produced by the DeepCBC
  encoder, which is released separately under `deepcbc/` at the root of this
  archive.

Not bundled: the fine-tuned DeepCBC `.pt` checkpoint and the vendored DeepCBC
preprocessing code the HDF5 route imports. See `readme.txt`.
