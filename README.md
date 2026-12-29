# BTD-EmisPred v2.0.0

[Download v2.0.0](https://github.com/sdnucz/BTD-EmisPred/releases/tag/v2.0.0)  /  [Zenodo DOI 10.5281/zenodo.25751182](https://doi.org/10.5281/zenodo.25751182)  /  [Ablation studies](https://github.com/sdnucz/BTD-EmisPred/releases/tag/v2.0.0-ablations)

## Quick start

Emission maxima of BTD fluorophores in nm. The repository root contains the revised paper workflow, fixed partitions, the trained gradient boosting regressor (GBR) and reference results. Run the following commands **from the repository root** with Python 3.12. On macOS, XGBoost and LightGBM need libomp. Use brew install libomp or the bundled runtime command below. Use trusted model files only. Keep assertions enabled.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
# macOS arm64 with the pinned scikit-learn wheel, if libomp is not installed system-wide
if [ -f "$VIRTUAL_ENV/lib/python3.12/site-packages/sklearn/.dylibs/libomp.dylib" ]; then
  export DYLD_LIBRARY_PATH="$VIRTUAL_ENV/lib/python3.12/site-packages/sklearn/.dylibs${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
fi
python predict.py --input external13.csv --output predictions.csv
python verify_results.py
python refit.py
python generate_figures.py
python explain.py
```

Provide SMILES and Solvent columns. Select an identifier from `solvent.csv` (TOL for toluene). The first ten examples are literature compounds and the last three are the designed BT, ST and SS compounds in THF (1031.36, 1087.93 and 1177.97 nm). The revised structure for doc_6 gives 1069.66 nm. Prediction and explanation outputs require new filenames or a clean working directory.

## Evaluation

| Evaluation | n | R² | MAE (nm) | RMSE (nm) |
|---|---:|---:|---:|---:|
| Nested selection OOF |817|0.9122|39.63|61.90|
| Selection OOF ≥1000 nm |108|0.0341|48.75|72.79|
| Final GBR test |195|0.9697|27.46|37.15|
| Final GBR test ≥1000 nm |27|0.7294|32.37|39.65|

verify_results.py checks the saved GBR, splits, winner consistency, reference metrics, similarity and additive SHAP reconstruction. refit.py regenerates descriptors and refits the ten selected outer models and final GBR using selected.json, including fold-specific medians, column order and parameters. The numerical tolerance is 1e-6 nm in the reference environment. explain.py recomputes TreeSHAP for the development and external records. generate_figures.py produces validation and importance PDFs from reference data.

## Fresh model selection

```sh
python reproduce.py --smoke --output smoke
python reproduce.py --output new_run --jobs 2
```

Use a new output directory for each run. Smoke mode runs the first outer GBR partition with one trial per objective. Full mode schedules 88 single-threaded studies in pairs of objectives (11 contexts × 8 algorithms × 200 trials = 17,600 attempts). The jobs option controls concurrent processes. Each output directory contains its own code and data. Full mode writes results, audit.json, lock.json and report. Inference and refitting use the archived feature lists in `selected.json`. Each fresh search selects features and parameters within the training folds. The reference run used macOS and seed 2. For consistent tree splits and search paths, use the reference platform and pinned library versions.

Records in nir2_emission_dataset.csv carry source identifiers and DOI fields. Row order matches split.csv. Fold −1 denotes the 195 held-out records and 0–9 identify outer folds for 817 development records. Each molecular structure belongs to one partition. Frozen_Partitions.json and repeated.json supply zero-based records for grouped inner and outer partitions. The first three-fold split is followed by four repeats with seeds 12, 22, 32 and 42. During development, we reviewed predictions for the 195 held-out records and 13 external examples. We report these retrospective evaluations separately from the nested OOF estimates.

Each training subset starts with 2,048 binary radius-2 Morgan bits and 492 other molecular features. features.py and descriptors.py define their calculation. m71.py screens missingness, structural variation and correlations and takes up to 48/48/16/16 bits for all, ≥1000, 1000–<1100 and ≥1100 nm. models.py uses each algorithm's own importance estimates. Stability ranking combines full-range and long-wave importance (70/30). Five solvent properties are appended to 130 selected molecular features. Missing values use training medians. Similarity analysis uses sparse count fingerprints.

Each algorithm gets two seeded Optuna searches of 100 trials. A is the lowest first-repeat mean fold RMSE. H is the best five-repeat mean RMSE among up to ten shortlisted RMSE configurations. The second search minimizes J80 = 0.2 × MAE below 1000 nm + 0.8 × MAE at or above 1000 nm, pooling validation predictions within each repeat. The first-repeat and five-repeat mean RMSE limits are 1.05 A and 1.05 H. Up to ten eligible configurations undergo review. If none passes, the H configuration is used. Selection uses the lowest mean inner J80. Six outer folds selected SVR and four selected GBR. All 817 development records were used for fresh final selection and fitting. The final GBR used squared error and unit sample weights.

## Reference tables

The reference folder preserves the study's UTF-8 headers. 开发集817条折外预测 contains outer predictions, 留出195条预测 contains holdout predictions, 外部13逐分子预测 contains external predictions. 八选一 is the selected procedure, 入选算法 the winner and GBR the fixed-algorithm column. 各波段指标 reports pooled metrics by measured emission band. 各折指标 gives fold metrics. 内层选模, 各折和最终参数 and 约束核验 describe inner selection, parameters and constraints. SI13.csv contains the external SMILES, predictions, nearest neighbours and absolute percentage errors. train_fit.csv contains training fits. SHAP_nm.csv follows development records then external records. Morgan_alternatives.csv records fingerprint collisions.

## Downloads

The full v2.0.0 archive includes the workflow, pretrained GBR and detailed reference results, including trial histories. The GitHub release also provides individual downloads for the dataset, pretrained model and reference results.

Run commands from the directory containing `predict.py`. In the GitHub-generated source archive for the v2.0.0 tag, this is the `v2/` directory. Earlier versions and their supporting files are available in [Releases](https://github.com/sdnucz/BTD-EmisPred/releases).
