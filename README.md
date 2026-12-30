# BTD-EmisPred v2.0.0

[Download v2.0.0](https://github.com/sdnucz/BTD-EmisPred/releases/tag/v2.0.0)  /  [Zenodo DOI 10.5281/zenodo.25751182](https://doi.org/10.5281/zenodo.25751182)  /  [Ablation studies](https://github.com/sdnucz/BTD-EmisPred/releases/tag/v2.0.0-ablations)

## Quick start

Run these commands with Python 3.12 in the directory containing `predict.py`. Use the root of the main branch, the extracted full bundle, or `v2/` in the GitHub-generated v2.0.0 source archive. On macOS, install libomp with `brew install libomp` or use the bundled runtime below. Load only trusted models and keep assertions enabled.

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

Use `SMILES` and `Solvent` columns. Choose solvent labels from `solvent.csv` (e.g. TOL for toluene). Use new output filenames for prediction and explanation.

## Verification and output

verify_results.py checks the saved GBR, splits, winner consistency, reference metrics, similarity and additive SHAP reconstruction. refit.py regenerates descriptors and refits the ten selected outer models and final GBR using selected.json, including fold-specific medians, column order and parameters. The numerical tolerance is 1e-6 nm in the reference environment. explain.py recomputes TreeSHAP for the development and external records. generate_figures.py produces validation and importance PDFs from reference data.

## Fresh model selection

```sh
python reproduce.py --smoke --output smoke
python reproduce.py --output new_run --jobs 2
```

Use a new output directory for each run. Smoke mode runs the first outer GBR partition with one trial per objective. Full mode schedules 88 single-threaded studies in pairs of objectives (11 contexts × 8 algorithms × 200 trials = 17,600 attempts). The jobs option controls concurrent processes. Each output directory contains its own code and data. Full mode writes results, audit.json, lock.json and report. Inference and refitting use the archived feature lists in `selected.json`. Each fresh search selects features and parameters within the training folds. The reference run used macOS and seed 2.

## Input files

`nir2_emission_dataset.csv` contains structures, measurements, source identifiers and DOIs. Match rows to `split.csv` by position. Fold −1 identifies 195 held-out records and folds 0–9 identify 817 development records. `Frozen_Partitions.json` and `repeated.json` contain zero-based partition indices. `external13.csv` contains 13 prediction examples.

## Reference tables

The reference folder preserves the study's UTF-8 headers. 开发集817条折外预测 contains outer predictions, 留出195条预测 contains holdout predictions, 外部13逐分子预测 contains external predictions. 八选一 is the selected procedure, 入选算法 the winner and GBR the fixed-algorithm column. 各波段指标 reports pooled metrics by measured emission band. 各折指标 gives fold metrics. 内层选模, 各折和最终参数 and 约束核验 describe inner selection, parameters and constraints. SI13.csv contains the external SMILES, predictions, nearest neighbours and absolute percentage errors. train_fit.csv contains training fits. SHAP_nm.csv follows development records then external records. Morgan_alternatives.csv records fingerprint collisions.
