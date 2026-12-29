"""Predict from a CSV with SMILES and Solvent columns."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from features import HOME, matrix, NAMES


def selected(x, spec):
    ids = pd.Index(NAMES).get_indexer(spec['columns'])
    if len(ids) != 135 or min(ids) < 0:
        raise ValueError("Invalid feature list")
    z = x[:, ids]
    return np.where(np.isnan(z), spec['medians'], z)


def predict(frame):
    spec = json.loads((HOME/'selected.json').read_text())['final']
    x, _ = matrix(frame)
    model = joblib.load(HOME/'model.joblib')
    return model.predict(selected(x, spec))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--input', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    frame = pd.read_csv(args.input)
    frame['predicted_nm'] = predict(frame)
    frame.to_csv(args.output, index=False, mode='x')
