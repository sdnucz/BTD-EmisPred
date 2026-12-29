"""Compute TreeSHAP values in nm from structures using the final GBR."""
from predict import HOME, selected, matrix
import json
import joblib
import numpy as np
import pandas as pd
import shap


def explain():
    spec = json.loads((HOME/'selected.json').read_text())['final']
    data = pd.read_csv(HOME/'split.csv').query('fold >= 0')
    ext = pd.read_csv(HOME/'external13.csv').set_index('record_id')
    rows = pd.concat([data, ext])
    x = selected(matrix(rows)[0], spec)
    model = joblib.load(HOME/'model.joblib')
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(x)
    base = float(np.ravel(explainer.expected_value)[0])
    np.testing.assert_allclose(base + values.sum(axis=1), model.predict(x), atol=1e-7, rtol=0)
    print('SHAP baseline (nm)', base)
    return pd.DataFrame(values, index=rows.index, columns=spec['columns'])


if __name__ == '__main__':
    explain().to_csv('SHAP_recomputed.csv',mode='x')
