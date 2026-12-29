"""Replay the selected outer estimators and final GBR using archived inputs and parameters."""
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from models import fit, predict
from features import HOME, matrix
from predict import selected


def replay():
    specs = json.loads((HOME/'selected.json').read_text())
    d = pd.read_csv(HOME/'split.csv')
    ext = pd.read_csv(HOME/'external13.csv')
    x, _ = matrix(d)
    xe, _ = matrix(ext)
    y = d.y_nm.to_numpy()
    dev = d.fold.to_numpy() >= 0
    out = np.full(len(d), np.nan)
    for i in range(11):
        ctx = 'final' if i == 10 else f'fold{i+1:02d}'
        spec = specs[ctx]
        alg = spec['algorithm']
        val = ~dev if i == 10 else d.fold.to_numpy() == i
        tr = dev & ~val
        z = selected(x, spec)
        model = fit(alg, spec['params'], spec['weight'], z[tr], y[tr], 2)
        out[val] = predict(model, alg, z[val])
        if i == 10:
            predictions = predict(model, alg, selected(xe, spec))
        print(ctx, alg, len(out[val]), flush=True)
    for mask, name in [(dev,'开发集817条折外预测'), (~dev,'留出195条预测')]:
        ref = pd.read_csv(HOME/'reference'/f'{name}.csv')
        np.testing.assert_allclose(out[mask], ref['八选一'], atol=1e-6, rtol=0)
    np.testing.assert_allclose(predictions, pd.read_csv(HOME/'reference/SI13.csv').GBR, atol=1e-6, rtol=0)
    print('Passed 817 OOF, 195 holdout and 13 external predictions.')


if __name__ == '__main__':
    with threadpool_limits(1):
        replay()
