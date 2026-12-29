"""Read-only J80 checks on the 817 development records. No model fitting.
Run after all jobs finish in the same environment. Writes audit.json only on success.
"""
import os
import sys
import json
import hashlib
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run without -O to enable audit checks.")
sys.dont_write_bytecode = True
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from threadpoolctl import threadpool_limits
from m71 import screen

ROOT = Path(__file__).resolve().parent
ORDER = ('XGB', 'CAT', 'LGBM', 'RF', 'GBR', 'KNN', 'KRR', 'SVR')
SOLVENT = ['ET30', 'Catalan_SP', 'Catalan_SdP', 'Catalan_SA', 'Catalan_SB']
ESTIMATORS = dict(XGB='XGBRegressor', CAT='CatBoostRegressor', LGBM='LGBMRegressor',
                  RF='RandomForestRegressor', GBR='GradientBoostingRegressor',
                  KNN='KNeighborsRegressor', KRR='KernelRidge', SVR='SVR')
LOSS_KEYS = dict(XGB='objective', CAT='loss_function', LGBM='objective',
                 RF='criterion', GBR='loss')
SEEDS = (None, 12, 22, 32, 42)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=1e-12, equal_nan=False)


def inputs():
    cfg = read(ROOT/'config.json')
    assert cfg['seed'] == 2 and cfg['n_trials'] == 100
    assert tuple(cfg['repeats']) == SEEDS and cfg['max_review'] == 10 and cfg['rmse_ratio'] == 1.05
    assert set(ORDER) <= set(cfg['search_spaces'])
    assert tuple(cfg['order']) == ORDER and cfg['inner_folds'] == 3 and cfg['outer_folds'] == 10
    frozen = read(ROOT/'Frozen_Partitions.json')
    assert frozen['outer_order'] == [f'outer/{i:02d}' for i in range(10)]
    frozen['repeated'] = read(ROOT/'repeated.json')
    assert set(frozen['repeated']) == {f'fold{i:02d}' for i in range(1,11)} | {'final'}
    index = pd.read_csv(ROOT/'split.csv', usecols=['SMILES','fold'])
    assert len(index) == 1012 and not index.isna().any().any()
    sm, fold = index.SMILES.to_numpy(), index.fold.to_numpy()
    dev, hold = np.flatnonzero(fold >= 0), np.flatnonzero(fold < 0)
    assert len(dev) == 817 and len(hold) == 195 and set(fold[dev]) == set(range(10))
    assert set(sm[dev]).isdisjoint(sm[hold])
    assert frozen['holdout']['fit_record_ids'] == dev.tolist()
    assert frozen['holdout']['valid_record_ids'] == hold.tolist()
    # Skip holdout lines before parsing the label column.
    y = np.full(len(index), np.nan)
    y[dev] = pd.read_csv(ROOT/'split.csv', usecols=['y_nm'], skiprows=(hold+1).tolist()).y_nm.to_numpy()
    assert np.isfinite(y[dev]).all() and (y[dev] > 0).all() and np.isnan(y[hold]).all()
    assert (y >= 1000).sum() == 108 and (y >= 1100).sum() == 32
    cols = pd.Index(read(ROOT/'columns.json'))
    assert len(cols) == 2545 and cols.is_unique and cols[-5:].tolist() == SOLVENT
    with np.load(ROOT/'data.npz', allow_pickle=False) as data:
        assert data['X'].shape == (1012,2540) and data['cf'].shape == (1012,5)
        x = np.column_stack((data['X'],data['cf']))
    return cfg, frozen, sm, fold, dev, y, cols, x


def scope(i, frozen, sm, fold, dev, y, x):
    final = i == 10
    ctx = frozen['contexts']['final' if final else frozen['outer_order'][i]]
    a = dev[fold[dev] != i]
    b = dev[fold[dev] == i]
    assert ctx['partition']['fit_record_ids'] == a.tolist()
    if final:
        assert not b.size and ctx['partition'] == frozen['holdout']
    else:
        assert ctx['partition']['valid_record_ids'] == b.tolist()
    assert len(ctx['inner']) == 3
    # Reconstruct the four extra rounds on this parent training side alone.
    repeated = frozen['repeated']['final' if final else f'fold{i+1:02d}']
    assert len(repeated) == len(SEEDS)
    groups = pd.Series(y[a],index=sm[a]).groupby(level=0,sort=False).mean()
    labels = pd.qcut(groups.reset_index(drop=True),q=5,duplicates='drop').astype(str)
    expected, targets, signatures = [], [], set()
    for seed, saved in zip(SEEDS,repeated):
        if seed is None:
            splits = [(np.asarray(p['fit_record_ids']),np.asarray(p['valid_record_ids']))
                      for p in ctx['inner']]
        else:
            splitter = StratifiedKFold(3,shuffle=True,random_state=seed)
            splits = [(a[np.isin(sm[a],groups.index[u])],a[np.isin(sm[a],groups.index[v])])
                      for u,v in splitter.split(groups,labels)]
        assert len(saved) == len(splits) == 3
        for p,(train,valid) in zip(saved,splits):
            assert p['train'] == train.tolist() and p['valid'] == valid.tolist()
            np.testing.assert_array_equal(np.sort(np.r_[train,valid]),a)
        inner_ids = np.concatenate([v for _,v in splits])
        np.testing.assert_array_equal(np.sort(inner_ids),a)
        signatures.add(tuple(sorted(tuple(v) for _,v in splits)))
        expected.extend(splits)
        targets.append(y[inner_ids])
    assert len(signatures) == len(SEEDS)
    expected.append((a,b))
    checks = []
    for train,valid in expected:
        assert not set(sm[train]).intersection(sm[valid])
        assert np.isfinite(y[train]).all() and np.isfinite(y[valid]).all()
        # Share only the M71 numerical screening routine. No ranker or trained model here.
        med, _, pool, _ = screen(x[train], y[train], sm[train], np.arange(len(train)))
        assert len(pool) >= 130 and np.isfinite(med).all()
        nir = y[train] >= 1000
        counts = [(len(train),int(nir.sum()))]
        splitter = StratifiedGroupKFold(3,shuffle=True,random_state=42)
        for tr,va in splitter.split(train,nir,sm[train]):
            assert set(sm[train[tr]]).isdisjoint(sm[train[va]])
            n = int(nir[tr].sum())
            counts.extend([(len(tr),n),(n,n)])
        checks.append((train.tolist(),valid.tolist(),set(pool),med,counts))
    return checks, np.asarray(targets), b


def check_parts(parts, algo, checks, cols, x):
    assert len(parts) == len(checks) == 16
    for p, (train,valid,pool,med,counts) in zip(parts,checks):
        assert p['ranker'] == algo and p['train'] == train and p['valid'] == valid
        c = cols.get_indexer(p['cols'])
        assert c.min() >= 0 and len(c) == len(set(c)) == 135
        assert p['cols'][-5:] == SOLVENT and set(c[:130]) <= pool
        assert np.shape(p['medians']) == (135,)
        close(p['medians'],med[c])
        close(p['medians'],np.nanmedian(x[np.ix_(train,c)],axis=0))
        calls = np.asarray(p['calls'])
        assert calls.shape == (7,4) and np.issubdtype(calls.dtype,np.integer)
        np.testing.assert_array_equal(calls[:,:2],counts)
        assert calls[0,2] == len(pool) and (calls[:,2] > 0).all()
        assert (calls[1:,2] <= round(0.7*len(pool))).all()
        np.testing.assert_array_equal(calls[1::2,2],calls[2::2,2])
        assert (calls[:,3] >= 0).all() and (calls[:,3] <= calls[:,2]).all()


def check_params(params, space):
    assert set(space) <= set(params)
    for k, spec in space.items():
        value = params[k]
        if not isinstance(spec,dict):
            assert value == spec, k
        elif spec['kind'] == 'categorical':
            assert any(type(value) is type(v) and value == v for v in spec['choices']), k
        else:
            assert spec['kind'] in ('int','float') and type(value) in (float,int)
            assert spec['low'] <= value <= spec['high'], k
            if spec['kind'] == 'int':
                assert type(value) is int and (value-spec['low']) % spec.get('step',1) == 0, k
            elif spec.get('step'):
                step = (value-spec['low']) / spec['step']
                close(step,round(step))


def check_errors(r):
    short,nir = r['short_MAE'],r['nir_MAE']
    rmse = np.asarray(r['rmse'])
    assert rmse.shape == (3,) and np.isfinite(rmse).all() and min(rmse) >= 0
    assert np.isfinite([short,nir]).all() and min(short,nir) >= 0
    close(r['mean_RMSE'],rmse.mean())
    return (20*short+80*nir)/100


def check_search(trials, cfg, algo, n, cap=None):
    assert len(trials) == n and [r['trial'] for r in trials] == list(range(n))
    done = []
    for r in trials:
        assert r['state'] in ('COMPLETE','PRUNED') and isinstance(r['params'],dict)
        check_params(r['params'],cfg['search_spaces'][algo])
        assert r['loss_name'] in cfg['losses'][algo]
        assert type(r['weight']) in (int,float) and r['weight'] in cfg['weights'][algo]
        if algo in LOSS_KEYS:
            assert r['params'][LOSS_KEYS[algo]] == r['loss_name']
        if algo == 'LGBM':
            assert r['params']['alpha'] == 160 and r['weight'] == 2
        if r['state'] == 'PRUNED':
            assert r.get('reason') and 'score' not in r, r['trial']
            continue
        j80 = check_errors(r)
        close(r['score'],r['mean_RMSE'] if cap is None else j80)
        assert r['feasible'] == (cap is None or r['mean_RMSE'] <= cap)
        done.append(r)
    eligible = sorted((r for r in done if r['feasible']),key=lambda r:(r['score'],r['trial']))
    return eligible[:10],len(done)


def check_review(rows, finalists, cap=None):
    assert [r['trial'] for r in rows] == [f['trial'] for f in finalists]
    good = []
    for r,first in zip(rows,finalists):
        if r['state'] == 'PRUNED':
            assert r.get('reason') and 'score' not in r
            continue
        assert r['state'] == 'COMPLETE' and len(r['repeats']) == 5
        rounds = r['repeats']
        for key in ('short_MAE','nir_MAE','mean_RMSE','rmse'):
            close(rounds[0][key],first[key])
        rmse = np.array([m['mean_RMSE'] for m in rounds])
        j80 = np.array([check_errors(m) for m in rounds])
        close([m['j80'] for m in rounds],j80)
        scores = rmse if cap is None else j80
        close([r['mean_RMSE'],r['score'],r['std']],[rmse.mean(),scores.mean(),scores.std(ddof=1)])
        assert r['feasible'] == (cap is None or rmse.mean() <= cap)
        if r['feasible']:
            good.append(r)
    return sorted(good,key=lambda r:(r['score'],r['std'],r['trial']))


def check_trials(obj, cfg, target, smoke=False):
    algo = obj['algorithm']
    n = 1 if smoke else 100
    a,na = check_search(obj['a_trials'],cfg,algo,n)
    assert a
    h = check_review(obj['a_review'],a)
    assert h
    cap,cap2 = 1.05*a[0]['mean_RMSE'],1.05*h[0]['mean_RMSE']
    close([obj['cap'],obj['cap2']],[cap,cap2])
    finalists,nj = check_search(obj['trials'],cfg,algo,n,cap)
    j = check_review(obj['review'],finalists,cap2)
    best = j[0] if j else h[0]
    assert obj['source'] == ('J80' if j else 'H') and obj['best_trial'] == best['trial']

    # Recompute predictions' metrics in each separate round. Even an H fallback
    # is compared to other algorithms by its weighted error, never by RMSE.
    pred = np.asarray(obj['inner_prediction'],dtype=float)
    assert pred.shape == target.shape and pred.shape[0] == 5 and np.isfinite(pred).all()
    scores = []
    for i,(expected,actual,row) in enumerate(zip(target,pred,best['repeats'])):
        err = actual-expected
        sizes = [len(p['valid']) for p in obj['parts'][3*i:3*i+3]]
        assert len(sizes)==3 and sum(sizes)==len(err)
        close(row['rmse'],[np.sqrt(np.mean(e**2)) for e in np.split(err,np.cumsum(sizes)[:-1])])
        nir = expected>=1000
        short,long = abs(err[~nir]).mean(),abs(err[nir]).mean()
        close([short,long],[row['short_MAE'],row['nir_MAE']])
        scores.append(0.2*short+0.8*long)
    score = float(np.mean(scores))
    close(obj['score'],score)
    return dict(score=obj['score'],source=obj['source'],best_trial=best['trial'],
                complete=na+nj,pruned=2*n-na-nj,inner_n=pred.size,
                a_complete=na,j80_complete=nj,a_reviewed=len(a),j80_reviewed=len(finalists),
                review_pruned=sum(r['state']=='PRUNED' for r in obj['a_review']+obj['review']),
                inner_score_diff=abs(score-obj['score']))


def check_model(path, algo, part, cols, x, obj):
    # Load only trusted models produced by this run. No predict or fit.
    assert path.is_file() and path.stat().st_size > 0
    model = joblib.load(path)
    count = len(model.feature_names_) if algo == 'CAT' else model.n_features_in_
    assert count == 135 and callable(model.predict)
    estimator = model
    if algo in ('KNN','KRR','SVR'):
        assert len(model.steps) == 2 and type(model[0]).__name__ == 'StandardScaler'
        raw = x[np.ix_(part['train'],cols.get_indexer(part['cols']))]
        filled = np.where(np.isnan(raw),part['medians'],raw)
        assert int(model[0].n_samples_seen_) == len(filled)
        close(model[0].mean_,filled.mean(axis=0))
        estimator = model[-1]
    assert type(estimator).__name__ == ESTIMATORS[algo]
    history = obj['trials'] if obj['source']=='J80' else obj['a_trials']
    params = estimator.get_params()
    for key,value in history[obj['best_trial']]['params'].items():
        assert params[key] == value, (algo,key)
    if algo in LOSS_KEYS:
        assert params['random_seed' if algo=='CAT' else 'random_state'] == 2
    return dict(type=type(estimator).__name__,features=135,sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def audit():
    cfg,frozen,sm,fold,dev,y,cols,x = inputs()
    winners, runs, models = {}, {}, {}
    coverage = {k:[] for k in ORDER}
    for i in range(11):
        name = f'fold{i+1:02d}' if i<10 else 'final'
        checks,target,valid = scope(i,frozen,sm,fold,dev,y,x)
        runs[name] = {}
        for algo in ORDER:
            folder = ROOT/'results'/name/algo
            obj = read(folder/'result.json')
            try:
                assert obj['context'] == name and obj['algorithm'] == algo
                assert obj['thread_limit']==1 and all(n==1 for n in obj['pools'].values())
                assert np.isfinite(obj['seconds']) and obj['seconds'] > 0
                check_parts(obj['parts'],algo,checks,cols,x)
                stats = check_trials(obj,cfg,target)
                if (folder/'progress.json').is_file():
                    progress = read(folder/'progress.json')
                    assert progress['n'] == 200 and progress['pruned'] == stats['pruned']
                    assert 0 <= progress['seconds'] <= obj['seconds']
                pred = np.asarray(obj['predictions'],dtype=float)
                assert pred.shape == valid.shape and np.isfinite(pred).all()
                if i == 10:
                    models[algo] = check_model(folder/'model.joblib',algo,obj['parts'][-1],cols,x,obj)
                else:
                    coverage[algo].extend(valid.tolist())
                digest = hashlib.sha256((folder/'result.json').read_bytes()).hexdigest()
                runs[name][algo] = dict(stats,outer_n=len(valid),seconds=obj['seconds'],sha256=digest)
            except Exception as exc:
                raise RuntimeError(f'Audit failed in {name}/{algo}') from exc
        # Outer predictions and labels never enter this decision. min preserves tie order.
        winners[name] = min(ORDER,key=lambda k:runs[name][k]['score'])
        print(name,'verified',winners[name],flush=True)
    for ids in coverage.values():
        np.testing.assert_array_equal(sorted(ids),dev)
    stats = [z for group in runs.values() for z in group.values()]
    assert len(stats) == 88 and len(models) == 8
    report = dict(winners=winners,tie_order=ORDER,models=models,runs=runs,
                  development_n=len(dev),nir_n=108,verified_parts=16*len(stats),
                  fallbacks=[[name,k] for name,group in runs.items() for k,z in group.items() if z['source']=='H'],
                  a_reviewed=sum(z['a_reviewed'] for z in stats),j80_reviewed=sum(z['j80_reviewed'] for z in stats),
                  review_pruned=sum(z['review_pruned'] for z in stats),
                  complete=sum(z['complete'] for z in stats),pruned=sum(z['pruned'] for z in stats),
                  max_inner_score_diff=max(z['inner_score_diff'] for z in stats),
                  outer_predictions=sum(z['outer_n'] for z in stats),
                  scope='Checks both searches, both caps, all shortlisted scores and five rounds of winning predictions. No refits or outer rescoring.')
    assert report['complete']+report['pruned'] == 17600 and report['outer_predictions'] == 817*8
    path = ROOT/'audit.json'
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(path)
    print(json.dumps(winners),flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        audit()
