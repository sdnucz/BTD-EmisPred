"""One training partition, one algorithm, independent A/H and J80 searches."""
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, optuna, joblib
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits,threadpool_info
from models import select,fit,predict,draw
import m71
from frozen_partitions import load_frozen

optuna.logging.set_verbosity(optuna.logging.ERROR)
NUMERICAL = (ConvergenceWarning,FloatingPointError,np.linalg.LinAlgError)

def read(path):
    return json.loads(Path(path).read_text())

def save(path,v):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(v,ensure_ascii=False,allow_nan=False))
    tmp.replace(path)

def log(*msg):
    print(time.strftime('%F %T'),*msg,flush=True)

def metrics(pred,blocks):
    y=np.concatenate([d[3] for d in blocks])
    delta=pred-y
    rmse=[float(np.sqrt(np.mean(e**2))) for e in np.split(delta,np.cumsum([len(d[3]) for d in blocks])[:-1])]
    nir=y>=1000
    assert len(rmse)==3 and nir.any() and (~nir).any() and np.isfinite(delta).all()
    short=float(np.abs(delta[~nir]).mean())
    long=float(np.abs(delta[nir]).mean())
    return dict(short_MAE=short,nir_MAE=long,mean_RMSE=float(np.mean(rmse)),rmse=rmse,j80=(20*short+80*long)/100)

def run(ctx,alg,smoke=False):
    assert __debug__ and os.environ['VECLIB_MAXIMUM_THREADS']=='1'
    assert all(lib['num_threads']==1 for lib in threadpool_info())
    t0=time.monotonic()
    cfg=read('config.json')
    assert cfg['seed']==2 and cfg['n_trials']==100 and alg in cfg['order']
    assert cfg['repeats']==[None,12,22,32,42] and cfg['max_review']==10 and cfg['rmse_ratio']==1.05
    assert Path('data.npz').exists()
    base=Path('probe' if smoke else 'results')/ctx/alg
    base.mkdir(parents=True,exist_ok=True)
    if (base/'result.json').exists():
        log(ctx,alg,'already complete')
        return
    raw=pd.read_csv('split.csv',usecols=['SMILES','fold'])
    sm=raw.SMILES.to_numpy()
    dev=np.flatnonzero(raw.fold>=0)
    hold=np.flatnonzero(raw.fold<0)
    y=np.full(len(raw),np.nan)
    y[dev]=pd.read_csv('split.csv',usecols=['y_nm'],skiprows=(hold+1).tolist()).y_nm.to_numpy()
    assert len(dev)==817 and (y>=1000).sum()==108 and np.isnan(y[hold]).all()
    frozen=load_frozen('Frozen_Partitions.json','nir2_emission_dataset.csv',sm.tolist(),cfg)
    i=10 if ctx=='final' else int(ctx[4:])-1
    c=frozen['contexts']['final' if i==10 else frozen['outer_order'][i]]
    with np.load('data.npz') as mat:
        x=np.column_stack([mat['X'],mat['cf']])
    rounds=read('repeated.json')[ctx]
    parent=dev[raw.fold.values[dev]!=i]
    valid=dev[raw.fold.values[dev]==i]
    assert c['partition']['fit_record_ids']==parent.tolist()
    assert len(rounds)==5 and rounds[0]==[dict(train=p['fit_record_ids'],valid=p['valid_record_ids']) for p in c['inner']]
    parts=[]
    def design(a,b):
        assert np.isfinite(y[a]).all() and np.isfinite(y[b]).all() and not set(sm[a])&set(sm[b])
        ids,med,calls=select(alg,x,y,sm,a)
        assert np.isfinite(med).all()
        z=m71.values(x,ids,med)
        parts.append(dict(train=a.tolist(),valid=b.tolist(),cols=m71.NAMES[ids].tolist(),medians=med.tolist(),ranker=alg,calls=calls))
        return z[a],y[a],z[b],y[b]
    blocks=[]
    for rr in rounds:
        assert len(rr)==3 and sorted(j for p in rr for j in p['valid'])==parent.tolist()
        assert all(sorted(p['train']+p['valid'])==parent.tolist() for p in rr)
        blocks.append([design(np.array(p['train']),np.array(p['valid'])) for p in rr])
    outer=design(parent,valid)
    assert len(parts)==16
    log(ctx,alg,'features',round(time.monotonic()-t0,2))
    n=1 if smoke else cfg['n_trials']
    count=pruned=0
    cache={}
    def progress(stage,reviewed=0):
        elapsed=round(time.monotonic()-t0,2)
        save(base/'progress.json',dict(n=count,stage=stage,reviewed=reviewed,seconds=elapsed,pruned=pruned))
        log(ctx,alg,stage,count,reviewed,elapsed)
    def evaluate(row,r):
        # Identical fits recur in A and J80, notably the seeded startup trials.
        # The cache is process-local to one algorithm, one context and one round.
        key=(r,row['weight'],json.dumps(row['params'],sort_keys=True))
        if key not in cache:
            preds=[]
            for j,(u,t,v,_) in enumerate(blocks[r]):
                model=fit(alg,row['params'],row['weight'],u,t,2+j)
                preds.append(predict(model,alg,v))
            p=np.concatenate(preds)
            cache[key]=(metrics(p,blocks[r]),p)
        return cache[key]
    def search(cap=None):
        nonlocal count,pruned
        arm='A' if cap is None else 'J80'
        options={} if cap is None else dict(constraints_func=lambda t:(t.user_attrs['excess'],))
        study=optuna.create_study(direction='minimize',sampler=optuna.samplers.TPESampler(seed=2,**options))
        rows=[]
        def objective(trial):
            nonlocal count,pruned
            par,w,l=draw(trial,alg,cfg)
            row=dict(trial=trial.number,params=par,weight=w,loss_name=l)
            rows.append(row)
            count+=1
            try:
                m,_=evaluate(row,0)
            except NUMERICAL as exc:
                pruned+=1
                row.update(state='PRUNED',reason=type(exc).__name__+' '+str(exc))
                if cap is not None:trial.set_user_attr('excess',float('inf'))
                raise optuna.TrialPruned(str(exc))
            if cap is not None:trial.set_user_attr('excess',m['mean_RMSE']-cap)
            row.update(**m,state='COMPLETE',score=m['mean_RMSE'] if cap is None else m['j80'],
                       feasible=cap is None or m['mean_RMSE']<=cap)
            return row['score']
        def step(study,trial):
            if trial.number==0 or (trial.number+1)%5==0:progress(arm)
        study.optimize(objective,n_trials=n,n_jobs=1,callbacks=[step])
        assert len(rows)==n
        return rows
    def review(rows,cap=None):
        arm='H' if cap is None else 'J80-review'
        top=sorted((t for t in rows if t.get('feasible')),key=lambda z:(z['score'],z['trial']))[:cfg['max_review']]
        rv=[]
        for row in top:
            try:
                ms=[evaluate(row,r)[0] for r in range(5)]
            except NUMERICAL as exc:
                rv.append(dict(trial=row['trial'],state='PRUNED',reason=type(exc).__name__+' '+str(exc)))
            else:
                rm=float(np.mean([m['mean_RMSE'] for m in ms]))
                vals=np.array([m['mean_RMSE' if cap is None else 'j80'] for m in ms])
                rv.append(dict(trial=row['trial'],state='COMPLETE',repeats=ms,score=float(vals.mean()),
                               std=float(vals.std(ddof=1)),mean_RMSE=rm,feasible=cap is None or rm<=cap))
            progress(arm,len(rv))
        good=sorted((t for t in rv if t.get('feasible')),key=lambda z:(z['score'],z['std'],z['trial']))
        return rv,good
    a_trials=search()
    cap=cfg['rmse_ratio']*min(r['mean_RMSE'] for r in a_trials if r.get('feasible'))
    a_review,h=review(a_trials)
    if not h:raise ValueError('No valid five-round RMSE baseline')
    cap2=cfg['rmse_ratio']*h[0]['mean_RMSE']
    trials=search(cap)
    reviewed,good=review(trials,cap2)
    chosen=(good or h)[0]
    source='J80' if good else 'H'
    best=(trials if good else a_trials)[chosen['trial']]
    score=float(np.mean([m['j80'] for m in chosen['repeats']]))
    ip=[evaluate(best,r)[1].tolist() for r in range(5)]
    u,t,v,_=outer
    model=fit(alg,best['params'],best['weight'],u,t,2)
    if ctx=='final':
        assert not len(v)
        joblib.dump(model,base/'model.joblib',compress=2)
        np.testing.assert_allclose(predict(model,alg,u),predict(joblib.load(base/'model.joblib'),alg,u),atol=1e-8,rtol=0)
        if alg=='LGBM':model.booster_.save_model(str(base/'booster.txt'))
        preds=[]
    else:
        preds=predict(model,alg,v).tolist()
    progress('done',len(reviewed))
    save(base/'result.json',dict(context=ctx,algorithm=alg,parts=parts,a_trials=a_trials,a_review=a_review,
        trials=trials,review=reviewed,cap=cap,cap2=cap2,source=source,
        best_trial=best['trial'],score=score,inner_prediction=ip,predictions=preds,
        seconds=round(time.monotonic()-t0,2),thread_limit=1,
        pools={lib['prefix']:lib['num_threads'] for lib in threadpool_info()}))
    log(ctx,alg,'DONE',count,source,best['trial'],score,round(time.monotonic()-t0,2))

if __name__=='__main__':
    with threadpool_limits(limits=1):
        run(sys.argv[1],sys.argv[2],'--probe' in sys.argv)
