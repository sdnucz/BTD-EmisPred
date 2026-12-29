"""M71 selection with a per-algorithm importance callback."""
import argparse
import json
import os
for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[variable]='1'
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedGroupKFold
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
from features import HOME, NAMES, matrix

COMMON = dict(objective='huber', min_child_samples=4, subsample=.88, subsample_freq=1,
              colsample_bytree=.5, reg_lambda=.5, reg_alpha=0., min_split_gain=0.,
              n_jobs=1, verbosity=-1, deterministic=True, force_col_wise=True)
RANK = dict(COMMON,n_estimators=36,learning_rate=.09,max_depth=4,num_leaves=15,alpha=80.)
FINAL = dict(COMMON,n_estimators=170,learning_rate=.065,max_depth=5,num_leaves=24,alpha=160.)
SEEDS = list(range(10))

def train(x,y,seed,ranking=False):
    weight=np.where(y>=1000,4. if ranking else 2.,1.)
    return lgb.LGBMRegressor(**(RANK if ranking else FINAL),random_state=seed).fit(
        x,y,sample_weight=weight/weight.mean()).booster_

def centered(x):
    x=x-x.mean(0)
    return x/np.maximum(np.linalg.norm(x,axis=0),1e-12)

def screen(x,y,sm,a):
    med=np.nanmedian(x[a],axis=0)
    assert np.isfinite(med).all()
    z=np.where(np.isnan(x),med,x)
    _,first=np.unique(sm[a],return_index=True)
    distinct=z[a[first],:2540]
    ok=(np.isnan(x[a,:2540]).mean(0)<=.25)
    ok &= ((distinct>distinct.min(0)).sum(0)>=3) & ((distinct<distinct.max(0)).sum(0)>=3)
    cols=np.flatnonzero(ok)
    scaled=centered(distinct[:,cols])
    corr=np.abs(scaled.T@scaled)
    keep=np.ones(len(cols),bool)
    for j in range(len(cols)):
        if keep[j]:
            keep[j+1:] &= corr[j,j+1:]<.95
    reduced=cols[keep]
    fp=reduced[reduced<2048]
    other=reduced[reduced>=2048]
    t=y[a]
    ranges=[t>0,t>=1000,(t>=1000)&(t<1100),t>=1100]
    groups=[]
    for mask,k in zip(ranges,[48,48,16,16]):
        assert mask.any()
        scores=abs(centered(t[mask])@centered(z[np.ix_(a[mask],fp)]))
        # Tie-break by the original Morgan bit ID after removing sub-precision noise.
        groups.append(fp[np.lexsort((fp,-np.round(scores,12)))[:k]])
    pool=np.unique(np.concatenate([other]+groups))
    return med,z,pool,dict(quality=cols,reduced=reduced,groups=groups)

def gain(z,y,a,q):
    return train(z[np.ix_(a,q)],y[a],2,ranking=True).feature_importance('gain')

def select(x,y,sm,a,importance=gain):
    med,z,c,info=screen(x,y,sm,a)
    g=importance(z,y,a,c)
    short=np.sort(c[np.argsort(-g,kind='stable')[:round(.70*len(c))]])
    ranks=np.zeros((3,2540))
    sub=[]
    splitter=StratifiedGroupKFold(3,shuffle=True,random_state=42)
    for j,(fit,val) in enumerate(splitter.split(a,y[a]>=1000,sm[a])):
        aa=a[fit]
        assert not set(sm[aa]).intersection(sm[a[val]])
        _,zz,local,_=screen(x,y,sm,aa)
        q=np.intersect1d(local,short)
        full=importance(zz,y,aa,q)
        nir=importance(zz,y,aa[y[aa]>=1000],q)
        score=.7*full/max(full.sum(),1e-12)+.3*nir/max(nir.sum(),1e-12)
        ranks[j,q[np.argsort(-score,kind='stable')]]=1-np.arange(len(q))/len(q)
        ranks[j,q[score<=0]]=0
        sub.append([len(aa),int((y[aa]>=1000).sum()),len(q),int((score>0).sum())])
    avg=ranks.mean(0)
    chosen=short[np.argsort(-avg[short],kind='stable')[:130]]
    ordered=np.r_[chosen,np.arange(2540,2545)]
    info.update(pool=c,first=g,short=short,sub=sub,ranks=ranks,avg=avg)
    return ordered,med[ordered],info

def values(x,c,med):
    return np.where(np.isnan(x[:,c]),med,x[:,c])

