"""Algorithm-specific selectors and estimators for the J80 study."""
import warnings
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.exceptions import ConvergenceWarning
from catboost import CatBoostRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from draw import draw_parameters
import m71
from scipy.spatial.distance import cdist

KERNELS={'SVR':SVR,'KRR':KernelRidge,'KNN':KNeighborsRegressor}
TREES={'CAT':CatBoostRegressor,'XGB':XGBRegressor,'RF':RandomForestRegressor,'GBR':GradientBoostingRegressor,'LGBM':LGBMRegressor}
# Fixed low-cost feature-ranking models, separate from the search for the predictive estimator.
RANK={
 'LGBM':(m71.RANK,4),
 'GBR':(dict(n_estimators=36,max_depth=3,learning_rate=.09,max_features=.5,min_samples_leaf=2,subsample=.88,loss='huber',alpha=.9),4),
 'RF':(dict(n_estimators=36,max_features=.60,max_depth=30,min_samples_leaf=1,bootstrap=False,n_jobs=1),1),
 'CAT':(dict(iterations=36,learning_rate=.105,depth=5,l2_leaf_reg=2,loss_function='RMSE',thread_count=1,verbose=False,allow_writing_files=False),8),
 'XGB':(dict(n_estimators=36,learning_rate=.065,max_depth=5,subsample=.85,colsample_bytree=.8,min_child_weight=1,reg_lambda=2,tree_method='hist',n_jobs=1,verbosity=0),4),
 'SVR':(dict(kernel='rbf',C=541.5548,epsilon=.3277,gamma=.00325543),8),
 'KRR':(dict(kernel='laplacian',gamma=.006,alpha=.08),4),
 'KNN':(dict(n_neighbors=4,metric='manhattan',weights='distance',n_jobs=1),1)
}

def draw(t,alg,cfg):
    params=draw_parameters(t,cfg['search_spaces'][alg])
    def choice(key,options):
        return options[0] if len(options)==1 else t.suggest_categorical(key,options)
    loss=choice('training_loss',cfg['losses'][alg])
    weight=choice('nir_weight',cfg['weights'][alg])
    if alg=='LGBM':
        params={**m71.FINAL,**params}
        assert params['objective']==loss=='huber' and params['alpha']==160 and weight==2
    elif alg=='XGB':
        params.update(n_jobs=1,objective=loss,verbosity=0,tree_method='hist')
    elif alg=='CAT':
        params.update(thread_count=1,loss_function=loss,verbose=False,allow_writing_files=False,task_type='CPU')
    elif alg=='RF':
        params.update(n_jobs=1,criterion=loss)
    elif alg=='GBR':
        params.update(loss=loss,alpha=.90)
    elif alg=='KNN':
        params.update(n_jobs=1)
    return params,weight,loss

def fit(alg,params,weight,x,t,seed):
    if not np.isfinite(t).all() or not np.isfinite(x).all():
        raise ValueError('Invalid training inputs')
    w=np.where(t>=1000,float(weight),1.)
    w/=w.mean()
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        if alg in KERNELS:
            assert alg!='KNN' or weight==1
            e=make_pipeline(StandardScaler(),KERNELS[alg](**params))
            kw={} if alg=='KNN' else {e.steps[-1][0]+'__sample_weight':w}
            return e.fit(x,t,**kw)
        key='random_seed' if alg=='CAT' else 'random_state'
        return TREES[alg](**{**params,key:seed}).fit(x,t,sample_weight=w)

def predict(model,alg,x):
    if alg=='LGBM':
        p=model.booster_.predict(x,num_threads=1)
    else:
        p=model.predict(x,**({'thread_count':1} if alg=='CAT' else {}))
    p=np.asarray(p,dtype=float)
    if p.shape!=(len(x),) or not np.isfinite(p).all():
        raise FloatingPointError('invalid prediction')
    return p

def permute(alg,x,t,sm):
    # Use only the relevant training subset. Rows of one structure move together.
    tr,va=next(StratifiedGroupKFold(4,shuffle=True,random_state=42).split(x,t>=1000,sm))
    assert set(sm[tr]).isdisjoint(sm[va])
    rng=np.random.default_rng(42)
    va=va[np.isin(sm[va],rng.permutation(np.unique(sm[va]))[:36])]
    model=fit(alg,*RANK[alg],x[tr],t[tr],2)
    _,first,back=np.unique(sm[va],return_index=True,return_inverse=True)
    raw=x[va[first]]
    b=model[0].transform(raw)
    ref=predict(model,alg,raw)[back]
    target=t[va]
    w=np.where(target>=1000,4.,1.)
    w/=w.sum()
    base=abs(ref-target)@w
    q=np.stack([rng.permutation(len(raw)) for _ in range(2)])
    scores=np.zeros(x.shape[1])
    cols=np.flatnonzero(np.ptp(raw,axis=0)>0)
    if alg=='KNN':
        for group in range(0,len(cols),16):
            js=cols[group:group+16]
            edits=np.broadcast_to(raw,(len(js),2,*raw.shape)).copy()
            for i,j in enumerate(js):
                edits[i,:,:,j]=raw[q,j]
            p=predict(model,alg,edits.reshape(-1,len(scores))).reshape(len(js),2,-1)[:,:,back]
            scores[js]=(abs(p-target)@w).mean(axis=1)-base
    else:
        # Exact single-coordinate kernel updates, checked against the fitted pipeline.
        m=model[-1]
        support=m.support_vectors_ if alg=='SVR' else model[0].transform(x[tr])
        d=cdist(b,support,'sqeuclidean' if alg=='SVR' else 'cityblock')
        def calc(dist):
            return np.exp(-m.gamma*np.maximum(dist,0))@m.dual_coef_.ravel()+(m.intercept_[0] if alg=='SVR' else 0)
        np.testing.assert_allclose(calc(d)[back],ref,rtol=1e-9,atol=1e-6)
        for i,j in enumerate(cols):
            delta=b[:,j,None]-support[:,j]
            delta=delta**2 if alg=='SVR' else abs(delta)
            p=calc((d-delta)[None]+delta[q])[:,back]
            if i==0:
                tmp=raw.copy()
                tmp[:,j]=raw[q[0],j]
                np.testing.assert_allclose(p[0],predict(model,alg,tmp)[back],rtol=1e-9,atol=1e-6)
            scores[j]=(abs(p-target)@w).mean()-base
    return np.maximum(scores,0.)

def select(alg,x,y,sm,a):
    calls=[]
    def importance(z,targets,ix,cols):
        u=z[np.ix_(ix,cols)]
        t=targets[ix]
        assert np.isfinite(t).all() and cols.max()<2540
        if alg in KERNELS:
            imp=permute(alg,u,t,sm[ix])
        else:
            e=fit(alg,*RANK[alg],u,t,2)
            if alg=='LGBM':
                imp=e.booster_.feature_importance('gain')
            else:
                imp=e.feature_importances_
            if alg=='GBR' and (imp<0).any():
                # Normalized impurity reductions can be a few ulps below zero.
                # No nonnegative value or other estimator is changed.
                assert np.min(imp)>=-1e-14, ('negative GBR importance',np.min(imp))
                print('GBR roundoff',len(ix),cols[imp<0].tolist(),imp[imp<0].tolist(),flush=True)
                imp=np.maximum(imp,0.)
        assert imp.shape==(len(cols),) and np.isfinite(imp).all() and np.all(imp>=0)
        calls.append([int(len(ix)),int(sum(t>=1000)),int(len(cols)),int(sum(imp>0))])
        return imp
    c,med,info=m71.select(x,y,sm,a,importance)
    assert len(calls)==7 and all(calls[i][0]==calls[i][1] for i in (2,4,6))
    assert len(set(c))==135 and c[-5:].tolist()==list(range(2540,2545))
    return c,med,calls
