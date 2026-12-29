"""Validate archived splits and prediction tables and check the supplied estimator."""
from predict import HOME, predict
from frozen_partitions import load_frozen
import json
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from descriptors import gen


def check():
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    ref = HOME/'reference'
    d = pd.read_csv(HOME/'split.csv')
    dev = d.fold >= 0
    parsed = json.loads((HOME/'config.json').read_text())
    load_frozen(HOME/'Frozen_Partitions.json',HOME/'nir2_emission_dataset.csv',d.SMILES.tolist(),parsed)
    assert d.groupby('SMILES').fold.nunique().max()==1
    ext = pd.read_csv(HOME/'external13.csv')
    assert len(ext)==13 and set(ext.SMILES).isdisjoint(d.SMILES)
    inner = pd.read_csv(ref/'内层选模.csv').set_index('分区')
    assert (inner[parsed['order']].idxmin(axis=1)==inner['入选算法']).all()
    assert inner.loc['final','入选算法']=='GBR'
    oof, test, external = [pd.read_csv(ref/(s+'.csv')) for s in
        ['开发集817条折外预测','留出195条预测','外部13逐分子预测']]
    for df, mask in [(oof,dev),(test,~dev)]:
        np.testing.assert_array_equal(df.iloc[:,0],d.index[mask])
        np.testing.assert_array_equal(df.y_nm,d.y_nm[mask])
    for i,group in oof.groupby('fold'):
        np.testing.assert_allclose(group['八选一'],group[inner.loc[f'fold{i+1:02d}','入选算法']])
    expected = pd.read_csv(ref/'SI13.csv')
    np.testing.assert_array_equal(ext.SMILES,expected.SMILES)
    np.testing.assert_allclose(predict(ext),expected.GBR,rtol=0,atol=1e-6)
    np.testing.assert_allclose(expected.GBR,external.GBR)
    fit = pd.read_csv(ref/'train_fit.csv')
    np.testing.assert_allclose(predict(d),pd.concat(
        [pd.Series(fit.fit.to_numpy(),index=d.index[dev]),pd.Series(test.GBR.to_numpy(),index=d.index[~dev])]).sort_index(),rtol=0,atol=1e-6)
    fingerprints = [gen.GetSparseCountFingerprint(Chem.MolFromSmiles(s)) for s in d.SMILES[dev].unique()]
    sim = [max(DataStructs.BulkTanimotoSimilarity(gen.GetSparseCountFingerprint(Chem.MolFromSmiles(s)),fingerprints)) for s in ext.SMILES]
    np.testing.assert_allclose(sim,expected.sim)
    shap = pd.read_csv(ref/'SHAP_nm.csv',index_col=0)
    np.testing.assert_allclose(shap.sum(axis=1)+642.5815902367721,np.r_[fit.fit,expected.GBR],rtol=0,atol=1e-6)
    panels = dict(开发集折外=oof,留出集=test,外部13=external,文献10=external.iloc[:10],自有3=external.iloc[10:])
    metrics = pd.read_csv(ref/'各波段指标.csv')
    for row in metrics.itertuples(index=False,name=None):
        panel,algorithm,band,n,r2,mae,rmse,bias,_ = row
        df=panels[panel]
        y=df.y_nm
        sub=df[{'全段':y>0,'<1000':y<1000,'≥1000':y>=1000,'1000–1099':(y>=1000)&(y<1100),'≥1100':y>=1100}[band]]
        assert len(sub)==n
        err=sub[algorithm]-sub.y_nm
        np.testing.assert_allclose([1-err.pow(2).mean()/sub.y_nm.var(ddof=0) if sub.y_nm.nunique()>1 else np.nan,err.abs().mean(),err.pow(2).mean()**.5,err.mean()],
            [r2,mae,rmse,bias],atol=1e-7)
    print('Verified splits, winners, 1025 GBR predictions, similarity, SHAP sums and',len(metrics),'metric rows.')


if __name__=='__main__':
    check()
