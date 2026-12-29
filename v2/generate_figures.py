"""Generate numerical validation panels from archived reference tables."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

ref=Path(__file__).parent/'reference'
fig, panels=plt.subplots(2,2,figsize=(11,9),layout='constrained')
for ax,key,target,col,name in zip(panels.flat,['开发集817条折外预测','留出195条预测','train_fit','SI13'],
        ['y_nm','y_nm','measured','y_nm'],['八选一','GBR','fit','GBR'],
        ['Procedure OOF','Independent test','GBR training fit','Literature and designed compounds']):
    t=pd.read_csv(ref/(key+'.csv'))
    x,y=t[target],t[col]
    a,b=min(x.min(),y.min()),max(x.max(),y.max())
    ax.plot([a,b],[a,b],'--',color='grey')
    ax.scatter(x,y,s=12,c='#13667a',alpha=.55)
    ax.set(xlabel='Experimental wavelength (nm)',ylabel='Predicted wavelength (nm)',
           title=f'{name}   n = {len(t)}   MAE = {(x-y).abs().mean():.2f} nm')
fig.savefig('validation.pdf')
t=pd.read_csv(ref/'labels.csv').iloc[::-1]
fig,ax=plt.subplots(figsize=(8,5),layout='constrained')
ax.barh(t.label,t.mean_abs_SHAP_nm,color='#13667a')
ax.set_xlabel('Mean absolute SHAP value (nm)')
fig.savefig('importance.pdf')
