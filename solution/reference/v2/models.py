import sys,os,numpy as np,pandas as pd,lightgbm as lgb
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lib import *; from sim import *
HBASE=os.environ.get('HBASE','pa')
P=dict(objective='l1',learning_rate=.03,num_leaves=15,min_data_in_leaf=60,feature_fraction=.6,bagging_fraction=.7,bagging_freq=1,lambda_l2=5,verbose=-1,num_threads=2)
def fit(X,y,w,rounds=500,seeds=(1,2),params=None):
    ms=[]
    for s in seeds:
        p=dict(P,**(params or {}),seed=s)
        ms.append(lgb.train(p,lgb.Dataset(X,y,weight=w),rounds))
    return ms
def pred(ms,X): return np.mean([m.predict(X) for m in ms],axis=0)
DROP=['y','base','itp','rec','t','now']
def feats(df,extra=()): return [c for c in df.columns if c not in DROP and c not in extra]

class Stack:
    def __init__(s,b,rounds=dict(F=500,HF=300,HD=300,MS=400)): s.b=b; s.prof=b['prof']; s.r=rounds; s.fit()
    def hbase(s,X):
        b=X.pa_t.fillna(s.b['F'].pa_t.mean() if False else X.pa_t.mean())
        if HBASE=='ref' and 'l_ref' in X: b=X.l_ref.where(np.isfinite(X.l_ref),b)
        return b
    def fit(s):
        F=s.b['F']; s.fF=feats(F); s.mF=fit(F[s.fF],np.log(F.y/F.base),F.base.clip(2),s.r['F'])
        H=s.b['HF']; s.fH=feats(H); pa=s.hbase(H)
        s.mH=fit(H[s.fH],np.log(H.y)-pa,np.exp(pa).clip(2),s.r['HF'],params=dict(min_data_in_leaf=30))
        s.mD={};s.fD={}
        for u,D_ in s.b['HD'].items():
            s.fD[u]=[c for c in feats(D_) if c!='u']; pa=s.hbase(D_)
            s.mD[u]=fit(D_[s.fD[u]],np.log(D_.y)-pa,np.exp(pa).clip(1),s.r['HD'],params=dict(min_data_in_leaf=30))
        M=s.b['MS']; s.fM=feats(M); s.mM=fit(M[s.fM],np.log(M.y/M.base),M.base.clip(2),s.r['MS'])
    def predict(s,m,h):
        """m: masked Rec without holes. h: hole table with j, kind, minute_of_day, now_minute_of_day, horizon"""
        prof=s.prof; h=h.copy(); h['p']=np.nan
        f=h[h.kind=='forecast']
        if len(f):
            items=[(int(n),int(j),list(g.horizon.astype(int))) for (n,j),g in f.groupby(['now_minute_of_day','j'],sort=False)]
            X,b=forecast_X(m,items,prof)
            ord_=pd.concat([g for _,g in f.groupby(['now_minute_of_day','j'],sort=False)]).index
            h.loc[ord_,'p']=b*np.exp(pred(s.mF,X[s.fF]))
        f=h[h.kind=='hidden-future']
        if len(f):
            items=[(int(n),int(j),list(g.horizon.astype(int))) for (n,j),g in f.groupby(['now_minute_of_day','j'],sort=False)]
            X=hf_X(m,items,prof); pa=s.hbase(X)
            ord_=pd.concat([g for _,g in f.groupby(['now_minute_of_day','j'],sort=False)]).index
            h.loc[ord_,'p']=np.exp(pred(s.mH,X[s.fH])+pa.values)
        for u in h[h.kind=='hidden'].unit.unique():
            f=h[(h.kind=='hidden')&(h.unit==u)]
            X=hidden_X(m,UI[u],f.minute_of_day.values,prof); pa=s.hbase(X)
            h.loc[f.index,'p']=np.exp(pred(s.mD[u],X[s.fD[u]])+pa.values)
        f=h[h.kind=='missing']
        if len(f):
            X,b,itp=missing_X(m,list(zip(f.minute_of_day.values,f.j.values)),prof)
            h.loc[f.index,'p']=b*np.exp(pred(s.mM,X[s.fM]))
            h.loc[f.index,'itp']=itp; h.loc[f.index,'bsm']=b
        return h
