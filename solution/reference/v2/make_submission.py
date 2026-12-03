"""Train on all released rows, predict every test hole, audit for future leakage, write submission.csv.
Never reads sample_submission.csv for prediction."""
import os,sys,pickle,numpy as np,pandas as pd; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from models import *
W=dict(forecast=.8,hidden=.6,missing=.8); W['hidden-future']=.8
RR=dict(F=500,HF=150,HD=150,MS=400)
recs,holes=load(); holes['j']=holes.unit.map(UI)
tr=pd.read_csv(D+'train.csv')
# reference pieces derived from train.csv only: best single camera + L1 scale for each hidden target
def ref_source(u):
    P=tr.pivot_table(index=['recording','minute_of_day'],columns='unit',values='people'); best=(None,None,1e18)
    for c in [x for x in P.columns if x not in PLACES[u]]:
        q=P[[u,c]].dropna(); ks=np.quantile(q[u]/q[c],np.linspace(.02,.98,193))
        e=[np.abs(q[u]-k*q[c]).mean() for k in ks]; i=int(np.argmin(e))
        if e[i]<best[2]: best=(c,ks[i],e[i])
    return best
SRC={u:ref_source(u) for u in PLACES}; print({u:(a,round(b,4)) for u,(a,b,_) in SRC.items()})
def baseline(m,h):
    out=[];V=m.V
    for x in h.itertuples():
        j,t=x.j,x.minute_of_day
        if x.kind=='forecast': r=last_val(V,int(x.now_minute_of_day),j)[0]
        elif x.kind=='missing':
            ix=np.where(np.isfinite(V[:,j]))[0]; r=np.interp(t,ix,V[ix,j])
        elif x.kind=='hidden':
            c,k,_=SRC[x.unit]; c=UI[c]; ix=np.where(np.isfinite(V[:,c]))[0]; r=k*np.interp(t,ix,V[ix,c])
        else:
            c,k,_=SRC[x.unit]; c=UI[c]; r=k*last_val(V[:int(x.now_minute_of_day)+1],int(x.now_minute_of_day),c,maxback=120)[0]
        out.append(r)
    return np.array(out)
def predict_all(S,m,h):
    p=S.predict(m,h); p['b']=baseline(m,p); a=p.kind.map(W)
    p['pred']=(a*p.p+(1-a)*p.b).clip(lower=0); return p
b=pickle.load(open('cache_None.pkl','rb')); S=Stack(b,RR)
res=[]
for r in holes.recording.unique():
    res.append(predict_all(S,recs[r],holes[holes.recording==r]))
R=pd.concat(res)
# leakage audit: scramble everything after each now; forecast and hidden-future must not move
rng=np.random.default_rng(0); mx=0
for r in holes.recording.unique():
    h=holes[(holes.recording==r)&holes.kind.isin(['forecast','hidden-future'])]
    for n,g in h.groupby('now_minute_of_day'):
        n=int(n); m=recs[r]; m2=Rec(m.name,m.day,m.wd,m.V.copy()); m2.V[n+1:]=m2.V[n+1:]*rng.uniform(.2,5,m2.V[n+1:].shape)
        a=predict_all(S,m2,g).pred.values; c=R.set_index('id').loc[g.id,'pred'].values; mx=max(mx,np.abs(a-c).max())
print('leak audit max change:',mx); assert mx<1e-9
sub=R[['id','pred']].rename(columns={'pred':'people'}).copy(); sub['people']=sub.people.round(3)
ids=pd.read_csv(D+'test.csv').id.dropna()
assert len(sub)==len(ids)==sub.id.nunique() and set(sub.id)==set(ids) and np.isfinite(sub.people).all() and (sub.people>=0).all()
sub=sub.set_index('id').loc[ids].reset_index(); sub.to_csv('submission_v2.csv',index=False)
print(sub.shape,sub.people.describe().round(2).to_dict())
print(R.assign(d=(R.pred-R.b).abs()).groupby('kind').agg(n=('pred','size'),pred=('pred','mean'),ref=('b','mean'),diff=('d','mean')).round(2))
print(R.groupby(['recording','kind']).pred.mean().unstack().round(1))
