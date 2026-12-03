"""Does the test-week pseudo-holdout reproduce board fact 4? F1-like trend on A/E/F, persistence base, target in [adhan+10, adhan+60]."""
from fc_methods import *
P=pd.read_pickle('pseudo_fc_pred.pkl'); P=P[P.camera.isin(['cam_A','cam_E','cam_F'])].copy()
grids={d:grid(te,d) for d in P.day.unique()}
S={}
for d,G in grids.items():
    L=np.log(G[['cam_A','cam_E','cam_F']].rolling(3,min_periods=2).mean())
    for n in P[P.day==d].now.unique(): S[(d,n)]=np.nanmean((L.loc[n]-L.loc[n-3]).values)
P['S3']=[S[(d,n)] for d,n in zip(P.day,P.now)]
def phase(d,t):
    for p in ['dhuhr','asr','maghrib','isha']:
        a=pt.loc[d,p]; hi=75 if (p=='dhuhr' and d.endswith('18')) else 60
        if a+10<=t<=a+hi: return p
    return 'other'
P['ph']=[phase(d,n+hh) for d,n,hh in zip(P.day,P.now,P.h)]
gain=np.select([P.h<=3,P.h<=6,P.h<=10],[0.3,0.4,0.6],0.3)
for mult in [1,3]:
    pred=P.ref*np.exp(mult*gain*P.S3)
    for (d,ph),g in P.assign(pred=pred).groupby(['day','ph']):
        if ph=='other': continue
        e0=np.abs(g.ref-g.true).sum(); e1=np.abs(g.pred-g.true).sum()
        print('F1 x%d'%mult,d[-2:],ph,'rows',len(g),'ratio vs persistence %.3f'%(e1/e0))
