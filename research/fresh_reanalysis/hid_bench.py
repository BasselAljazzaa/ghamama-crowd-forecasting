from fc_methods import *
from sklearn.linear_model import HuberRegressor, LinearRegression
# full-day grids: train Fri11/Sat12, test days released
GR={'tF':TG['20260911_1100'][2].loc[660:1274],'tS':TG['20260912_1100'][2].loc[660:1274],
    'F':grid(te,'2026-09-18'),'S':grid(te,'2026-09-19')}
def sm(G,k):
    return G.interpolate(limit=5,limit_area='inside').rolling(k,center=True,min_periods=1).mean()
def eval_target(tgt,refcam,factor,preds,fit_on,test_on,k=7,log=False):
    Xtr=[];ytr=[]
    for n in fit_on:
        G=GR[n]; S=sm(G[preds],k); ok=S.notna().all(1)&G[tgt].notna()
        Xtr.append(S[ok].values); ytr.append(G.loc[ok,tgt].values)
    Xtr=np.vstack(Xtr); ytr=np.concatenate(ytr)
    if log: m=LinearRegression().fit(np.log1p(Xtr),np.log1p(ytr))
    else: m=LinearRegression(positive=True).fit(Xtr,ytr)
    G=GR[test_on]; S=sm(G[preds],k); ok=(S.notna().all(1)&G[tgt].notna()&G[refcam].notna()).values
    y=G.loc[ok,tgt].values; ref=factor*G.loc[ok,refcam].values
    p=m.predict(np.log1p(S[ok].values)) if log else m.predict(S[ok].values)
    if log: p=np.expm1(p)
    # also smoothed-ref
    sref=factor*sm(G[[refcam]],k).loc[ok,refcam].values
    # oracle smooth of target itself (noise floor)
    orc=sm(G[[tgt]],k).loc[ok,tgt].values
    e=lambda q: np.abs(q-y).sum()/np.abs(ref-y).sum()
    return round(e(p),3),round(e(sref),3),round(e(orc),3),ok.sum()
print('B from D-ref; fit tS -> test tF')
for preds in [['cam_D'],['cam_D','cam_A','cam_F','cam_C','cam_H'],['cam_D','cam_A','cam_E','cam_F','cam_C','cam_H']]:
    for k in [3,7,11]:
        print(preds,k,'model/smoothref/oracle',eval_target('cam_B','cam_D',0.8581,preds,['tS'],'tF',k))
print('G from E-ref')
for preds in [['cam_E'],['cam_D','cam_A','cam_F','cam_C','cam_H'],['cam_D','cam_A','cam_E','cam_F','cam_C','cam_H']]:
    for k in [3,7,11]:
        print(preds,k,eval_target('cam_G','cam_E',0.0312,preds,['tS'],'tF',k))
print('D from B-ref, fit tF+F -> test tS')
for preds in [['cam_B'],['cam_B','cam_G','cam_A','cam_F','cam_C','cam_H'],['cam_A','cam_E','cam_F','cam_C','cam_H']]:
    for k in [3,7,11]:
        print(preds,k,eval_target('cam_D','cam_B',1.1654,preds,['tF'],'tS',k))
