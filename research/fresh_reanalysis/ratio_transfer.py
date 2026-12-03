from blocklev import *
# for target u (visible both days) and anchor Y: shift = log(u/Y)_test - log(u/Y)_train(same weekday), per block window.
# Does the Saturday shift predict the Friday shift (and vice versa)? Compare per-window, using the windows of the real HF nows.
cams=['cam_A','cam_C','cam_E','cam_F','cam_H']
def shift(day,u,Y,mins,half=12):
    G=REL[day]; trd=TRAIN_FULL[wk(day)][0]; T=[g for d,g in ALLSRC if d==trd][0]
    s=G.loc[mins.min()-half:mins.max(),[u,Y]].dropna()
    if len(s)<8: return np.nan
    w=np.round(warp(s.index.values.astype(float),day,trd,pt)).astype(int)
    t=T.reindex(w)[[u,Y]].dropna()
    if len(t)<8: return np.nan
    return np.log(s[u].sum()/s[Y].sum())-np.log(t[u].sum()/t[Y].sum())
def xshift(day,u,Y,mins,half=12):
    """same quantity on the OTHER test day at the warped minutes"""
    od=OTHER[day]; m2=np.round(warp(mins.astype(float),day,od,pt)).astype(int)
    G=REL[od]; trd=TRAIN_FULL[wk(od)][0]; T=[g for d,g in ALLSRC if d==trd][0]
    s=G.loc[m2.min()-half:m2.max()+half,[u,Y]].dropna()
    if len(s)<8: return np.nan
    w=np.round(warp(s.index.values.astype(float),od,trd,pt)).astype(int)
    t=T.reindex(w)[[u,Y]].dropna()
    if len(t)<8: return np.nan
    return np.log(s[u].sum()/s[Y].sum())-np.log(t[u].sum()/t[Y].sum())
rows=[]
for day in ['2026-09-18','2026-09-19']:
    nows=sorted(h[(h.day==day)&(h.kind=='hidden-future')].now_minute.unique().astype(int))
    for n in nows:
        mins=np.arange(n-19,n+1)
        for u in cams:
            for Y in cams:
                if u>=Y: continue
                rows.append((day,n,u,Y,shift(day,u,Y,mins),xshift(day,u,Y,mins)))
R=pd.DataFrame(rows,columns=['day','now','u','Y','own','other']).dropna()
print(len(R),'corr(own shift, other-day shift)=%.2f'%R.own.corr(R.other))
print('MAE using other-day shift %.3f, using 0 (train ratio) %.3f, using 0.5*other %.3f'%((R.own-R.other).abs().mean(),R.own.abs().mean(),(R.own-.5*R.other).abs().mean()))
# day-mean shift (pooled over windows) as the transferred quantity
P=R.groupby(['day','u','Y'])[['own','other']].mean()
print('pooled per pair: corr %.2f'%P.own.corr(P.other)); print(P.round(3).to_string())
