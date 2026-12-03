from common import *
tr,te,h,pt=load()
TG=all_train_grids(tr)
_prof={}
def profile(day,cam,smooth=5):
    k=(day,cam,smooth)
    if k in _prof: return _prof[k]
    wd=pd.Timestamp(day).day_name()[:3]
    tday,trec=TRAIN_FULL[wd]; _,_,G=TG[trec]
    m=np.arange(600,1300); src=warp(m,day,tday,pt)
    if cam not in G or G[cam].notna().sum()<50: _prof[k]=None; return None
    s=G[cam].interpolate(limit_area='inside').rolling(smooth,center=True,min_periods=1).mean().dropna()
    _prof[k]=pd.Series(np.interp(src,s.index.values,s.values),index=m); return _prof[k]
def feats(G,c,now):
    x=G.loc[:now,c].dropna()
    return x
