from common import *
tr,te,h,pt=load()
TG=all_train_grids(tr)
def profile(day,cam,smooth=5):
    """same-weekday train profile, warped onto `day` minute grid 600..1300"""
    wd=pd.Timestamp(day).day_name()[:3]
    tday,trec=TRAIN_FULL[wd]
    _,_,G=TG[trec]
    m=np.arange(600,1300)
    src=warp(m,day,tday,pt)
    s=G[cam].interpolate(limit_area='inside').rolling(smooth,center=True,min_periods=1).mean()
    return pd.Series(np.interp(src,s.dropna().index.values,s.dropna().values),index=m)
# pseudo-holdout samples on test days
rows=[]
for day in ['2026-09-18','2026-09-19']:
    G=grid(te,day)
    for (s,e) in blocks_of(G):
        for c in CAMS:
            for now in range(s+4,e-14):
                if np.isnan(G.at[now,c]): continue
                hist=G.loc[s:now,c]
                if hist.notna().sum()<4: continue
                for hz in range(1,16):
                    y=G.at[now+hz,c]
                    if np.isnan(y): continue
                    rows.append((day,c,s,e,now,hz,y))
P=pd.DataFrame(rows,columns=['day','camera','bs','be','now','h','true'])
print(len(P), P.groupby(['day']).size().to_dict())
P.to_pickle('pseudo_fc.pkl')
