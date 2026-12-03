from hftw import *
ALLSRC=[(d,G) for d,G in [(TG[r][0],TG[r][2]) for r in TG]]   # all train recordings
def wk(d): return pd.Timestamp(d).day_name()[:3]
def block_level(day,u,mins,G=None,use_tw=True,use_tr=True,weekday_rule=None,v0=0.005,min_n=8,anchors=('cam_A','cam_C','cam_D','cam_E','cam_F','cam_H','cam_B','cam_G'),return_rows=False):
    if G is None: G=REL[day]
    mins=np.asarray(mins)
    if weekday_rule is None: weekday_rule = mins.min() < pt.loc[day,'dhuhr']+80
    srcs=[]
    if use_tw: srcs.append((OTHER[day],REL[OTHER[day]]))
    if use_tr: srcs+= [(d,Gs) for d,Gs in ALLSRC]
    rows=[]
    for Y in anchors:
        if Y==u or Y not in G: continue
        yv=G.loc[mins,Y]; 
        if yv.notna().sum()<min_n: continue
        rs=[]
        for ds,Gs in srcs:
            if weekday_rule and wk(ds)!=wk(day): continue
            if u not in Gs or Y not in Gs: continue
            w=np.round(warp(mins.astype(float),day,ds,pt)).astype(int)
            s=Gs.reindex(w)[[u,Y]].dropna()
            if len(s)<min_n: continue
            rs.append(np.log(s[u].sum()/s[Y].sum()))
        if not rs: continue
        rows.append((Y,np.log(yv.mean())+np.mean(rs),np.var(rs) if len(rs)>1 else np.nan,len(rs)))
    if not rows: return np.nan
    v=np.array([r[2] for r in rows]); fill=np.nanmedian(v) if np.isfinite(v).any() else 0.05
    v=np.where(np.isfinite(v),v,fill); w=1/(v+v0); a=np.array([r[1] for r in rows])
    L=float(np.exp((w*a).sum()/w.sum()))
    return (L,rows) if return_rows else L
if __name__=='__main__':
    b=pd.read_csv('../baseline/sub_r42_fri_flow_gopt.csv'); H=h.merge(b,on='id')
    for day in ['2026-09-18','2026-09-19']:
        G=REL[day]; hd=H[(H.day==day)&(H.kind=='hidden')]
        for (s,e) in blocks_of(G):
            for u,g in hd[hd.minute_of_day.between(s,e)].groupby('camera'):
                mins=g.minute_of_day.values
                L=block_level(day,u,mins); L0=block_level(day,u,mins,use_tw=False); Ltw=block_level(day,u,mins,use_tr=False)
                print(day[-2:],u,s,e,len(g),'base %.1f  LV(tw+tr) %.1f  LV(tr) %.1f  LV(tw) %.1f  ref %.1f'%(g.people.mean(),L,L0,Ltw,g.organizer_reference.mean()))
