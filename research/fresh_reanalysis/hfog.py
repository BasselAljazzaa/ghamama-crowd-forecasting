"""HF-OG (causal): hidden-future rows of the all-day hidden camera, rescaled per cycle to the team's own-growth level.

For a hidden-future cycle (camera u hidden on target day d, cycle `now` = n):
  g_Y(day, upto)   = median over released minutes m of `day` (m <= upto, outside Dhuhr+-90 on Friday? no: all minutes, as the
                     team's recipe) of smooth5(Y on day)(m) / smooth5(Y on the same weekday one week earlier)(warp(m)),
                     earlier smooth >= 1.  smooth5 = mean of released values in m-2..m+2 (on the target day: only values <= upto).
  gap(n)           = median over Y in {A,C,E,F,H} of [log g_Y(Sat19) - log g_Y(Fri18)], where the TARGET day's growth uses only
                     minutes <= n and the other day uses all its released minutes (another recording: rule 2).
  EG_u(n)          = g_u(other day) * exp(-gap(n)) on Friday,  * exp(+gap(n)) on Saturday   (u is visible on the other day)
  B_u(n)           = sum of baseline HF rows of u over the non-Jumu'ah cycles with now <= n / sum of own-history over the same rows,
                     own-history = smooth5 of u on the same weekday one week earlier at the prayer-warped minute.
  f_u(n)           = EG_u(n) / B_u(n);  new = round(baseline x f_u(n), 3)
Jumu'ah window (Friday Dhuhr -90..+90 target minutes) rows are left unchanged (the team levels them separately).
Inputs of a cycle n: target-day released rows <= n, baseline HF rows of cycles <= n (causal by the team's audits), training
days, and the other test day's released rows (fitting, rule 2). Nothing of the target day after n."""
from blocklev import *
TF=[g for d,g in ALLSRC if d=='2026-09-11'][0]; TS=[g for d,g in ALLSRC if d=='2026-09-12'][0]
EARLY={'2026-09-18':('2026-09-11',TF),'2026-09-19':('2026-09-12',TS)}
GAPCAMS=['cam_A','cam_C','cam_E','cam_F','cam_H']
def sm5(s): return s.rolling(5,center=True,min_periods=2).mean()
def jum_mask(day,mins):
    mins=np.asarray(mins)
    if wk(day)!='Fri': return np.zeros(len(mins),bool)
    d=pt.loc[day,'dhuhr']; return (mins>=d-90)&(mins<=d+90)
def growth(day,Y,G,upto=None):
    de,T=EARLY[day]
    s=G[Y] if upto is None else G[Y].where(G.index<=upto)
    sm=sm5(s); m=s.dropna().index.values
    w=np.round(warp(m.astype(float),day,de,pt)).astype(int)
    a=sm.reindex(m).values; e=sm5(T[Y]).reindex(w).values; ok=np.isfinite(a)&np.isfinite(e)&(e>=1)
    return float(np.median(a[ok]/e[ok])) if ok.sum()>=20 else np.nan
def own_hist(day,u,mins):
    de,T=EARLY[day]; w=np.round(warp(np.asarray(mins,float),day,de,pt)).astype(int)
    return sm5(T[u]).reindex(w).values
def hfog(base_df,day,u,Gt=None,Go=None):
    """base_df: holes merged with baseline (`people`). Returns Series id -> new value for the HF rows of u on day.
    Gt: target-day grid (pass a perturbed one for audits); Go: other-day grid."""
    Gt=REL[day] if Gt is None else Gt; od=OTHER[day]; Go=REL[od] if Go is None else Go
    x=base_df[(base_df.day==day)&(base_df.camera==u)&(base_df.kind=='hidden-future')].copy()
    x['hst']=own_hist(day,u,x.minute_of_day.values); x['jum']=jum_mask(day,x.minute_of_day.values)
    g_other_u=growth(od,u,Go)
    g_other={Y:growth(od,Y,Go) for Y in GAPCAMS}
    out=pd.Series(x.people.values.astype(float),index=x.id.values); info=[]
    for n in sorted(x.now_minute.unique()):
        n=int(n); rows=x.now_minute==n
        if x.loc[rows,'jum'].all(): info.append((n,np.nan,np.nan,np.nan,1.0)); continue
        g_t={Y:growth(day,Y,Gt,upto=n) for Y in GAPCAMS}
        diffs=[ (np.log(g_other[Y])-np.log(g_t[Y])) if wk(day)=='Fri' else (np.log(g_t[Y])-np.log(g_other[Y])) for Y in GAPCAMS if np.isfinite(g_t[Y]) and np.isfinite(g_other[Y])]
        gap=np.median(diffs) if diffs else 0.0     # log Sat growth - log Fri growth
        EG=g_other_u*np.exp(-gap if wk(day)=='Fri' else gap)
        past=(x.now_minute<=n)&(~x.jum)&x.hst.notna()
        Bn=x.loc[past,'people'].sum()/x.loc[past,'hst'].sum()
        f=EG/Bn
        sel=rows&(~x.jum)
        out[x.id[sel].values]=np.round(x.loc[sel,'people'].values*f,3)
        info.append((n,gap,EG,Bn,f))
    return out,pd.DataFrame(info,columns=['now','gap','EG','B','factor'])
if __name__=='__main__':
    b=pd.read_csv('../baseline/sub_r42_fri_flow_gopt.csv'); H=h.merge(b,on='id')
    for day,cams in [('2026-09-18',['cam_B','cam_G']),('2026-09-19',['cam_D'])]:
        for u in cams:
            s,inf=hfog(H,day,u); print(day,u); print(inf.round(4).to_string(index=False))
