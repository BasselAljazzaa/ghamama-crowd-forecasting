"""HF-OG factors: level-match the hidden-future rows of a hidden camera to the own-growth rule (team recipe, methods/growth.py):
   expected growth(u, Friday) = growth(u, Sat19 vs Sat12) * exp(-gap),  expected growth(u, Saturday) = growth(u, Fri18 vs Fri11) * exp(gap)
   gap = median over A,C,E,F,H of [log growth(Sat19/Sat12) - log growth(Fri18/Fri11)]
   growth = median over matched (prayer-warped) minutes of smooth5(later)/smooth5(earlier), earlier smooth >= 1.
   factor f_u = expected growth / (sum base HF / sum own-history), own-history = smooth5 of u on the same weekday one week earlier
   at the prayer-warped minute. Jumu'ah window (Friday Dhuhr -90..+90) excluded from measurement and left unchanged.
Everything here is computed from training days and the OTHER test day (rule 2: fitting on released rows); the HF rows of the
target day are only rescaled by a constant, so each prediction still reads only data <= its now (rule 1)."""
from blocklev import *
TF=[g for d,g in ALLSRC if d=='2026-09-11'][0]; TS=[g for d,g in ALLSRC if d=='2026-09-12'][0]
EARLY={'2026-09-18':('2026-09-11',TF),'2026-09-19':('2026-09-12',TS)}
GAPCAMS=['cam_A','cam_C','cam_E','cam_F','cam_H']
def sm5(s): return s.rolling(5,center=True,min_periods=2).mean()
def jum_mask(day,mins):
    if wk(day)!='Fri': return np.zeros(len(mins),bool)
    d=pt.loc[day,'dhuhr']; return (mins>=d-90)&(mins<=d+90)
def growth_med(day,u,G=None,excl_midday=True):
    G=REL[day] if G is None else G; de,T=EARLY[day]
    s=sm5(G[u]); m=G[u].dropna().index.values
    if excl_midday: m=m[(m<pt.loc[day,'dhuhr']-90)|(m>pt.loc[day,'dhuhr']+90)]
    w=np.round(warp(m.astype(float),day,de,pt)).astype(int)
    a=s.reindex(m).values; e=sm5(T[u]).reindex(w).values; ok=np.isfinite(a)&np.isfinite(e)&(e>=1)
    return float(np.median(a[ok]/e[ok])) if ok.sum()>20 else np.nan
def own_hist(day,u,mins):
    de,T=EARLY[day]; w=np.round(warp(np.asarray(mins,float),day,de,pt)).astype(int)
    return sm5(T[u]).reindex(w).values
def expected_growth(day,u,excl_midday=True,grids=None):
    grids=grids or REL; od=OTHER[day]
    gap=np.median([np.log(growth_med('2026-09-19',c,grids['2026-09-19'],excl_midday))-np.log(growth_med('2026-09-18',c,grids['2026-09-18'],excl_midday)) for c in GAPCAMS])
    g_other=growth_med(od,u,grids[od],excl_midday)
    return g_other*np.exp(-gap if wk(day)=='Fri' else gap), gap, g_other
def factors(H,day,cams,excl_midday=True):
    out={}
    for u in cams:
        eg,gap,go=expected_growth(day,u,excl_midday)
        x=H[(H.day==day)&(H.camera==u)&(H.kind=='hidden-future')]
        mins=x.minute_of_day.values; keep=~jum_mask(day,mins)
        hs=own_hist(day,u,mins); ok=keep&np.isfinite(hs)
        lvl=x.people.values[ok].sum()/hs[ok].sum()
        out[u]=dict(expected_growth=eg,gap=gap,other_day_growth=go,base_over_hist=lvl,factor=eg/lvl,rows=int(keep.sum()))
    return out
if __name__=='__main__':
    b=pd.read_csv('../baseline/sub_r42_fri_flow_gopt.csv'); H=h.merge(b,on='id')
    for ex in [True,False]:
        print('exclude midday from growth:',ex)
        for day,cams in [('2026-09-18',['cam_B','cam_G']),('2026-09-19',['cam_D'])]:
            for u,d in factors(H,day,cams,ex).items(): print('  ',day,u,{k:round(v,4) if isinstance(v,float) else v for k,v in d.items()})
