from fc_methods import *
F=grid(te,'2026-09-18'); S=grid(te,'2026-09-19')
TT={'2026-09-18':('2026-09-11',TG['20260911_1100'][2]),'2026-09-19':('2026-09-12',TG['20260912_1100'][2])}
def tr_curve(day,c,mins,sm=5):
    trday,T=TT[day]; src=warp(mins,day,trday,pt); s=T[c].interpolate(limit_area='inside').rolling(sm,center=True,min_periods=1).mean().dropna()
    return np.interp(src,s.index.values,s.values)
for day,G in [('2026-09-18',F),('2026-09-19',S)]:
    for p in ['dhuhr','asr','maghrib','isha']:
        ad=pt.loc[day,p]
        for c in ['cam_A','cam_E','cam_F','cam_D','cam_C','cam_H','cam_B','cam_G']:
            m=np.arange(int(ad)-25,int(ad)+75); m=m[(m>=660)&(m<1275)]
            y=G.loc[m,c].values; ok=np.isfinite(y)
            if ok.sum()<20: continue
            best=None
            for d in range(-10,31):
                x=tr_curve(day,c,m-d)
                for s in np.arange(0.6,1.81,0.05):
                    e=np.abs(y[ok]-s*x[ok]).mean()
                    if best is None or e<best[0]: best=(e,d,s)
            e0=min(np.abs(y[ok]-s*tr_curve(day,c,m)[ok]).mean() for s in np.arange(0.6,1.81,0.05))
            print(day,p,c,'n',ok.sum(),'best shift %+d scale %.2f err %.1f (no-shift err %.1f)'%(best[1],best[2],best[0],e0))
