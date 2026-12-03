"""Window means of A/E/F forecasts: baseline vs 'training absolute trajectory x causal day growth' (CLIM-G),
compared with the board-calibrated truth means quoted by the main analysis (Fri: Asr 0.77, Maghrib 0.80 of the level at now)."""
from hfog import *
b=pd.read_csv('../baseline/sub_r42_fri_flow_gopt.csv'); H=h.merge(b,on='id')
def clim(day,c,mins,sm=5):
    de,T=EARLY[day]; w=warp(np.asarray(mins,float),day,de,pt)
    s=T[c].interpolate(limit_area='inside').rolling(sm,center=True,min_periods=1).mean().dropna()
    return np.interp(w,s.index.values,s.values)
for day in ['2026-09-18','2026-09-19']:
    G=REL[day]
    x=H[(H.day==day)&(H.kind=='forecast')&H.camera.isin(['cam_A','cam_E','cam_F'])]
    for n,g in x.groupby('now_minute'):
        n=int(n); tot_ref=tot_b=tot_c=0
        for c,gg in g.groupby('camera'):
            gr=growth(day,c,G,upto=n)
            cl=clim(day,c,gg.minute_of_day.values)*gr
            tot_ref+=gg.organizer_reference.sum(); tot_b+=gg.people.sum(); tot_c+=cl.sum()
        ph=[(p,round(n-pt.loc[day,p])) for p in PR if -45<=n-pt.loc[day,p]<=75]
        print(day[-2:],n,ph,'base/ref %.2f   CLIM-G/ref %.2f'%(tot_b/tot_ref,tot_c/tot_ref))
