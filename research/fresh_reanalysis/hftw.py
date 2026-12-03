"""HF-TW: hidden-future level from the test week's own camera ratios (causal at prediction time)."""
from fc_methods import *
REL={'2026-09-18':grid(te,'2026-09-18'),'2026-09-19':grid(te,'2026-09-19')}
OTHER={'2026-09-18':'2026-09-19','2026-09-19':'2026-09-18'}
TRAIN_SRC=[('2026-09-11',TG['20260911_1100'][2]),('2026-09-12',TG['20260912_1100'][2])]
POLE={'cam_B':['cam_D','cam_G'],'cam_D':['cam_B','cam_G'],'cam_G':['cam_B','cam_D']}
ANCH=['cam_A','cam_C','cam_D','cam_E','cam_F','cam_H','cam_B','cam_G']
def src_ratio(Gs,ds,day,u,Y,mins,half=8):
    """log(sum u / sum Y) on source grid Gs (day ds) over the prayer-warped minutes widened by +-half"""
    w=np.round(warp(np.asarray(mins,float),day,ds,pt)).astype(int)
    lo,hi=w.min()-half,w.max()+half
    if u not in Gs or Y not in Gs: return None,0
    s=Gs.loc[lo:hi,[u,Y]].dropna()
    if len(s)<6: return None,len(s)
    return np.log(s[u].sum()/s[Y].sum()),len(s)
def level_now(day,u,n,G=None,trail=5,w_tw=0.7,half=8,anchors=ANCH,return_parts=False):
    """causal estimate of hidden camera u at minute n of `day` from visible anchors over [n-trail+1,n].
    G: the day's grid (pass a truncated/perturbed grid for audits). Ratios: other test day (weight w_tw) + train days."""
    if G is None: G=REL[day]
    mins=np.arange(n-trail+1,n+1); od=OTHER[day]
    parts=[]
    for Y in anchors:
        if Y==u: continue
        yv=G.loc[mins,Y].dropna() if Y in G else pd.Series(dtype=float)
        if len(yv)<3: continue
        rt,nt=src_ratio(REL[od],od,day,u,Y,mins,half)
        rtr=[r for r,k in (src_ratio(Gs,ds,day,u,Y,mins,half) for ds,Gs in TRAIN_SRC) if r is not None]
        if rt is None and not rtr: continue
        trm=np.mean(rtr) if rtr else None
        if rt is None: c=trm; wt=0
        elif trm is None: c=rt; wt=1
        else: c=w_tw*rt+(1-w_tw)*trm; wt=w_tw
        # anchor weight: same pole partners stronger; spread between sources as uncertainty
        spread=np.var([x for x in [rt,trm] if x is not None]) if (rt is not None and trm is not None) else 0.05
        w=1.0/(spread+0.01)*(2.0 if Y in POLE.get(u,[]) else 1.0)
        parts.append((Y,np.log(yv.mean())+c,w,rt,trm))
    if not parts: return np.nan if not return_parts else (np.nan,parts)
    a=np.array([p[1] for p in parts]); w=np.array([p[2] for p in parts])
    L=float(np.exp((a*w).sum()/w.sum()))
    return (L,parts) if return_parts else L
if __name__=='__main__':
    b=pd.read_csv('../baseline/sub_r42_fri_flow_gopt.csv'); H=h.merge(b,on='id')
    for day in ['2026-09-18','2026-09-19']:
        hf=H[(H.day==day)&(H.kind=='hidden-future')]; hd=H[(H.day==day)&(H.kind=='hidden')]
        for (u,n),g in hf.groupby(['camera','now_minute']):
            n=int(n); L,parts=level_now(day,u,n,return_parts=True)
            Ltr=level_now(day,u,n,w_tw=0.0)
            hid=hd[(hd.camera==u)&hd.minute_of_day.between(n-4,n)].people.mean()
            print(day[-2:],u,n,'base_hid@now %.1f  HF-TW %.1f  train-only %.1f  base HF h1-3 %.1f  HF mean %.1f  ref %.1f'%(hid,L,Ltr,g.sort_values('horizon').people.iloc[:3].mean(),g.people.mean(),g.organizer_reference.iloc[0]))
