from fc_methods import *
b=pd.read_csv('../baseline/sub_r42_fri_flow_gopt.csv'); H=h.merge(b,on='id')
SRC={'tF11':('2026-09-11',TG['20260911_1100'][2]),'tS12':('2026-09-12',TG['20260912_1100'][2])}
def prof_at(srcname,c,day,mins,sm=5):
    d0,T=SRC[srcname]; src=warp(np.asarray(mins,float),day,d0,pt)
    s=T[c].interpolate(limit_area='inside').rolling(sm,center=True,min_periods=1).mean().dropna()
    return np.interp(src,s.index.values,s.values)
def causal_shift_fc(G,day,c,now,src,hist=20,shifts=range(-6,16),pen=0.0):
    hm=np.arange(now-hist+1,now+1); y=G.loc[hm,c].values; ok=np.isfinite(y)
    best=None
    for d in shifts:
        x=prof_at(src,c,day,hm-d)
        s=np.sum(y[ok])/np.sum(x[ok])
        e=np.abs(y[ok]-s*x[ok]).mean()/np.mean(y[ok])+pen*abs(d)/10
        if best is None or e<best[0]: best=(e,d,s)
    e,d,s=best
    fut=prof_at(src,c,day,np.arange(now+1,now+16)-d)
    L=np.nanmean(G.loc[now-1:now,c].values); pn=prof_at(src,c,day,[now-d])[0]
    return d, L*fut/pn
for day in ['2026-09-18','2026-09-19']:
    G=grid(te,day); src='tF11' if day.endswith('18') else 'tS12'
    x=H[(H.day==day)&(H.kind=='forecast')&H.camera.isin(['cam_A','cam_E','cam_F'])]
    for n,g in x.groupby('now_minute'):
        n=int(n); ph={p:n-pt.loc[day,p] for p in PR}; near=min(ph,key=lambda p: abs(ph[p]) if ph[p]>-30 else 999)
        tot_L=tot_b=tot_s0=tot_s=0
        ds=[]
        for c,gg in g.groupby('camera'):
            L=gg.organizer_reference.iloc[0]
            d,fc=causal_shift_fc(G,day,c,n,src); _,fc0=causal_shift_fc(G,day,c,n,src,shifts=[0])
            hh=gg.horizon.values.astype(int)-1
            tot_L+=L*len(gg); tot_b+=gg.people.sum(); tot_s+=fc[hh].sum(); tot_s0+=fc0[hh].sum(); ds.append(d)
        print(day,n,f'{near}{ph[near]:+.0f}','base/ref %.2f  shift-prof/ref %.2f  noshift-prof/ref %.2f  shifts %s'%(tot_b/tot_L,tot_s/tot_L,tot_s0/tot_L,ds))
