from blocklev import *
b=pd.read_csv('../baseline/sub_r42_fri_flow_gopt.csv'); H=h.merge(b,on='id')
def own_hist(day,u,mins,src_day,half=2):
    T=[g for d,g in ALLSRC if d==src_day][0]
    s=T[u].rolling(2*half+1,center=True,min_periods=2).mean()
    w=np.round(warp(np.asarray(mins,float),day,src_day,pt)).astype(int)
    return s.reindex(w).values
def growth_med(day_late,day_early,u,G_late,T_early,half=2):
    sl=G_late[u].rolling(5,center=True,min_periods=2).mean(); se=T_early[u].rolling(5,center=True,min_periods=2).mean()
    m=G_late[u].dropna().index.values
    w=np.round(warp(m.astype(float),day_late,day_early,pt)).astype(int)
    a=sl.reindex(m).values; e=se.reindex(w).values; ok=np.isfinite(a)&np.isfinite(e)&(e>=1)
    return np.median(a[ok]/e[ok])
TF=[g for d,g in ALLSRC if d=='2026-09-11'][0]; TS=[g for d,g in ALLSRC if d=='2026-09-12'][0]
gro={}
for u in ['cam_A','cam_C','cam_E','cam_F','cam_H','cam_B','cam_G','cam_D']:
    gf=growth_med('2026-09-18','2026-09-11',u,REL['2026-09-18'],TF) if REL['2026-09-18'][u].notna().any() else np.nan
    gs=growth_med('2026-09-19','2026-09-12',u,REL['2026-09-19'],TS) if REL['2026-09-19'][u].notna().any() else np.nan
    gro[u]=(gf,gs); print(u,'Fri growth %.3f  Sat growth %.3f'%(gf,gs))
gap=np.median([np.log(gro[c][1])-np.log(gro[c][0]) for c in ['cam_A','cam_C','cam_E','cam_F','cam_H']])
print('gap (log Sat - log Fri) %.4f'%gap)
for u in ['cam_B','cam_G']:
    eg=gro[u][1]*np.exp(-gap); print(u,'expected Friday growth %.4f'%eg)
    x=H[(H.day=='2026-09-18')&(H.camera==u)&(H.kind=='hidden')].copy()
    x['hst']=own_hist('2026-09-18',u,x.minute_of_day.values,'2026-09-11')
    jum=x.minute_of_day.between(pt.loc['2026-09-18','dhuhr']-90,pt.loc['2026-09-18','dhuhr']+90)
    for nm,m in [('non-Jumua',~jum),('Jumua',jum)]:
        y=x[m&x.hst.notna()]
        print('   %s rows %d  base/hist(Fri11) %.3f  -> own-growth rule says x%.3f vs base'%(nm,len(y),y.people.sum()/y.hst.sum(),eg/(y.people.sum()/y.hst.sum())))
    x=H[(H.day=='2026-09-18')&(H.camera==u)&(H.kind=='hidden-future')].copy()
    x['hst']=own_hist('2026-09-18',u,x.minute_of_day.values,'2026-09-11'); y=x[x.hst.notna()]
    print('   HF rows %d base/hist %.3f -> rule x%.3f'%(len(y),y.people.sum()/y.hst.sum(),eg/(y.people.sum()/y.hst.sum())))
eg=gro['cam_D'][0]*np.exp(gap); print('cam_D expected Saturday growth %.4f'%eg)
for k in ['hidden','hidden-future']:
    x=H[(H.day=='2026-09-19')&(H.camera=='cam_D')&(H.kind==k)].copy()
    x['hst']=own_hist('2026-09-19','cam_D',x.minute_of_day.values,'2026-09-12'); y=x[x.hst.notna()]
    print('   D',k,len(y),'base/hist %.3f -> rule x%.3f'%(y.people.sum()/y.hst.sum(),eg/(y.people.sum()/y.hst.sum())))
