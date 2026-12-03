from fc_methods import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
days=[('2026-09-11',TG['20260911_1100'][2],'c'),('2026-09-12',TG['20260912_1100'][2],'m'),('2026-09-18',grid(te,'2026-09-18'),'b'),('2026-09-19',grid(te,'2026-09-19'),'r')]
# partial train days
for rec,(d,wd,G) in TG.items():
    if rec in ['20260904_1105','20260905_1124','20260905_1900']: days.append((d,G,'gray'))
cams=['cam_A','cam_E','cam_F','cam_D','cam_B','cam_C','cam_H']
fig,ax=plt.subplots(len(cams),4,figsize=(26,3.2*len(cams)))
for i,c in enumerate(cams):
  for j,p in enumerate(['dhuhr','asr','maghrib','isha']):
    a=ax[i,j]
    for d,G,col in days:
        if c not in G: continue
        ad=pt.loc[d,p]; s=G[c].loc[int(ad)-40:int(ad)+80]
        if s.notna().sum()<5: continue
        s=s.rolling(3,center=True,min_periods=1).mean()
        lw=1.6 if col in 'br' else .9
        a.plot(s.index-ad,s.values,color=col,lw=lw,label=d[5:])
    a.axvline(0,color='k',lw=.5); a.set_title(f'{c} {p}',fontsize=8); a.grid(alpha=.3)
    for x0 in [10,15,20,25,30]: a.axvline(x0,color='k',lw=.2)
ax[0,0].legend(fontsize=7)
plt.tight_layout(); plt.savefig('prayer_rel.png',dpi=50)
