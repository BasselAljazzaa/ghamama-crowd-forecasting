from fc_methods import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, sys
b=pd.read_csv('../baseline/sub_r42_fri_flow_gopt.csv'); H=h.merge(b,on='id')
day=sys.argv[1]; cams=sys.argv[2].split(',')
G=grid(te,day); x=H[(H.day==day)&(H.kind=='forecast')&(H.camera.isin(cams))]
wins=sorted(x.now_minute.unique())
fig,ax=plt.subplots(len(cams),len(wins),figsize=(3.2*len(wins),2.6*len(cams)))
for j,c in enumerate(cams):
  p=profile(day,c,5)
  for i,n in enumerate(wins):
    a=ax[j,i]; n=int(n); lo=n-30; hi=n+45
    s=G.loc[lo:hi,c]; a.plot(s.index,s.values,'b.-',ms=2,lw=.7)
    g=x[(x.camera==c)&(x.now_minute==n)]
    a.plot(g.minute_of_day,g.people,'r.',ms=3); a.plot(g.minute_of_day,g.organizer_reference,'g-',lw=.8)
    if p is not None and s.notna().any():
        L=G.loc[n-2:n,c].mean(); pr=p.loc[lo:hi]*L/p.loc[n-2:n].mean(); a.plot(pr.index,pr.values,color='gray',lw=.7)
    for q in PR:
        if lo<pt.loc[day,q]<hi: a.axvline(pt.loc[day,q],color='k',ls='--',lw=.6)
    a.set_title(f'{c} now={n}',fontsize=7); a.tick_params(labelsize=6)
plt.tight_layout(); plt.savefig(f'fc_{day}_{sys.argv[3]}.png',dpi=50)
