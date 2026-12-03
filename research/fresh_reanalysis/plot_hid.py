from fc_methods import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
b=pd.read_csv('../baseline/sub_r42_fri_flow_gopt.csv'); H=h.merge(b,on='id')
F=grid(te,'2026-09-18'); S=grid(te,'2026-09-19')
def warped(Gsrc,dsrc,ddst,c):
    m=np.arange(660,1275); src=warp(m,ddst,dsrc,pt); s=Gsrc[c]
    return pd.Series(np.interp(src,s.index.values,s.values),index=m)
fig,ax=plt.subplots(3,1,figsize=(26,15))
for i,(day,c,G,other,od) in enumerate([('2026-09-18','cam_B',F,S,'2026-09-19'),('2026-09-18','cam_G',F,S,'2026-09-19'),('2026-09-19','cam_D',S,F,'2026-09-18')]):
    x=H[(H.day==day)&(H.camera==c)]
    for k,mk in [('hidden','o'),('hidden-future','^')]:
        y=x[x.kind==k]; ax[i].plot(y.minute_of_day,y.people,'r'+mk,ms=3,label='base '+k); ax[i].plot(y.minute_of_day,y.organizer_reference,'g'+mk,ms=2,label='ref '+k)
    w=warped(other,od,day,c); ax[i].plot(w.index,w.rolling(5,center=True,min_periods=1).mean(),color='gray',label=f'{c} on {od} (warped, sm5)')
    trday,trrec=TRAIN_FULL[pd.Timestamp(day).day_name()[:3]]; T=TG[trrec][2]
    wt=warped(T,trday,day,c); ax[i].plot(wt.index,wt.rolling(5,center=True,min_periods=1).mean(),color='c',lw=.8,label=f'{c} train {trday}')
    for p in PR: ax[i].axvline(pt.loc[day,p],color='k',ls='--',lw=.6)
    ax[i].set_title(f'{day} {c}'); ax[i].legend(fontsize=7); ax[i].set_xlim(655,1280)
plt.tight_layout(); plt.savefig('hidden_view.png',dpi=55)
