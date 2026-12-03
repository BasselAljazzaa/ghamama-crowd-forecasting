from common import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
tr,te,h,pt=load()
for day in ['2026-09-18','2026-09-19']:
    G=grid(te,day); trd='2026-09-11' if day.endswith('18') else '2026-09-12'
    T=grid(tr,trd,'20260911_1100' if day.endswith('18') else '20260912_1100')
    shift=pt.loc[day,'asr']-pt.loc[trd,'asr']
    fig,ax=plt.subplots(13,1,figsize=(22,40))
    hd=h[h.day==day]
    for i,c in enumerate(CAMS):
        ax[i].plot(G.index,G[c],'b.-',ms=2,lw=.8,label='test released')
        if c in T: ax[i].plot(T.index+shift,T[c],color='gray',lw=.8,label='train same wkday (asr-aligned)')
        for k,col in [('forecast','r'),('missing','g'),('hidden','m'),('hidden-future','orange')]:
            s=hd[(hd.camera==c)&(hd.kind==k)]; ax[i].plot(s.minute_of_day,s.organizer_reference,'.',color=col,ms=3)
        for p in ['dhuhr','asr','maghrib','isha']: ax[i].axvline(pt.loc[day,p],color='k',ls='--',lw=.6)
        ax[i].set_ylabel(c); ax[i].set_xlim(655,1280)
    ax[0].legend(); plt.tight_layout(); plt.savefig(f'plot_{day}.png',dpi=60)
