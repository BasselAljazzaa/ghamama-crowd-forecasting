from common import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
tr,te,h,pt=load(); b=pd.read_csv('../baseline/sub_r42_fri_flow_gopt.csv'); h=h.merge(b,on='id')
for day in ['2026-09-18','2026-09-19']:
    G=grid(te,day); m=h[(h.day==day)&(h.kind=='missing')]
    gaps=[]
    for c,g in m.groupby('camera'):
        mm=g.minute_of_day.values; brk=np.where(np.diff(mm)>1)[0]
        for a,bb in zip(np.r_[mm[0],mm[brk+1]],np.r_[mm[brk],mm[-1]]): gaps.append((c,a,bb))
    n=len(gaps); fig,ax=plt.subplots((n+3)//4,4,figsize=(24,4*((n+3)//4)))
    ax=ax.ravel()
    for i,(c,a,bb) in enumerate(gaps):
        lo,hi=a-20,bb+20; x=G.loc[lo:hi]
        ax[i].plot(x.index,x[c],'b.-',label=c)
        for p in ['cam_A','cam_E','cam_F','cam_D','cam_C','cam_H','cam_B','cam_G']:
            if p==c or x[p].notna().sum()==0: continue
            s=x[p]; lc=G.loc[lo:hi,c].mean(); sc=lc/s.mean()
            if p in ['cam_A','cam_E','cam_F'] and c in ['cam_A','cam_E','cam_F']: ax[i].plot(x.index,s*sc,lw=.7,alpha=.7,label=f'{p}x{sc:.2f}')
        g=m[(m.camera==c)&(m.minute_of_day.between(a,bb))]
        ax[i].plot(g.minute_of_day,g.organizer_reference,'g.',label='ref'); ax[i].plot(g.minute_of_day,g.people,'r.',label='base')
        ax[i].set_title(f'{day} {c} {a}-{bb}'); ax[i].legend(fontsize=6)
    plt.tight_layout(); plt.savefig(f'miss_{day}.png',dpi=55)
