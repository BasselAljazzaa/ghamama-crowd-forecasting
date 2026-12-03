from miss2 import *
b=pd.read_csv('../baseline/sub_r42_fri_flow_gopt.csv'); H=h.merge(b,on='id')
m=H[H.kind=='missing'].copy(); m['partner']=np.nan
fn=partner(.75,smooth_noisy=False)
for (d,c),g in m.groupby(['day','camera']):
    G=grids[d]; mm=g.minute_of_day.values; brk=np.where(np.diff(mm)>1)[0]
    for a,bb in zip(np.r_[mm[0],mm[brk+1]],np.r_[mm[brk],mm[-1]]):
        p=fn(G,d,c,a,bb); idx=g.index[(g.minute_of_day>=a)&(g.minute_of_day<=bb)]; m.loc[idx,'partner']=p
for (d,c),g in m.groupby(['day','camera']):
    print(d[-2:],c,len(g),'|base-ref| %.1f  |partner-ref| %.1f  |base-partner| %.1f'%(np.abs(g.people-g.organizer_reference).mean(),np.abs(g.partner-g.organizer_reference).mean(),np.abs(g.people-g.partner).mean()))
m.to_pickle('miss_real.pkl')
