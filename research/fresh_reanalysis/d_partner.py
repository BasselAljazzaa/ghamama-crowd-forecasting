"""Saturday D level from the same-mount partner B, with the test-week B/D ratio taken from Friday 18
(D observed, B = the board-validated hidden level of the baseline file)."""
from hfog import *
b=pd.read_csv('../baseline/sub_r42_fri_flow_gopt.csv'); H=h.merge(b,on='id')
F18=REL['2026-09-18']; S19=REL['2026-09-19']
def sm(s,k=5): return s.rolling(k,center=True,min_periods=2).mean()
# Friday: B_hat (baseline hidden, validated level) vs D observed, outside Jumu'ah
x=H[(H.day=='2026-09-18')&(H.camera=='cam_B')&(H.kind=='hidden')].copy()
x['D']=sm(F18['cam_D']).reindex(x.minute_of_day).values
x['jum']=jum_mask('2026-09-18',x.minute_of_day.values)
y=x[~x.jum&x.D.notna()]
r_test=y.people.sum()/y.D.sum()
# train Friday 11 B/D at the warped minutes
w=np.round(warp(y.minute_of_day.values.astype(float),'2026-09-18','2026-09-11',pt)).astype(int)
r_trF=sm(TF['cam_B']).reindex(w).sum()/sm(TF['cam_D']).reindex(w).sum()
print('Friday B/D: test (baseline B / observed D) %.3f   train Fri11 %.3f   shift %.3f'%(r_test,r_trF,r_test/r_trF))
# Saturday: D_hat = B_obs / (B/D)_Sat12 / shift
z=H[(H.day=='2026-09-19')&(H.camera=='cam_D')]
for k in ['hidden','hidden-future']:
    zz=z[z.kind==k].copy()
    mins=zz.minute_of_day.values if k=='hidden' else zz.now_minute.values.astype(int)
    Bs=sm(S19['cam_B']).reindex(mins).values
    w2=np.round(warp(mins.astype(float),'2026-09-19','2026-09-12',pt)).astype(int)
    rS=sm(TS['cam_B']).reindex(w2).values/sm(TS['cam_D']).reindex(w2).values
    ok=np.isfinite(Bs)&np.isfinite(rS)
    rS_pool=np.nansum(sm(TS['cam_B']).reindex(w2).values[ok])/np.nansum(sm(TS['cam_D']).reindex(w2).values[ok])
    Dhat=Bs[ok]/rS_pool/(r_test/r_trF)
    print('Sat D %s rows %d: baseline mean %.2f, partner(train ratio) %.2f, partner(test-week ratio from Fri board B) %.2f -> x%.3f vs baseline'%(
        k,ok.sum(),zz.people.values[ok].mean(),(Bs[ok]/rS_pool).mean(),Dhat.mean(),Dhat.sum()/zz.people.values[ok].sum()))
