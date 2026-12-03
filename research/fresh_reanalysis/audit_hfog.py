"""Causality audit for HF-OG. For each hidden-future cycle n of the target day:
  * every target-day cell at minutes > n (released or not) is replaced by U(0, 500) noise;
  * the baseline's hidden-future rows of cycles > n are replaced by U(0, 100) noise;
the cycle-n predictions are recomputed and compared with the unperturbed ones (must be exactly equal).
Sanity check: perturbing the OTHER test day does move predictions (it is a declared fitting input, rule 2)."""
from build_hfog import *
rng=np.random.default_rng(7)
sub=pd.read_csv(BASE); H0=h.merge(sub,on='id')
worst=0.0; n_checked=0
for day,cams in [('2026-09-18',['cam_B','cam_G']),('2026-09-19',['cam_D'])]:
    for u in cams:
        ref,_=hfog_shrunk(H0,day,u)
        nows=sorted(H0[(H0.day==day)&(H0.camera==u)&(H0.kind=='hidden-future')].now_minute.unique().astype(int))
        for n in nows:
            Gt=REL[day].copy(); after=Gt.index>n
            Gt.loc[after,:]=rng.uniform(0,500,Gt.loc[after,:].shape)
            Hp=H0.copy(); m=(Hp.day==day)&(Hp.kind=='hidden-future')&(Hp.now_minute>n)
            Hp.loc[m,'people']=rng.uniform(0,100,m.sum())
            alt,_=hfog_shrunk(Hp,day,u,Gt=Gt)
            ids=H0.id[(H0.day==day)&(H0.camera==u)&(H0.kind=='hidden-future')&(H0.now_minute==n)].values
            d=float(np.max(np.abs(alt.reindex(ids).values-ref.reindex(ids).values))); worst=max(worst,d); n_checked+=len(ids)
            print(day,u,'now',n,'max |diff| %.6f'%d)
print('AUDIT: rows checked %d, worst |diff| = %.6f'%(n_checked,worst))
# sanity: other-day perturbation moves the predictions
day='2026-09-18'; Go=REL['2026-09-19']*rng.uniform(0.5,2,REL['2026-09-19'].shape)
a,_=hfog_shrunk(H0,day,'cam_G',Go=Go); r,_=hfog_shrunk(H0,day,'cam_G')
print('sanity (other test day scaled at random): max |diff| = %.3f (expected > 0)'%np.max(np.abs(a.values-r.reindex(a.index).values)))
