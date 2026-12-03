from fc_methods import *
GR={'tF':TG['20260911_1100'][2].loc[660:1274],'tS':TG['20260912_1100'][2].loc[660:1274]}
def L(s,k=11): return s.interpolate(limit_area='inside').rolling(k,center=True,min_periods=3).median().rolling(5,center=True,min_periods=1).mean()
def test(day,tgt,refcam,fac,partners,ws,k=11):
    G=GR[day]; y=G[tgt]; ref=fac*G[refcam]; LD=L(y,k)
    dev=0
    for p,w in zip(partners,ws):
        r=(G[p]/L(G[p],k)-1).clip(-1,2).fillna(0); dev=dev+w*r
    pred=LD*(1+dev)
    ok=y.notna()&ref.notna()&LD.notna()
    e=lambda q: np.abs(q[ok]-y[ok]).sum()/np.abs(ref[ok]-y[ok]).sum()
    return e(LD),e(pred)
for day in ['tF','tS']:
  for tgt,refcam,fac,parts in [('cam_D','cam_B',1.1654,['cam_B','cam_G']),('cam_B','cam_D',0.8581,['cam_D','cam_G']),('cam_G','cam_E',0.0312,['cam_B','cam_D'])]:
    for ws in [(0,0),(0.2,0),(0.3,0.1),(0.4,0.1),(0.5,0.2)]:
        a,bb=test(day,tgt,refcam,fac,parts,ws)
        print(day,tgt,ws,'oracleLevel %.3f  +dev %.3f'%(a,bb))
