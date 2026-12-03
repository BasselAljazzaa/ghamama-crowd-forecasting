from miss2 import *
def evalc(fn):
    rec=[]
    for r in S.itertuples():
        G=grids[r.day].copy(); y=G.loc[r.a:r.b,r.camera].values.copy(); G.loc[r.a:r.b,r.camera]=np.nan
        ref=lin(G,r.camera,r.a,r.b,1); p=fn(G,r.day,r.camera,r.a,r.b)
        rec.append((r.day,r.camera,np.abs(p-y).sum(),np.abs(ref-y).sum()))
    R=pd.DataFrame(rec,columns=['day','cam','e','e0'])
    return R.groupby('cam')[['e','e0']].sum().assign(ratio=lambda d:d.e/d.e0)
base=evalc(lambda G,d,c,a,b: lin(G,c,a,b,1))
print('share of ref error by cam:\n',(base.e0/base.e0.sum()).round(3).to_dict())
for nm,fn in [('k2',lambda G,d,c,a,b: lin(G,c,a,b,2)),('k3',lambda G,d,c,a,b: lin(G,c,a,b,3)),('partner.75',partner(.75,smooth_noisy=False))]:
    print(nm, evalc(fn).ratio.round(3).to_dict())
