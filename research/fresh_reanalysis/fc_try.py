from fc_methods import *
P=pd.read_pickle('pseudo_fc.pkl')
grids={d:grid(te,d) for d in P.day.unique()}
def run(P,fn):
    out=np.empty(len(P))
    cache={}
    for i,r in enumerate(P.itertuples()):
        k=(r.day,r.camera,r.now)
        if k not in cache: cache[k]=fn(grids[r.day],r.day,r.camera,r.now)
        out[i]=cache[k][r.h-1]
    return out
def persist(G,day,c,now): return np.repeat(G.loc[:now,c].dropna().iloc[-1],15)
def meank(k):
    def f(G,day,c,now): return np.repeat(G.loc[:now,c].dropna().iloc[-k:].mean(),15)
    return f
def ewm(a):
    def f(G,day,c,now): return np.repeat(G.loc[:now,c].dropna().ewm(alpha=a).mean().iloc[-1],15)
    return f
def profr(k=3,mode='ratio',w=1.0,sm=5):
    def f(G,day,c,now):
        x=G.loc[:now,c].dropna(); L=x.iloc[-k:].mean(); p=profile(day,c,sm)
        if p is None: return np.repeat(L,15)
        pn=p.loc[x.index[-k:]].mean(); fut=p.loc[now+1:now+15].values
        if mode=='ratio': return L*(1+w*(fut/max(pn,1e-6)-1))
        return L+w*(fut-pn)
    return f
P['ref']=run(P,persist)
def sc(pred,mask=None):
    m=np.ones(len(P),bool) if mask is None else mask
    return np.abs(pred[m]-P.true.values[m]).sum()/np.abs(P.ref.values[m]-P.true.values[m]).sum()
res={}
for name,fn in [('mean3',meank(3)),('mean5',meank(5)),('ewm.3',ewm(.3)),('ewm.5',ewm(.5)),
                ('prof_ratio3',profr(3)),('prof_add3',profr(3,'add')),('prof_ratio3_w.5',profr(3,'ratio',.5)),('prof_ratio5',profr(5)),('prof_add5_w.5',profr(5,'add',.5))]:
    p=run(P,fn); P[name]=p
    print(f'{name:18s} all {sc(p):.3f} fri {sc(p,(P.day=="2026-09-18").values):.3f} sat {sc(p,(P.day=="2026-09-19").values):.3f}  AEF {sc(p,P.camera.isin(["cam_A","cam_E","cam_F"]).values):.3f} IM {sc(p,P.camera.isin(["cam_I","cam_J","cam_K","cam_L","cam_M"]).values):.3f}')
P.to_pickle('pseudo_fc_pred.pkl')
