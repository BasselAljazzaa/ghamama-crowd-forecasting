from fc_methods import *
P=pd.read_pickle('pseudo_fc_pred.pkl')
grids={d:grid(te,d) for d in P.day.unique()}
def lv(G,c,now,how):
    x=G.loc[:now,c].dropna()
    if how=='last': return x.iloc[-1]
    if how.startswith('mean'): return x.iloc[-int(how[4:]):].mean()
    if how.startswith('med'): return x.iloc[-int(how[3:]):].median()
    if how.startswith('ewm'): return x.ewm(alpha=float(how[3:])).mean().iloc[-1]
for how in ['mean2','mean3','mean5','med5','ewm0.5','ewm0.3']:
    cache={}
    pred=np.array([cache.setdefault((r.day,r.camera,r.now),lv(grids[r.day],r.camera,r.now,how)) for r in P.itertuples()])
    P[how]=pred
out=[]
for (d,c),g in P.groupby(['day','camera']):
    e0=np.abs(g.ref-g.true).sum()
    out.append([d[-2:],c,e0]+[np.abs(g[k]-g.true).sum()/e0 for k in ['mean2','mean3','mean5','med5','ewm0.5','ewm0.3']])
O=pd.DataFrame(out,columns=['day','cam','e0','mean2','mean3','mean5','med5','ewm0.5','ewm0.3'])
pd.set_option('display.width',200); print(O.round(3).to_string())
