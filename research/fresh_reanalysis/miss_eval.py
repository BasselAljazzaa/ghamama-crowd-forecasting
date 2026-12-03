from fc_methods import *
rng=np.random.default_rng(0)
grids={d:grid(te,d) for d in ['2026-09-18','2026-09-19']}
# real missing gap lengths
hm=h[h.kind=='missing']
# pseudo gaps: for every block, cam, gap length L in {5,8,10,15}, start positions stepping 3
S=[]
for day,G in grids.items():
    for (s,e) in blocks_of(G):
        for c in CAMS:
            for L in [5,7,9,11,15]:
                for a in range(s+1,e-L,3):
                    b=a+L-1
                    if np.isnan(G.at[a-1,c]) or np.isnan(G.at[b+1,c]): continue
                    seg=G.loc[a:b,c]
                    if seg.isna().any(): continue
                    S.append((day,c,s,e,a,b))
S=pd.DataFrame(S,columns=['day','camera','bs','be','a','b'])
print(len(S))
def lin(G,c,a,b,k=1):
    left=G.loc[:a-1,c].dropna(); right=G.loc[b+1:,c].dropna()
    l=left.iloc[-k:]; r=right.iloc[:k]
    lv,rv=l.mean(),r.mean(); lx,rx=l.index.values.mean(),r.index.values.mean()
    t=np.arange(a,b+1); return lv+(rv-lv)*(t-lx)/(rx-lx)
def evalm(fn,name):
    num=den=0; nf=df_=0; ns=ds=0
    for r in S.itertuples():
        G=grids[r.day].copy(); y=G.loc[r.a:r.b,r.camera].values.copy(); G.loc[r.a:r.b,r.camera]=np.nan
        ref=lin(G,r.camera,r.a,r.b,1); p=fn(G,r.day,r.camera,r.a,r.b)
        e1=np.abs(p-y).sum(); e0=np.abs(ref-y).sum()
        num+=e1; den+=e0
        if r.day.endswith('18'): nf+=e1; df_+=e0
        else: ns+=e1; ds+=e0
    print(f'{name:20s} all {num/den:.3f} fri {nf/df_:.3f} sat {ns/ds:.3f}')
if __name__=='__main__':
    pass
    for k in [2,3,5]: evalm(lambda G,d,c,a,b,k=k: lin(G,c,a,b,k),f'lin_k{k}')
