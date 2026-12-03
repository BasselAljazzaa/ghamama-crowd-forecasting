exec(open('g_level.py').read().split("gap=np.median")[0].replace("print(u,'Fri growth","pass #"))
gap=np.median([np.log(gro[c][1])-np.log(gro[c][0]) for c in ['cam_A','cam_C','cam_E','cam_F','cam_H']])
for u in ['cam_B','cam_G']:
    eg=gro[u][1]*np.exp(-gap)
    x=H[(H.day=='2026-09-18')&(H.camera==u)&(H.kind=='hidden-future')].copy()
    x['hst']=own_hist('2026-09-18',u,x.minute_of_day.values,'2026-09-11')
    hd=H[(H.day=='2026-09-18')&(H.camera==u)&(H.kind=='hidden')].copy(); hd['hst']=own_hist('2026-09-18',u,hd.minute_of_day.values,'2026-09-11')
    print(u,'rule growth %.3f'%eg)
    for n,g in x.groupby('now_minute'):
        hb=hd[hd.minute_of_day.between(n-20,n)]
        print('   now %d  HF/hist %.3f   hidden(prev block)/hist %.3f   HF mean %.1f hist mean %.1f'%(n,g.people.sum()/g.hst.sum(),hb.people.sum()/hb.hst.sum() if len(hb) else np.nan,g.people.mean(),g.hst.mean()))
# block bootstrap of Saturday growth for B,G (blocks of Sat 19) and of the gap
rng=np.random.default_rng(0)
S19=REL['2026-09-19']; F18=REL['2026-09-18']
blS=blocks_of(S19); blF=blocks_of(F18)
def growth_on(Gl,dl,de,Te,u,bl):
    keep=np.zeros(len(Gl),bool); idx=Gl.index.values
    G2=Gl.copy()
    mask=np.zeros(len(idx),bool)
    for (s,e) in bl: mask|=(idx>=s)&(idx<=e)
    G2.loc[~mask,:]=np.nan
    return growth_med(dl,de,u,G2,Te)
res={'cam_B':[],'cam_G':[]}
for it in range(200):
    bs=[blS[i] for i in rng.integers(0,len(blS),len(blS))]; bf=[blF[i] for i in rng.integers(0,len(blF),len(blF))]
    gs={c:growth_on(S19,'2026-09-19','2026-09-12',TS,c,bs) for c in ['cam_A','cam_C','cam_E','cam_F','cam_H','cam_B','cam_G']}
    gf={c:growth_on(F18,'2026-09-18','2026-09-11',TF,c,bf) for c in ['cam_A','cam_C','cam_E','cam_F','cam_H']}
    gp=np.median([np.log(gs[c])-np.log(gf[c]) for c in ['cam_A','cam_C','cam_E','cam_F','cam_H']])
    for u in res: res[u].append(gs[u]*np.exp(-gp))
for u in res:
    a=np.array(res[u]); print(u,'expected Fri growth bootstrap: median %.3f  80%% [%.3f, %.3f]'%(np.median(a),*np.quantile(a,[.1,.9])))
