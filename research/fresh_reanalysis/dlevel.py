exec(open('weekday_ratio.py').read().split("pd.set_option")[0])
b=pd.read_csv('../baseline/sub_r42_fri_flow_gopt.csv'); H=h.merge(b,on='id')
x=H[(H.day=='2026-09-19')&(H.camera=='cam_D')].copy()
x['f18']=onto(F,'2026-09-18','2026-09-19','cam_D',x.minute_of_day.values)
x['seg']=pd.cut(x.minute_of_day,[a for a,b in segs.values()]+[1275],labels=list(segs),right=False)
P=R.set_index(['cam','seg'])
out=[]
for sg,g in x.groupby('seg',observed=True):
    rD=P.loc[('cam_D',sg),'Sat12/Fri11']
    aef_te=np.mean([P.loc[(c,sg),'Sat19/Fri18'] for c in ['cam_A','cam_E','cam_F']]); aef_tr=np.mean([P.loc[(c,sg),'Sat12/Fri11'] for c in ['cam_A','cam_E','cam_F']])
    ok=g.f18.notna()
    for k in ['hidden','hidden-future']:
        gg=g[ok&(g.kind==k)]
        if len(gg)==0: continue
        out.append((sg,k,len(gg),gg.people.mean(),gg.organizer_reference.mean(),gg.f18.mean(),rD,aef_te/aef_tr,gg.f18.mean()*rD,gg.f18.mean()*rD*aef_te/aef_tr))
O=pd.DataFrame(out,columns=['seg','kind','n','base','ref','D_fri18','rD_tr','aef_corr','est1','est2'])
print(O.round(2).to_string())
for k in ['hidden','hidden-future']:
    o=O[O.kind==k]; w=o.n
    print(k,'base',(o.base*w).sum()/w.sum(),'est1',(o.est1*w).sum()/w.sum(),'est2',(o.est2*w).sum()/w.sum())
