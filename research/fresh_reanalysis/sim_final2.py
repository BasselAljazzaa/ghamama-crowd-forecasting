from build_hfog import *
sub=pd.read_csv(BASE); H0=h.merge(sub,on='id'); new=pd.read_csv('out/sub_fresh_fri_hfog.csv').set_index('id').people
x=H0[(H0.day=='2026-09-18')&(H0.kind=='hidden-future')].reset_index(drop=True)
x['new']=new.reindex(x.id).values; x['jum']=jum_mask('2026-09-18',x.minute_of_day.values)
# 'rule' offset per row = unshrunk causal factor of its cycle
rule={}
for u in ['cam_B','cam_G']:
    _,inf=hfog(H0,'2026-09-18',u); rule.update({(u,int(r.now)):r.factor for r in inf.itertuples()})
x['rule']=[rule[(c,int(n))] for c,n in zip(x.camera,x.now_minute)]
base=x.people.values; newv=x.new.values; ref=x.organizer_reference.values; cam=x.camera.values; jum=x.jum.values
win=(x.camera+'_'+x.now_minute.astype(str)).values; wins=np.unique(win)
SD={'cam_B':np.log(1.081/0.975)/2.56,'cam_G':np.log(1.315/1.12)/2.56}; EPS={'cam_B':0.10,'cam_G':0.22}
rng=np.random.default_rng(3)
def run(sd_eta,trust,n=800):
    d=[];r0=[]
    for _ in range(n):
        lu={u:rng.normal(0,SD[u]) for u in SD}
        lv=trust*np.log(x.rule.values)+np.array([lu[c] for c in cam]); lv[jum]=rng.normal(0,0.05)
        eta={w:rng.normal(0,sd_eta) for w in wins}
        y=base*np.exp(lv+np.array([eta[w] for w in win])+rng.normal(0,1,len(base))*np.array([EPS[c] for c in cam]))
        den=np.abs(ref-y).sum(); r0.append(np.abs(base-y).sum()/den); d.append((np.abs(newv-y).sum()-np.abs(base-y).sum())/den)
    d=np.array(d); return np.mean(r0),d.mean(),np.quantile(d,[.1,.9])
for t in [1.0,0.7,0.5,0.0]:
    m0,dm,q=run(0.22,t); print('trust %.1f base HF %.3f  HF change %+.4f 80%% [%+.4f,%+.4f]  score %+.4f [%+.4f,%+.4f]'%(t,m0,dm,q[0],q[1],dm/4,q[0]/4,q[1]/4))
print('people moved: B %+.1f  G %+.1f'%((x.new-x.people)[x.camera=='cam_B'].sum(),(x.new-x.people)[x.camera=='cam_G'].sum()))
