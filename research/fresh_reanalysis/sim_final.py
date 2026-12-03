from hfog_factors import *
b=pd.read_csv('../baseline/sub_r42_fri_flow_gopt.csv'); H=h.merge(b,on='id')
x=H[(H.day=='2026-09-18')&(H.kind=='hidden-future')].reset_index(drop=True)
x['jum']=jum_mask('2026-09-18',x.minute_of_day.values)
base=x.people.values; ref=x.organizer_reference.values; cam=x.camera.values; jum=x.jum.values
win=(x.camera+'_'+x.now_minute.astype(str)).values; wins=np.unique(win)
F={'cam_B':0.9242,'cam_G':1.1286}; EPS={'cam_B':0.10,'cam_G':0.22}
# bootstrap spread of the rule (from g_level2): B growth 80% [0.975,1.081], G [1.12,1.315] -> log sd
SD={'cam_B':np.log(1.081/0.975)/2.56,'cam_G':np.log(1.315/1.12)/2.56}
rng=np.random.default_rng(1)
def run(sd_eta,trust,n=600,fac=F):
    d=[];r0=[]
    for _ in range(n):
        l={u:trust*np.log(F[u])+rng.normal(0,SD[u]) for u in F}
        lv=np.array([l[c] for c in cam]); lv[jum]=rng.normal(0,0.05)   # Jumu'ah rows: no systematic offset
        eta={w:rng.normal(0,sd_eta) for w in wins}
        y=base*np.exp(lv+np.array([eta[w] for w in win])+rng.normal(0,1,len(base))*np.array([EPS[c] for c in cam]))
        f=np.where(jum,1.0,np.array([fac[c] for c in cam]))
        den=np.abs(ref-y).sum(); r0.append(np.abs(base-y).sum()/den); d.append((np.abs(base*f-y).sum()-np.abs(base-y).sum())/den)
    d=np.array(d); return np.mean(r0),d.mean(),np.quantile(d,[.1,.9])
print('calibrate sd_eta so base HF ratio ~0.708 at trust 0.7')
for sd in [0.18,0.2,0.22,0.24]:
    print(sd,round(run(sd,0.7,200)[0],3))
for t in [1.0,0.7,0.5,0.25,0.0]:
    m0,dm,q=run(0.21,t)
    g=run(0.21,t,fac={'cam_B':0.92,'cam_G':0.92})  # what the old global x0.92 would have done in this world (all rows, approx)
    print('trust %.2f  HF ratio change %+.4f 80%% [%+.4f, %+.4f]  score %+.4f   | world check: global x0.92 non-Jumua %+.4f'%(t,dm,q[0],q[1],dm/4,g[1]))
