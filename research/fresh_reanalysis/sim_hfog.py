"""Expected effect of HF-OG on the Friday HF ratio under a calibrated noise model.
truth y_i = base_i * exp(l_u + eta_w + eps_i); l_u = true day-level offset (log), drawn from the bootstrap of the rule;
eta_w window-level deviation, eps_i minute noise. sd(eta) is calibrated so that E[sum|base-y| / sum|ref-y|] = 0.708 (board)."""
from common import *
tr,te,h,pt=load(); b=pd.read_csv('../baseline/sub_r42_fri_flow_gopt.csv'); H=h.merge(b,on='id')
x=H[(H.day=='2026-09-18')&(H.kind=='hidden-future')].reset_index(drop=True)
base=x.people.values; ref=x.organizer_reference.values; cam=x.camera.values; win=(x.camera+'_'+x.now_minute.astype(str)).values
F={'cam_B':0.918,'cam_G':1.148}
# rule level offsets relative to base (log) with bootstrap spread: B rule 1.026 [0.975,1.081]/1.108, G 1.212 [1.12,1.315]/1.057
MU={'cam_B':np.log(1.018/1.108),'cam_G':np.log(1.214/1.057)}; SD={'cam_B':np.log(1.081/0.975)/2.56,'cam_G':np.log(1.315/1.12)/2.56}
EPS={'cam_B':0.10,'cam_G':0.22}
rng=np.random.default_rng(0); wins=np.unique(win)
def run(sd_eta,trust=1.0,n=400,f_scale=1.0):
    r0=[];r1=[]
    for _ in range(n):
        l={u:trust*MU[u]+rng.normal(0,SD[u]) for u in MU}
        eta={w:rng.normal(0,sd_eta) for w in wins}
        y=base*np.exp(np.array([l[c] for c in cam])+np.array([eta[w] for w in win])+rng.normal(0,1,len(base))*np.array([EPS[c] for c in cam]))
        den=np.abs(ref-y).sum(); f=np.array([F[c]**f_scale for c in cam])
        r0.append(np.abs(base-y).sum()/den); r1.append(np.abs(base*f-y).sum()/den)
    r0=np.array(r0); r1=np.array(r1); return r0.mean(),(r1-r0).mean(),np.quantile(r1-r0,[.1,.5,.9])
for sd in [0.15,0.2,0.25,0.3,0.35]:
    m0,d,q=run(sd,n=200); print('sd_eta %.2f  base HF ratio %.3f  change %.4f  [%.4f %.4f %.4f]'%(sd,m0,d,*q))
print('--- sd_eta 0.22 (calibrated), varying how right the rule is (trust = share of the rule offset that is real)')
for t in [1.0,0.5,0.0]:
    m0,d,q=run(0.22,trust=t,n=400); print('trust %.1f  base %.3f  HF change %.4f  80%% [%.4f, %.4f]  -> score change %.4f'%(t,m0,d,q[0],q[2],d/4))
print('--- check against the board: global HF x0.92 measured +0.020 on the Friday HF ratio (0.734 -> 0.739)')
for t in [1.0,0.75,0.5,0.25,0.0]:
    F={'cam_B':0.92,'cam_G':0.92}
    m0,d,q=run(0.22,trust=t,n=400)
    F={'cam_B':0.918,'cam_G':1.148}
    m0b,d2,q2=run(0.22,trust=t,n=400)
    print('trust %.2f  sim(global x0.92) %.4f [%.4f,%.4f]   sim(HF-OG) %.4f'%(t,d,q[0],q[2],d2))
