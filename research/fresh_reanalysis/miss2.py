import miss_eval as M
from miss_eval import *
PART={'cam_A':['cam_E','cam_F'],'cam_E':['cam_A','cam_F'],'cam_F':['cam_E','cam_A'],
      'cam_B':['cam_G','cam_A'],'cam_G':['cam_B','cam_F'],'cam_D':['cam_A','cam_E']}
def partner(w=1.0,k=1,smooth_noisy=True):
    def f(G,d,c,a,b):
        kk=2 if (smooth_noisy and c in ['cam_H','cam_G','cam_J','cam_K','cam_M','cam_B','cam_C']) else 1
        base=lin(G,c,a,b,kk)
        for p in PART.get(c,[]):
            seg=G.loc[a-1:b+1,p]
            if seg.notna().all():
                lp=lin(G,p,a,b,1)
                # scale: level ratio near edges
                lc=np.nanmean([G.at[a-1,c],G.at[b+1,c]]); lpp=np.nanmean([G.at[a-1,p],G.at[b+1,p]])
                return base+w*(lc/lpp)*(G.loc[a:b,p].values-lp)
        return base
    return f
for w in [0.5,0.75,1.0]:
    evalm(partner(w),f'partner_w{w}')
evalm(partner(0.0),'smooth_noisy_only')
