"""Builds the HF-OG files and runs the causality audit.
  out/sub_fresh_fri_hfog.csv  = baseline + HF-OG on the 322 Friday cam_B / cam_G hidden-future rows (Jumu'ah-window rows unchanged);
                                Saturday rows byte-identical to the baseline.
  out/sub_fresh_sat_hfog.csv  = baseline + HF-OG on the 162 Saturday cam_D hidden-future rows; Friday rows byte-identical.
Shrinkage: log f is multiplied by k/(k+K0), k = number of non-Jumu'ah HF rows of this camera with now <= n (K0 = 30), then
clipped to +-0.30. Both use only rows <= n of the target day."""
import sys, hashlib
from hfog import *
K0=30; CLIP=0.30
BASE='../baseline/sub_r42_fri_flow_gopt.csv'
import argparse
def hfog_shrunk(Hdf,day,u,Gt=None,Go=None):
    raw,inf=hfog(Hdf,day,u,Gt,Go)
    x=Hdf[(Hdf.day==day)&(Hdf.camera==u)&(Hdf.kind=='hidden-future')].copy()
    x['jum']=jum_mask(day,x.minute_of_day.values)
    out=pd.Series(x.people.values.astype(float),index=x.id.values); fs=[]
    for r in inf.itertuples():
        if not np.isfinite(r.EG): fs.append(1.0); continue
        k=((x.now_minute<=r.now)&~x.jum).sum()
        lf=np.clip(np.log(r.factor)*k/(k+K0),-CLIP,CLIP); f=float(np.exp(lf)); fs.append(f)
        sel=(x.now_minute==r.now)&~x.jum
        out[x.id[sel].values]=np.round(x.loc[sel,'people'].values*f,3)
    inf['f_used']=fs
    return out,inf
def build(day,cams,Hdf):
    new={};infos={}
    for u in cams:
        s,inf=hfog_shrunk(Hdf,day,u); new.update(s.to_dict()); infos[u]=inf
    return new,infos
def write(sub,new,path):
    s=sub.copy(); s['people']=s.apply(lambda r: new.get(r.id,r.people),axis=1)
    assert len(s)==4457 and s.id.is_unique and np.isfinite(s.people).all() and (s.people>=0).all()
    s.to_csv(path,index=False,lineterminator='\n',float_format='%.3f')
    return s
if __name__=='__main__':
    ap=argparse.ArgumentParser(description='HF-OG builder. Default: baseline -> out/sub_fresh_fri_hfog.csv + out/sub_fresh_sat_hfog.csv')
    ap.add_argument('--base',default=BASE,help='any full submission file to apply HF-OG to (e.g. a final pick)')
    ap.add_argument('--tag',default='hfog',help='output suffix')
    a=ap.parse_args(); BASE=a.base
    sub=pd.read_csv(BASE); H=h.merge(sub,on='id')
    assert list(sub.id)==list(h.id) or set(sub.id)==set(h.id)
    newF,infF=build('2026-09-18',['cam_B','cam_G'],H)
    newS,infS=build('2026-09-19',['cam_D'],H)
    for k,v in {**infF,**infS}.items(): print(k); print(v.round(4).to_string(index=False))
    sF=write(sub,newF,f'out/sub_fresh_fri_{a.tag}.csv'); sS=write(sub,newS,f'out/sub_fresh_sat_{a.tag}.csv')
    # integrity: only the intended rows changed
    for nm,s,ids in [('fri',sF,newF),('sat',sS,newS)]:
        ch=s.people.values!=pd.read_csv(BASE).people.values
        chid=set(s.id[ch]); hh=h.set_index('id')
        print(nm,'rows changed',len(chid),'kinds',hh.loc[list(chid)].groupby(['day','kind','camera']).size().to_dict() if chid else {})
        print(nm,'sum people change on changed rows %+.1f'%(s.people[ch].sum()-pd.read_csv(BASE).people[ch].sum()))
    for p in [f'out/sub_fresh_fri_{a.tag}.csv',f'out/sub_fresh_sat_{a.tag}.csv',BASE]:
        print(p,hashlib.sha1(open(p,'rb').read()).hexdigest()[:12])
