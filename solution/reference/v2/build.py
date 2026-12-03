"""Build training examples per fold (exclude one training day) and for the final fit; caches to pickle."""
import os,sys,pickle,numpy as np,pandas as pd
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lib import *; from sim import *
HS=list(range(1,16))
def blocks(rec,maxgap=3):
    ts=np.where(np.isfinite(rec.V).any(axis=1))[0]; out=[];s=ts[0];p=ts[0]
    for t in ts[1:]:
        if t-p>maxgap: out.append((s,p)); s=t
        p=t
    out.append((s,p)); return out
def fc_examples(m,truth,nows,hid,prof):
    items=[];ys=[]
    for now in nows:
        for j in range(13):
            if UNITS[j] in hid: continue
            l,age=last_val(m.V[:now+1],now,j)
            if not np.isfinite(l) or age>5: continue
            hs=[h for h in HS if np.isfinite(truth[now+h,j])]
            if hs: items.append((now,j,hs)); ys+=list(truth[[now+h for h in hs],j])
    if not items: return None
    X,b=forecast_X(m,items,prof); X['y']=ys; X['base']=b; return X
def hf_examples(m,truth,nows,targets,prof):
    items=[];ys=[]
    for now in nows:
        for u in targets:
            j=UI[u]; hs=[h for h in HS if np.isfinite(truth[now+h,j])]
            if hs: items.append((now,j,hs)); ys+=list(truth[[now+h for h in hs],j])
    if not items: return None
    X=hf_X(m,items,prof); X['y']=ys; return X
def hid_examples(m,truth,u,prof):
    j=UI[u]; ts=np.where(np.isfinite(truth[:,j])&np.isfinite(m.V).any(axis=1))[0]
    if len(ts)==0: return None
    X=hidden_X(m,j,ts,prof); X['y']=truth[ts,j]; return X
def miss_examples(m,rng,prof,hid):
    frames=[]; bl=blocks(m)
    for a,b in bl:
        if b-a<9: continue
        for j in range(13):
            if UNITS[j] in hid or np.isfinite(m.V[a:b+1,j]).sum()<8: continue
            for _ in range(2):
                L=rng.integers(5,min(21,b-a-1)); s=rng.integers(a+1,b-L+1)  # at least one edge on each side
                saved=m.V.copy()
                m.V[s:s+L,j]=np.nan
                for c in range(13):      # sometimes other cameras drop at the same time, as in the test layout
                    if c!=j and rng.random()<.15: m.V[s+rng.integers(-2,3):s+L+rng.integers(-2,3),c]=np.nan
                ts=[t for t in range(s,s+L) if np.isfinite(saved[t,j])]
                if ts:
                    X,bb,itp=missing_X(m,[(t,j) for t in ts],prof)
                    X['y']=saved[ts,j]; X['base']=bb; X['itp']=itp; frames.append(X)
                m.V=saved
    return pd.concat(frames,ignore_index=True) if frames else None
def build(recs,exclude,seed=0,nmask=6):
    rng=np.random.default_rng(seed); prof=profiles(recs,exclude=(exclude,) if exclude else ())
    F,HF,HD,MS=[],[],{u:[] for u in PLACES},[]
    for r,rec in recs.items():
        if rec.day==exclude: continue
        tag=dict(rec=r)
        if rec.day in TRAIN_DAYS:
            for k in range(nmask):
                m,nows,hid=random_mask(rec,rng)
                x=fc_examples(m,rec.V,nows,hid,prof);  F.append(x.assign(**tag)) if x is not None else 0
                x=miss_examples(m,rng,prof,hid);        MS.append(x.assign(**tag)) if x is not None else 0
                y=hf_examples(m,rec.V,nows,hid,prof);   HF.append(y.assign(**tag)) if y is not None else 0
                for u in hid:
                    x=hid_examples(m,rec.V,u,prof);     HD[u].append(x.assign(**tag)) if x is not None else 0
        else:
            hid=[u for u in PLACES if not np.isfinite(rec.V[:,UI[u]]).any()]
            bl=blocks(rec); nows=[n for a,b in bl for n in range(a+4,b,2)]
            x=fc_examples(rec,rec.V,nows,hid,prof); F.append(x.assign(**tag))
            x=miss_examples(rec,rng,prof,hid); MS.append(x.assign(**tag))
            vis=[u for u in PLACES if u not in hid]
            for u in vis:
                R=np.isfinite(rec.V).copy()
                for w in PLACES[u]: R[:,UI[w]]=False
                m=rec.masked(R)
                y=hf_examples(m,rec.V,nows,[u],prof); HF.append(y.assign(**tag))
                x=hid_examples(m,rec.V,u,prof); HD[u].append(x.assign(**tag))
    return dict(F=pd.concat(F,ignore_index=True),HF=pd.concat(HF,ignore_index=True),
                HD={u:pd.concat(v,ignore_index=True) for u,v in HD.items()},MS=pd.concat(MS,ignore_index=True),prof=prof)
if __name__=='__main__':
    recs,holes=load()
    for ex in ['2026-09-11','2026-09-12','2026-09-18','2026-09-19',None]:
        b=build(recs,ex); pickle.dump(b,open(f'cache_{ex}.pkl','wb'))
        print(ex,len(b['F']),len(b['HF']),{u:len(v) for u,v in b['HD'].items()},len(b['MS']),flush=True)
