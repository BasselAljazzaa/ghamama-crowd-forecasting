"""Simulated holes: transplant real test layouts onto training days, plus random masks for training examples."""
import numpy as np, pandas as pd
from lib import *
REF_K={'cam_B':('cam_D',0.85807),'cam_G':('cam_E',0.03117),'cam_D':('cam_B',1.16541)}

def layout(holes,r):
    return holes[holes.recording==r].copy()

def transplant(src,lay,relV):
    """src: fully observed training Rec. lay: test hole table. relV: test Rec with released values"""
    R=np.isfinite(relV.V)&np.isfinite(src.V)
    m=src.masked(R,name=src.name+'|'+lay.recording.iloc[0])
    h=lay.copy(); h['j']=h.unit.map(UI); h['y']=src.V[h.minute_of_day.values,h.j.values]
    h=h[np.isfinite(h.y)&(h.j<8)]
    return m,h

def add_refs(m,h):
    V=m.V; out=[]
    for i,x in h.iterrows():
        j,t=x.j,x.minute_of_day
        if x.kind=='forecast': r=last_val(V,int(x.now_minute_of_day),j,maxback=60)[0]
        elif x.kind=='missing':
            ix=np.where(np.isfinite(V[:,j]))[0]; r=np.interp(t,ix,V[ix,j])
        else:
            c,k=REF_K[x.unit]; c=UI[c]; ix=np.where(np.isfinite(V[:,c]))[0]
            if len(ix)==0: c=UI['cam_E']; k=dict(cam_B=.0967,cam_D=.1206,cam_G=.0312)[x.unit]; ix=np.where(np.isfinite(V[:,c]))[0]
            tt=t if x.kind=='hidden' else int(x.now_minute_of_day)
            r=k*np.interp(tt,ix,V[ix,c])
        out.append(r)
    h=h.copy(); h['ref']=out; return h

def random_mask(rec,rng,hide=True):
    """cycle mask like the test layout: released block, 15 forecast, 15 blank; hide one place. returns masked Rec, nows"""
    V=rec.V; obs=np.where(np.isfinite(V).any(axis=1))[0]; a,b=obs.min(),obs.max()
    R=np.zeros((1440,13),bool); nows=[]; t=a+rng.integers(0,40)-20
    t=max(t,a)
    while t<=b:
        L=rng.integers(20,30); e=min(t+L-1,b)
        R[t:e+1]=True; nows.append(e); t=e+31
    hid=[]
    if hide:
        hid=[['cam_B','cam_G'],['cam_D']][rng.integers(2)]
        for u in hid: R[:,UI[u]]=False
    return rec.masked(R,name=rec.name),nows,hid
