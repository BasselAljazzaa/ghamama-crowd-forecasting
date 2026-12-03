"""Madinah crowd holes: shared data, features, simulated holes and scoring.
Rule guard: forecast / hidden-future features are computed on rows <= now of the
same recording plus profiles from earlier (training) days only.
sample_submission.csv is deliberately never read for prediction."""
import numpy as np, pandas as pd, warnings, os
from prayer import times as _ptimes
warnings.filterwarnings('ignore')
D=os.environ.get('MADINAH_DATA','data/').rstrip('/')+'/'
UNITS=['cam_'+c for c in 'ABCDEFGHIJKLM']; UI={u:i for i,u in enumerate(UNITS)}
CORE=[UI['cam_'+c] for c in 'ABCDEFGH']
TRAIN_DAYS=['2026-09-04','2026-09-05','2026-09-11','2026-09-12']
PLACES={'cam_B':['cam_B','cam_G'],'cam_G':['cam_B','cam_G'],'cam_D':['cam_D']}

def nm(a,axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore'); return np.nanmean(a,axis=axis)

class Rec:
    def __init__(s,name,day,wd,V):
        s.name,s.day,s.wd,s.V=name,day,wd,V   # V: 1440 x 13 released values, nan otherwise
    def masked(s,R,name=None):
        return Rec(name or s.name,s.day,s.wd,np.where(R,s.V,np.nan))

def to_grid(df):
    V=np.full((1440,13),np.nan)
    V[df.minute_of_day.values,df.unit.map(UI).values]=df.people.values
    return V

def load():
    tr=pd.read_csv(D+'train.csv'); te=pd.read_csv(D+'test.csv')
    recs={}
    for r,g in tr.groupby('recording'): recs[r]=Rec(r,g.day.iloc[0],g.weekday.iloc[0],to_grid(g))
    for r,g in te.groupby('recording'): recs[r]=Rec(r,g.day.iloc[0],g.weekday.iloc[0],to_grid(g[g.id.isna()]))
    return recs,te[te.id.notna()].copy()

ALIGN=os.environ.get('ALIGN','1')=='1'
REFDAY='2026-09-11'; _PK=['dhuhr','asr','maghrib','isha']
_OFF={}
def offset(day):
    """minute -> shift that maps this day's clock onto the reference day's prayer-aligned clock"""
    if day not in _OFF:
        a=np.array([_ptimes(day)[k] for k in _PK]); r=np.array([_ptimes(REFDAY)[k] for k in _PK])
        _OFF[day]=np.rint(np.interp(np.arange(1440),a,r-a)).astype(int) if ALIGN else np.zeros(1440,int)
    return _OFF[day]
def to_aligned(day,V):
    o=offset(day); out=np.full_like(V,np.nan); t=np.arange(1440); tp=np.clip(t+o,0,1439)
    ok=np.isfinite(V).any(axis=1); out[tp[ok]]=V[ok]; return out
_DP={}
def dprof(prof,rec):
    key=(id(prof),rec.day)
    if key not in _DP:
        tp=np.clip(np.arange(1440)+offset(rec.day),0,1439); _DP[key]=(prof[rec.wd][tp],prof['all'][tp])
    return _DP[key]
_SRC={}
def src(u):
    """best single visible camera + L1 scale for a hidden target, from train.csv only (the reference recipe)"""
    if not _SRC:
        tr=pd.read_csv(D+'train.csv'); P=tr.pivot_table(index=['recording','minute_of_day'],columns='unit',values='people')
        for v in PLACES:
            best=(None,None,1e18)
            for c in [x for x in P.columns if x not in PLACES[v]]:
                q=P[[v,c]].dropna(); ks=np.quantile(q[v]/q[c],np.linspace(.02,.98,193))
                e=[np.abs(q[v]-k*q[c]).mean() for k in ks]; i=int(np.argmin(e))
                if e[i]<best[2]: best=(c,ks[i],e[i])
            _SRC[v]=(UI[best[0]],best[1])
    return _SRC[u]
def ref_series(V,u):
    c,k=src(u); ix=np.where(np.isfinite(V[:,c]))[0]
    if len(ix)==0: return np.full(1440,np.nan)
    return k*np.interp(np.arange(1440),ix,V[ix,c])
def pfeat(day,t):
    T=_ptimes(day); return {f'd_{k}':float(np.clip(t-T[k],-90,90)) for k in _PK}
def profiles(recs,exclude=()):
    """Smoothed log median per unit/minute built from training days only."""
    out={}
    for key,wd in [('all',None),('Fri','Fri'),('Sat','Sat')]:
        st=[np.log(to_aligned(r.day,r.V)) for r in recs.values() if r.day in TRAIN_DAYS and r.day not in exclude and (wd is None or r.wd==wd)]
        if not st: out[key]=np.full((1440,13),np.nan); continue
        with warnings.catch_warnings():
            warnings.simplefilter('ignore'); m=np.nanmedian(np.stack(st),axis=0)
        p=pd.DataFrame(m).rolling(11,center=True,min_periods=3).median().values
        out[key]=p
    # fall back to all-days where the weekday has no coverage
    for k in ('Fri','Sat'): out[k]=np.where(np.isnan(out[k]),out['all'],out[k])
    return out

def wm(V,a,b):
    """nanmean over rows a..b inclusive for every unit"""
    a=max(a,0); return nm(V[a:b+1],axis=0)

def last_val(V,i,j,maxback=60):
    for k in range(i,max(i-maxback,-1),-1):
        if np.isfinite(V[k,j]): return V[k,j],i-k
    return np.nan,np.nan

# ---------- forecast / hidden-future features (causal: rows <= now only) ----------
def causal_state(rec,now,prof):
    V=rec.V[:now+1]; ps,pa=dprof(prof,rec)
    st={}
    for w in (3,5,10,20): st[w]=wm(V,now-w+1,now)
    st['prev']=wm(V,now-70,now-31)
    logV=np.log(V)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        lev=nm(logV-pa[:now+1],axis=0)
        lev20=nm(logV[max(0,now-19):]-pa[max(0,now-19):now+1],axis=0)
    st['lev']=lev; st['lev20']=lev20
    tr3=np.log(st[3]/st[20])
    st['tr']=tr3
    st['tr_all']=nm(tr3[CORE]); st['lev_all']=nm(lev[CORE]); st['lev20_all']=nm(lev20[CORE])
    big=[UI[c] for c in ('cam_A','cam_E','cam_F')]
    st['tr_big']=nm(tr3[big]); st['n_vis']=np.isfinite(st[3][CORE]).sum()
    return st

def fc_rows(rec,now,j,hs,prof,st):
    """rows for one unit at one now, one per horizon"""
    ps,pa=dprof(prof,rec); V=rec.V
    last,age=last_val(V[:now+1],now,j)
    m3,m5,m10,m20=st[3][j],st[5][j],st[10][j],st[20][j]
    base=m5 if np.isfinite(m5) else (m10 if np.isfinite(m10) else last)
    sd=np.nanstd(V[max(0,now-14):now+1,j]) if np.isfinite(V[max(0,now-14):now+1,j]).any() else np.nan
    rows=[]
    gp_now=nm(pa[now,CORE])
    for h in hs:
        t=now+h
        rows.append(dict(u=j,h=h,now=now,t=t,fri=int(rec.wd=='Fri'),**pfeat(rec.day,t),
          l_base=np.log(base),age=age,
          r_last=np.log(last/base),r3=np.log(m3/base),r10=np.log(m10/base),r20=np.log(m20/base),
          r_prev=np.log(st['prev'][j]/base),cv=sd/base,
          lev=st['lev'][j],lev20=st['lev20'][j],lev_all=st['lev_all'],lev20_all=st['lev20_all'],
          lev_gap=st['lev20'][j]-st['lev'][j],
          tr=st['tr'][j],tr_all=st['tr_all'],tr_big=st['tr_big'],n_vis=st['n_vis'],
          ps_chg=ps[t,j]-ps[now,j],pa_chg=pa[t,j]-pa[now,j],
          ps_now=np.log(base)-ps[now,j],pa_now=np.log(base)-pa[now,j],
          gp_chg=nm(pa[t,CORE])-gp_now,gs_chg=nm(ps[t,CORE])-nm(ps[now,CORE]),
          pa_t=pa[t,j],
          **{f'tr_{k}':st['tr'][c] for k,c in zip('ABCDEFGH',CORE)}))
    return rows,base

FC_DROP=['now','t']
def forecast_X(rec,items,prof):
    """items: list of (now, j, hs). returns X,base aligned with concat hs"""
    rows,bases=[],[]; cache={}
    for now,j,hs in items:
        if now not in cache: cache[now]=causal_state(rec,now,prof)
        r,b=fc_rows(rec,now,j,hs,prof,cache[now]); rows+=r; bases+=[b]*len(r)
    return pd.DataFrame(rows),np.array(bases)

def hf_rows(rec,now,j,hs,prof,st):
    ps,pa=dprof(prof,rec); rows=[]
    c_,k_=src(UNITS[j]); lv=last_val(rec.V[:now+1],now,c_,maxback=120)[0]; lref=np.log(k_*lv) if np.isfinite(lv) else np.nan
    lref5=np.log(k_*st[5][c_])
    vis=[c for c in range(13) if np.isfinite(st[10][c])]
    for h in hs:
        t=now+h
        d=dict(u=j,h=h,now=now,t=t,fri=int(rec.wd=='Fri'),**pfeat(rec.day,t),
          pa_t=pa[t,j],ps_t=ps[t,j],pa_chg=pa[t,j]-pa[now,j],ps_chg=ps[t,j]-ps[now,j],
          lev_all=st['lev_all'],lev20_all=st['lev20_all'],tr_all=st['tr_all'],tr_big=st['tr_big'],
          gp_chg=nm(pa[t,CORE])-nm(pa[now,CORE]),l_ref=lref,l_ref5=lref5,ref_dev=lref-pa[now,j])
        for k,c in zip('ABCDEFGH',CORE):
            d[f'l5_{k}']=np.log(st[5][c]); d[f'lev_{k}']=st['lev20'][c]; d[f'tr_{k}']=st['tr'][c]; d[f'levd_{k}']=st['lev'][c]
        for k,c in zip('IJKLM',range(8,13)): d[f'l5_{k}']=np.log(st[5][c])
        rows.append(d)
    return rows

def hf_X(rec,items,prof):
    rows=[];cache={}
    for now,j,hs in items:
        if now not in cache: cache[now]=causal_state(rec,now,prof)
        rows+=hf_rows(rec,now,j,hs,prof,cache[now])
    return pd.DataFrame(rows)

# ---------- hidden features (whole released table allowed) ----------
def hidden_X(rec,j,ts,prof):
    """V must already have the hidden place removed"""
    ps,pa=dprof(prof,rec); V=rec.V; L=np.log(V)
    dev=L-pa
    dayl=nm(dev,axis=0); rows=[]
    R=ref_series(V,UNITS[j]); LR=np.log(R)
    for t in ts:
        w2=nm(L[t-2:t+3],axis=0); w7=nm(L[t-7:t+8],axis=0); d2=nm(dev[t-2:t+3],axis=0); d7=nm(dev[t-7:t+8],axis=0)
        d=dict(u=j,t=t,fri=int(rec.wd=='Fri'),**pfeat(rec.day,t),pa_t=pa[t,j],ps_t=ps[t,j],
               day_all=nm(dayl[CORE]),loc2=nm(d2[CORE]),loc7=nm(d7[CORE]),
               big2=nm(d2[[0,4,5]]),small2=nm(d2[[2,7]]),
               gp_t=nm(pa[t,CORE]),l_ref=LR[t],l_ref5=np.log(nm(R[t-2:t+3])),ref_dev=LR[t]-pa[t,j])
        for k,c in zip('ABCDEFGH',CORE):
            d[f'l2_{k}']=w2[c]; d[f'd2_{k}']=d2[c]; d[f'd7_{k}']=d7[c]; d[f'day_{k}']=dayl[c]
        for k,c in zip('IJKLM',range(8,13)): d[f'l2_{k}']=w2[c]; d[f'l7_{k}']=w7[c]
        rows.append(d)
    return pd.DataFrame(rows)

# ---------- missing features ----------
def edge(V,t,j,step,n=3,maxd=6):
    vals=[];k=t
    for _ in range(maxd):
        k+=step
        if 0<=k<1440 and np.isfinite(V[k,j]):
            vals.append((k,V[k,j]))
            if len(vals)==n: break
    return vals

def missing_X(rec,items,prof):
    """items: (t,j). V must have the hole removed. Edge search reaches up to 40 min."""
    V=rec.V; ps,pa=dprof(prof,rec); rows=[];bases=[];interps=[]
    idx={}
    for j in range(13):
        idx[j]=np.where(np.isfinite(V[:,j]))[0]
    for t,j in items:
        ix=idx[j]; p=np.searchsorted(ix,t)
        a=ix[p-1] if p>0 else None; b=ix[p] if p<len(ix) else None
        if a is None and b is None: rows.append({});bases.append(np.nan);interps.append(np.nan);continue
        if a is None: a=b
        if b is None: b=a
        va,vb=V[a,j],V[b,j]; g=max(b-a,1); w=(t-a)/g
        itp=va+(vb-va)*w
        L=ix[max(p-3,0):p]; L=L[a-L<=4] if p>0 else L
        Rr=ix[p:p+3]; Rr=Rr[Rr-b<=4] if p<len(ix) else Rr
        ea=nm(V[L,j]) if len(L) else va
        eb=nm(V[Rr,j]) if len(Rr) else vb
        sm=ea+(eb-ea)*w
        base=itp
        d=dict(u=j,t=t,fri=int(rec.wd=='Fri'),gap=g,pos=w,dl=t-a,dr=b-t,n_a=len(L),n_b=len(Rr),
               r_sm=np.log(sm/base),r_a=np.log(va/base),r_b=np.log(vb/base),r_ea=np.log(ea/base),r_eb=np.log(eb/base),l_base=np.log(base),
               pa_res=pa[t,j]-(pa[a,j]+(pa[b,j]-pa[a,j])*w),ps_res=ps[t,j]-(ps[a,j]+(ps[b,j]-ps[a,j])*w))
        res=[];res1=[]
        for k,c in zip('ABCDEFGHIJKLM',range(13)):
            d[f'res_{k}']=np.nan; d[f'res1_{k}']=np.nan
            if c==j or not np.isfinite(V[a,c]) or not np.isfinite(V[b,c]): continue
            ec=nm(V[max(a-2,0):a+1,c]); ed=nm(V[b:b+3,c]); e=ec+(ed-ec)*w
            r=np.log(nm(V[t-1:t+2,c])/e); r1=np.log(V[t,c]/e)
            d[f'res_{k}']=r; d[f'res1_{k}']=r1
            if np.isfinite(r): res.append(r)
            if np.isfinite(r1): res1.append(r1)
        d['res_mean']=np.mean(res) if res else np.nan; d['res_med']=np.median(res) if res else np.nan; d['n_res']=len(res)
        d['res1_mean']=np.mean(res1) if res1 else np.nan
        sm=itp
        rows.append(d);bases.append(sm);interps.append(itp)
    return pd.DataFrame(rows),np.array(bases),np.array(interps)

# ---------- metric ----------
def score(rows):
    """rows: DataFrame kind,y,p,ref -> per-kind ratio and mean"""
    res={}
    for k in ['forecast','hidden','hidden-future','missing']:
        g=rows[rows.kind==k]
        res[k]=np.abs(g.y-g.p).mean()/np.abs(g.y-g.ref).mean()
    res['score']=np.mean(list(res.values())); return res
