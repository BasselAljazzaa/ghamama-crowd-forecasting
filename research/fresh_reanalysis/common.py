import pandas as pd, numpy as np, os
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D=os.path.join(ROOT,'data_clean')
CAMS=['cam_'+c for c in 'ABCDEFGHIJKLM']
def load():
    tr=pd.read_csv(os.path.join(D,'train_wide_by_minute.csv'))
    te=pd.read_csv(os.path.join(D,'test_released_wide_by_minute.csv'))
    h=pd.read_csv(os.path.join(D,'test_holes_to_predict.csv'))
    pt=pd.read_csv(os.path.join(D,'prayer_times_minute_of_day.csv')).set_index('day')
    return tr,te,h,pt
def grid(df,day,rec=None):
    """minute x camera matrix (index minute_of_day 660..1274) for one recording"""
    g=df[df.day==day] if rec is None else df[df.recording==rec]
    g=g.set_index('minute_of_day').reindex(range(660,1275))
    return g[[c for c in CAMS if c in g.columns]].reindex(columns=CAMS)
def score(df,pred_col='pred',ref_col='organizer_reference',true_col='true'):
    out={}
    for k,g in df.groupby('kind'):
        out[k]=np.abs(g[pred_col]-g[true_col]).sum()/np.abs(g[ref_col]-g[true_col]).sum()
    out['mean']=np.mean([out[k] for k in out])
    return out

PR=['dhuhr','asr','maghrib','isha']
def warp(m,day_from,day_to,pt):
    """map minute-of-day on day_from to the prayer-equivalent minute on day_to (piecewise linear on prayer anchors)"""
    a=np.array([pt.loc[day_from,p] for p in PR]); b=np.array([pt.loc[day_to,p] for p in PR])
    a=np.r_[a[0]-600,a,a[-1]+600]; b=np.r_[b[0]-600,b,b[-1]+600]
    return np.interp(m,a,b)
TRAIN_FULL={'Fri':('2026-09-11','20260911_1100'),'Sat':('2026-09-12','20260912_1100')}
def all_train_grids(tr):
    out={}
    for rec,g in tr.groupby('recording'):
        day=g.day.iloc[0]
        G=g.set_index('minute_of_day').reindex(range(240,1300))[[c for c in CAMS if c in g.columns]].reindex(columns=CAMS)
        out[rec]=(day,g.weekday.iloc[0],G)
    return out
def blocks_of(G,col=None):
    """released blocks: contiguous minutes where any camera has data"""
    ok=G.notna().any(axis=1).values; idx=G.index.values
    bl=[];s=None
    for i,o in zip(idx,ok):
        if o and s is None: s=i
        if not o and s is not None: bl.append((s,prev)); s=None
        prev=i
    if s is not None: bl.append((s,prev))
    return bl
