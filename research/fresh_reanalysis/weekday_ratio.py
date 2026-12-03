from fc_methods import *
F=grid(te,'2026-09-18'); S=grid(te,'2026-09-19')
TF=TG['20260911_1100'][2]; TS=TG['20260912_1100'][2]
def onto(Gsrc,dsrc,ddst,c,mins):
    src=warp(mins,ddst,dsrc,pt); s=Gsrc[c].rolling(3,center=True,min_periods=1).mean()
    v=np.interp(src,s.index.values,s.values); 
    # nan where source nan
    nn=np.interp(src,s.index.values,s.isna().astype(float).values)>0
    v[nn]=np.nan; return v
mins=np.arange(660,1275)
# Sat minutes mapped onto Fri; windows by phase
segs={'pre-dhuhr':(660,730),'jumua':(730,840),'aft':(840,935),'asr':(935,1090),'maghrib':(1090,1185),'isha':(1185,1275)}
rows=[]
for c in CAMS:
    for nm,(a,b) in segs.items():
        m=np.arange(a,b)  # Saturday-19 minutes
        s19=S.loc[m,c].values; f18=onto(F,'2026-09-18','2026-09-19',c,m)
        m2=np.arange(a,b)   # Sat-12 minutes (use Sat12-equivalent of sat19 minutes)
        m12=warp(m,'2026-09-19','2026-09-12',pt).round().astype(int)
        s12=TS[c].reindex(m12).values if c in TS else np.full(len(m),np.nan)
        f11=onto(TF,'2026-09-11','2026-09-12',c,m12) if c in TF else np.full(len(m),np.nan)
        ok1=np.isfinite(s19)&np.isfinite(f18); ok2=np.isfinite(s12)&np.isfinite(f11)
        r_test=np.nansum(s19[ok1])/np.nansum(f18[ok1]) if ok1.sum()>5 else np.nan
        r_tr=np.nansum(s12[ok2])/np.nansum(f11[ok2]) if ok2.sum()>5 else np.nan
        # train-to-test growth, Friday and Saturday
        rows.append((c,nm,ok1.sum(),r_test,ok2.sum(),r_tr))
R=pd.DataFrame(rows,columns=['cam','seg','n_test','Sat19/Fri18','n_tr','Sat12/Fri11'])
pd.set_option('display.width',200)
print(R.pivot(index='cam',columns='seg',values='Sat19/Fri18').round(2))
print(R.pivot(index='cam',columns='seg',values='Sat12/Fri11').round(2))
