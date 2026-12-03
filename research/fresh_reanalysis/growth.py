exec(open('weekday_ratio.py').read().split("mins=np.arange")[0])
segs={'pre-dhuhr':(660,730),'jumua':(730,840),'aft':(840,935),'asr':(935,1090),'maghrib':(1090,1185),'isha':(1185,1275)}
out=[]
for tday,trday,TT,GG in [('2026-09-18','2026-09-11',TF,F),('2026-09-19','2026-09-12',TS,S)]:
    for c in 'ABCDEFGH':
        c='cam_'+c
        for nm,(a,b) in segs.items():
            m=np.arange(a,b); y=GG.loc[m,c].values; x=onto(TT,trday,tday,c,m)
            ok=np.isfinite(y)&np.isfinite(x)
            out.append((tday[-2:],c,nm,ok.sum(),np.sum(y[ok])/np.sum(x[ok]) if ok.sum()>5 else np.nan))
O=pd.DataFrame(out,columns=['day','cam','seg','n','growth'])
pd.set_option('display.width',200)
print(O.pivot_table(index='cam',columns=['day','seg'],values='growth').round(2).to_string())
# overall growth excluding jumua/pre-dhuhr
for d in ['18','19']:
    print(d, O[(O.day==d)&O.seg.isin(['aft','asr','maghrib','isha'])].groupby('cam').apply(lambda g:(g.growth*g.n).sum()/g.n.sum()).round(3).to_dict())
