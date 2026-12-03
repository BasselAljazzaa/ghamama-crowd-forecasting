from blocklev import *
def pooled_shift(day_src,u,anchors=('cam_A','cam_C','cam_E','cam_F','cam_H'),exclude_jumua=True):
    """day-level log ratio shift of u vs anchors on test day day_src relative to the same-weekday train day,
    pooled over all released minutes (u and Y both visible), minutes warped by prayer times."""
    G=REL[day_src]; trd=TRAIN_FULL[wk(day_src)][0]; T=[g for d,g in ALLSRC if d==trd][0]
    out={}
    for Y in anchors:
        s=G[[u,Y]].dropna()
        if exclude_jumua: s=s[(s.index<pt.loc[day_src,'dhuhr']-10)|(s.index>pt.loc[day_src,'dhuhr']+90)]
        w=np.round(warp(s.index.values.astype(float),day_src,trd,pt)).astype(int)
        t=T.reindex(w)[[u,Y]]; ok=t.notna().all(1).values
        out[Y]=np.log(s[u].values[ok].sum()/s[Y].values[ok].sum())-np.log(t[u].values[ok].sum()/t[Y].values[ok].sum())
    return out
for ds,u in [('2026-09-19','cam_B'),('2026-09-19','cam_G'),('2026-09-18','cam_D')]:
    o=pooled_shift(ds,u); print(ds,u,{k[-1]:round(np.exp(v),3) for k,v in o.items()},'geo-mean x%.3f'%np.exp(np.mean(list(o.values()))))
    o=pooled_shift(ds,u,anchors=('cam_A','cam_E','cam_F')); print('   AEF only x%.3f'%np.exp(np.mean(list(o.values()))))
# visible-anchor growth on each test day (test vs train, same weekday) to see whether anchors moved the same on Fri and Sat
for ds in ['2026-09-18','2026-09-19']:
    print(ds,'anchor/A shifts',{Y[-1]:round(np.exp(v),3) for Y,v in pooled_shift(ds,'cam_A',anchors=('cam_C','cam_E','cam_F','cam_H')).items()})
