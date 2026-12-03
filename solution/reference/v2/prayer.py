"""Madinah prayer times, computed astronomically (no downloaded data, no timetable, no API).

Method and convention (the only external input of any upload file; named in the forum thread):
  * Sun position: the low-precision solar formulas of the U.S. Naval Observatory / Astronomical Almanac
    (mean anomaly, ecliptic longitude, obliquity, right ascension -> declination and equation of time),
    evaluated at local noon of the given date. Accuracy about one minute.
  * Location: latitude 24.4672 N, longitude 39.6112 E (Madinah, near Masjid an-Nabawi); time zone
    UTC+3 (Arabia Standard Time, no daylight saving).
  * Dhuhr   = solar noon (12 + TZ - LON/15 - equation of time), no extra minutes added.
  * Asr     = sun altitude where an object's shadow equals its length + its noon shadow
              (shadow factor 1, the Umm al-Qura / standard convention).
  * Maghrib = sunset, sun altitude -0.833 degrees (refraction + solar radius).
  * Isha    = Maghrib + 90 minutes (Umm al-Qura convention outside Ramadan).
  * (evaluation.prayer_times also gives Fajr: sun 18.5 degrees below the horizon, Umm al-Qura.)
Same formula as evaluation.prayer_times (identical numbers)."""
import numpy as np, datetime as dt
LAT,LON,TZ=24.4672,39.6112,3
def _sun(jd):
    d=jd-2451545.0; g=np.radians((357.529+0.98560028*d)%360); q=(280.459+0.98564736*d)%360
    L=np.radians((q+1.915*np.sin(g)+0.020*np.sin(2*g))%360); e=np.radians(23.439-0.00000036*d)
    ra=np.degrees(np.arctan2(np.cos(e)*np.sin(L),np.cos(L)))/15; decl=np.arcsin(np.sin(e)*np.sin(L))
    eqt=q/15-(ra%24); eqt=(eqt+12)%24-12; return decl,eqt
def times(day):
    y,m,d=map(int,day.split('-')); jd=dt.date(y,m,d).toordinal()+1721424.5-LON/360
    decl,eqt=_sun(jd+0.5); noon=12+TZ-LON/15-eqt; la=np.radians(LAT)
    def ha(alt): return np.degrees(np.arccos((np.sin(np.radians(alt))-np.sin(la)*np.sin(decl))/(np.cos(la)*np.cos(decl))))/15
    asr_alt=np.degrees(np.arctan(1/(1+np.tan(abs(la-decl)))))
    T=dict(dhuhr=noon,asr=noon+ha(asr_alt),maghrib=noon+ha(-0.833)); T['isha']=T['maghrib']+1.5
    return {k:v*60 for k,v in T.items()}   # minute of day
if __name__=='__main__':
    for d in ['2026-09-04','2026-09-05','2026-09-11','2026-09-12','2026-09-18','2026-09-19']:
        print(d,{k:f'{int(v//60):02d}:{v%60:04.1f}' for k,v in times(d).items()})
