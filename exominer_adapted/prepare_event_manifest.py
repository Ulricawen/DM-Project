"""Resolve labeled KOIs to DR25 TCE events; preserve original star-level splits."""
from pathlib import Path
import io,urllib.request,urllib.parse
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent
split=pd.read_csv(SOURCE/'data/split_manifest.csv');split=split[split.label.isin([0,1])]
cols='kepid,kepoi_name,koi_disposition,koi_period,koi_time0bk,koi_duration,koi_tce_plnt_num,koi_tce_delivname,koi_steff,koi_slogg,koi_smet,koi_srad,koi_smass,koi_srho'
def fetch(ids):
    q=f"select {cols} from cumulative where kepid in ({','.join(map(str,ids))})"
    url='https://exoplanetarchive.ipac.caltech.edu/TAP/sync?'+urllib.parse.urlencode({'query':q,'format':'csv'})
    with urllib.request.urlopen(url,timeout=60) as r:return pd.read_csv(io.BytesIO(r.read()))
cache=ROOT/'koi_event_catalog.csv'
if cache.exists():koi=pd.read_csv(cache)
else:
    ids=split.kic.astype(int).tolist()
    with ThreadPoolExecutor(max_workers=3) as pool:koi=pd.concat(list(pool.map(fetch,[ids[i:i+140] for i in range(0,len(ids),140)])),ignore_index=True)
    koi.to_csv(cache,index=False)
tce=pd.read_csv(ROOT/'tce_catalog_available.csv')
a=koi.merge(split,left_on='kepid',right_on='kic',how='inner',validate='many_to_one')
a['event_label']=a.koi_disposition.map({'CONFIRMED':1,'FALSE POSITIVE':0})
a['label_agrees']=a.event_label.eq(a.label)
a=a.merge(tce,left_on=['kepid','koi_tce_plnt_num'],right_on=['kepid','tce_plnt_num'],how='left',validate='many_to_one',indicator=True)
a['relative_period_difference']=(a.koi_period/a.tce_period-1).abs()
a['epoch_distance_days']=abs((a.koi_time0bk-a.tce_time0bk+a.tce_period/2)%a.tce_period-a.tce_period/2)
# These fixed tolerances are input integrity checks, never fitted to model scores.
a['dr25_link']=a.koi_tce_delivname.eq('q1_q17_dr25_tce')
a['ephemeris_agrees']=(a.relative_period_difference<.001)&(a.epoch_distance_days<=np.maximum(a.tce_duration/24,.02))
a['eligible']=a.label_agrees&a.dr25_link&a.ephemeris_agrees&a['_merge'].eq('both')
a['event_id']=a.kepid.astype(str)+'_'+a.kepoi_name
if a.event_id.duplicated().any():raise ValueError('Duplicate event ID')
a.to_csv(ROOT/'event_link_audit.csv',index=False)
e=a[a.eligible].copy();e.to_csv(ROOT/'eligible_event_manifest.csv',index=False)
# Metadata and labels are explicitly separated from any future model inputs.
assert e.groupby('kic').split.nunique().max()==1
assert e.groupby('kic').cv_fold.nunique().max()==1
print('KOI rows:',len(a),'label agreeing:',int(a.label_agrees.sum()),'eligible:',len(e),'stars:',e.kic.nunique())
print(e.groupby(['label','split']).agg(events=('event_id','size'),stars=('kic','nunique')).to_string())
print('Mixed-disposition stars:',int((koi.groupby('kepid').koi_disposition.nunique()>1).sum()))
print('Stellar input nonmissing:',e[['koi_steff','koi_slogg','koi_smet','koi_srad','koi_smass','koi_srho']].notna().mean().to_dict())
