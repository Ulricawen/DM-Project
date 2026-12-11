"""Fetch public diagnostic inputs for already linked events, with provenance."""
from pathlib import Path
import io,json,urllib.request,urllib.parse
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
ROOT=Path(__file__).resolve().parent
m=pd.read_csv(ROOT/'supported_event_manifest.csv')
ids=m.kic.drop_duplicates().astype(int).tolist()
queries=[]
def fetch(ids):
    q=f"select * from q1_q17_dr25_tce where kepid in ({','.join(map(str,ids))})"
    url='https://exoplanetarchive.ipac.caltech.edu/TAP/sync?'+urllib.parse.urlencode({'query':q,'format':'csv'})
    with urllib.request.urlopen(url,timeout=60) as r:return pd.read_csv(io.BytesIO(r.read()))
cache=ROOT/'tce_full_supported_stars.csv'
if cache.exists():d=pd.read_csv(cache)
else:
    chunks=[ids[i:i+120] for i in range(0,len(ids),120)]
    with ThreadPoolExecutor(max_workers=3) as pool:d=pd.concat(list(pool.map(fetch,chunks)),ignore_index=True)
    d.to_csv(cache,index=False)
    (ROOT/'diagnostics_source.json').write_text(json.dumps({'table':'q1_q17_dr25_tce','endpoint':'https://exoplanetarchive.ipac.caltech.edu/TAP/sync','date':'2026-11-24','target_ids':ids},indent=2),encoding='utf-8')
new=[c for c in d if c not in m]+['kepid','tce_plnt_num']
a=m.merge(d[new],on=['kepid','tce_plnt_num'],how='left',validate='many_to_one')
a.to_csv(ROOT/'event_inputs_catalog.csv',index=False)
cols=['tce_maxmes','tce_maxmesd','wst_depth','boot_fap','tce_prad','tce_rb_tcount0','tce_dicco_msky','tce_dicco_msky_err']
print(a[cols].describe().to_string())
print('Rows:',len(a),'Missing:',a[cols].isna().sum().to_dict())
