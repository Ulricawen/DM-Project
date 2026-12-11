"""Audit existing inputs and public Kepler catalog availability without training."""
from pathlib import Path
import os,sys,io,json,zipfile,urllib.request,urllib.parse
ROOT=Path(__file__).resolve().parent
os.environ['TEMP']='F:/Kepler_Project/temp';os.environ['TMP']=os.environ['TEMP'];sys.dont_write_bytecode=True
import numpy as np,pandas as pd
SOURCE=ROOT.parent
d=pd.read_csv(SOURCE/'features_v2.csv');sample=d.groupby('label',group_keys=False).head(3)
sample.to_csv(ROOT/'sample_stars.csv',index=False)
rows=[]
with zipfile.ZipFile(os.environ.get('KEPLER_LIGHT_CURVES_ZIP', str(ROOT.parent/'data'/'all_light_curves.zip'))) as z:
 mapping={Path(n).name:n for n in z.namelist() if n.endswith('.csv')}
 for _,r in sample.iterrows():
  with z.open(mapping[r.file]) as f:a=pd.read_csv(f,usecols=['time','flux','centroid_col','centroid_row','mom_centr1','mom_centr2','pos_corr1','pos_corr2'])
  row={'kic':int(r.kic),'label':int(r.label),'rows':len(a)}
  for c in a.columns:row[c+'_finite_fraction']=float(np.isfinite(a[c]).mean())
  rows.append(row)
pd.DataFrame(rows).to_csv(ROOT/'local_column_coverage.csv',index=False)
ids=','.join(str(int(x)) for x in sample.kic)
queries={'tce_sample':f'select * from q1_q17_dr25_tce where kepid in ({ids})','koi_sample':f'select * from cumulative where kepid in ({ids})'}
errors={}
for name,query in queries.items():
 url='https://exoplanetarchive.ipac.caltech.edu/TAP/sync?'+urllib.parse.urlencode({'query':query,'format':'csv'})
 try:
  with urllib.request.urlopen(url,timeout=45) as response:data=response.read()
  result=pd.read_csv(io.BytesIO(data));result.to_csv(ROOT/f'{name}.csv',index=False)
  print(name,result.shape,'IDs',result.kepid.nunique() if 'kepid' in result else 'none',flush=True)
  if 'kepid' not in result:errors[name]=data[:300].decode(errors='replace')
 except Exception as e:errors[name]=str(e);print(name,'ERROR',e,flush=True)
(ROOT/'network_errors.json').write_text(json.dumps(errors,indent=2),encoding='utf-8')
print(pd.DataFrame(rows).to_string(index=False),flush=True)
