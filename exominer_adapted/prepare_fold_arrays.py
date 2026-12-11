"""Fit preprocessing on each training fold only and export model-ready arrays."""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent/'prepared_inputs'
NAMES=['flux_global','flux_local','centroid_global','centroid_local','odd_local','even_local','secondary_local']

def fit_preprocessor(z,indices):
    x=z['scalars'][indices].astype(float)
    median=np.nanmedian(x,axis=0)
    if not np.isfinite(median).all():raise ValueError('All-missing training scalar')
    x=np.where(np.isfinite(x),x,median)
    std=x.std(axis=0);std=np.where(std>1e-12,std,1.)
    scales={name:float(np.std(z[name][indices].astype(float))) for name in ['centroid_global','centroid_local']}
    scales={k:v if v>1e-12 else 1. for k,v in scales.items()}
    return {'scalar_median':median.tolist(),'scalar_std':std.tolist(),'centroid_std':scales,'clip':20.}

def transform(z,indices,prep):
    x=z['scalars'][indices].astype(float);med=np.array(prep['scalar_median']);std=np.array(prep['scalar_std'])
    x=np.where(np.isfinite(x),x,med)
    result={'scalars':np.clip((x-med)/std,-20,20).astype(np.float32)}
    for name in NAMES:
        a=z[name][indices].copy()
        if name in prep['centroid_std']:a=np.clip(a/prep['centroid_std'][name],-20,20)
        result[name]=a.astype(np.float32)
    return result

def save_split(name,fit_indices,evaluation_indices,m,z):
    prep=fit_preprocessor(z,fit_indices)
    a=transform(z,fit_indices,prep);b=transform(z,evaluation_indices,prep)
    result={'train_'+k:v for k,v in a.items()};result.update({'eval_'+k:v for k,v in b.items()})
    for prefix,idx in [('train',fit_indices),('eval',evaluation_indices)]:
        result[prefix+'_y']=m.iloc[idx].label.to_numpy(dtype=np.int64)
        result[prefix+'_event_id']=m.iloc[idx].event_id.to_numpy(dtype='U40')
        result[prefix+'_kic']=m.iloc[idx].kic.to_numpy(dtype=np.int64)
    assert set(result['train_kic']).isdisjoint(result['eval_kic'])
    for k,v in result.items():
        if v.dtype.kind=='f' and not np.isfinite(v).all():raise ValueError(f'Nonfinite array: {k}')
    np.savez_compressed(ROOT/'folds'/f'{name}.npz',**result)
    prep['fit_event_ids']=result['train_event_id'].tolist()
    prep['eval_event_ids']=result['eval_event_id'].tolist()
    prep['source_sha256']=hashlib.sha256((ROOT/'views_unscaled.npz').read_bytes()).hexdigest()
    (ROOT/'folds'/f'{name}_preprocessor.json').write_text(json.dumps(prep,indent=2),encoding='utf-8')
    return {'name':name,'train_events':len(fit_indices),'eval_events':len(evaluation_indices),'train_stars':len(set(result['train_kic'])),'eval_stars':len(set(result['eval_kic']))}

def main():
    m=pd.read_csv(ROOT/'manifest.csv');z=np.load(ROOT/'views_unscaled.npz',allow_pickle=False)
    assert np.array_equal(m.event_id.to_numpy(dtype=str),z['event_id'])
    (ROOT/'folds').mkdir(exist_ok=True)
    summaries=[]
    for fold in range(5):
        fit=np.flatnonzero(m.split.eq('train')&m.cv_fold.ne(fold))
        val=np.flatnonzero(m.split.eq('train')&m.cv_fold.eq(fold))
        assert set(np.unique(m.iloc[fit].label))=={0,1} and set(np.unique(m.iloc[val].label))=={0,1}
        summaries.append(save_split(f'fold_{fold}',fit,val,m,z))
    summaries.append(save_split('final_train_test',np.flatnonzero(m.split.eq('train')),np.flatnonzero(m.split.eq('test')),m,z))
    pd.DataFrame(summaries).to_csv(ROOT/'fold_sizes.csv',index=False)
    print(pd.DataFrame(summaries).to_string(index=False))
if __name__=='__main__':main()
