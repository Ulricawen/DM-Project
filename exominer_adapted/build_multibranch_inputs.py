"""Build audited ExoMiner-style inputs. This is not an exact original reproduction."""
from pathlib import Path
import os,sys,json,zipfile,hashlib,warnings
os.environ['TEMP']='F:/Kepler_Project/temp';os.environ['TMP']=os.environ['TEMP']
os.environ['MPLCONFIGDIR']='F:/Kepler_Project/cache/matplotlib';sys.dont_write_bytecode=True
import numpy as np,pandas as pd
from scipy.interpolate import LSQUnivariateSpline
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'prepared_inputs';OUT.mkdir(exist_ok=True)
ARCHIVE=Path(os.environ.get('KEPLER_LIGHT_CURVES_ZIP', str(ROOT.parent/'data'/'all_light_curves.zip')))
CONFIG={'model_claim':'ExoMiner-style input prototype, not exact ExoMiner','gap_days':0.75,'spline_knot_spacings_days':[1.,2.,4.,8.],'global_bins':301,'local_bins':31,'local_span_durations':5.,'bin_width_durations':0.16,'centroid_pixel_scale_arcsec':3.98,'centroid_method':'approximate pixel-plane transit-source displacement; no celestial WCS','empty_bin_policy':'interpolate within one event and save counts; never use another event','quality_policy':'sap_quality == 0','scalar_normalization':'not fitted here; fit each CV training fold only','minimum_local_coverage':0.8,'minimum_global_coverage':0.8}

def phase(t,p,t0):return (t-t0+p/2)%p-p/2

def spline_trend(t,y,primary_mask):
    trend=np.full(len(t),np.nan);fallback=0
    bounds=np.r_[0,np.flatnonzero(np.diff(t)>.75)+1,len(t)]
    for start,end in zip(bounds[:-1],bounds[1:]):
        x=t[start:end];v=y[start:end];outside=(~primary_mask[start:end])&np.isfinite(v)
        if outside.sum()<8:
            trend[start:end]=np.nanmedian(v);fallback+=1;continue
        # Linear primary-gap interpolation is confined to each time segment.
        interpolated=np.interp(x,x[outside],v[outside])
        best=None
        for step in CONFIG['spline_knot_spacings_days']:
            knots=np.arange(x[0]+step,x[-1]-step*.25,step)
            if len(x)<=len(knots)+4:continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('error')
                    fit=LSQUnivariateSpline(x,interpolated,knots,k=3,check_finite=True)(x)
                rss=np.mean((interpolated-fit)**2)
                bic=len(x)*np.log(max(rss,1e-30))+(len(knots)+4)*np.log(len(x))
                if best is None or bic<best[0]:best=(bic,fit)
            except (ValueError,RuntimeWarning,UserWarning):continue
        if best is None:trend[start:end]=np.median(interpolated);fallback+=1
        else:trend[start:end]=best[1]
    return trend,fallback

def binned(x,y,centers,width,period=None):
    good=np.isfinite(x)&np.isfinite(y);x=x[good];y=y[good]
    if period is not None:
        x=np.r_[x-period,x,x+period];y=np.tile(y,3)
    order=np.argsort(x);x=x[order];y=y[order]
    lo=np.searchsorted(x,centers-width/2,'left');hi=np.searchsorted(x,centers+width/2,'right')
    counts=(hi-lo).astype(np.int32)
    view=np.array([np.median(y[l:h]) if h>l else np.nan for l,h in zip(lo,hi)])
    finite=np.isfinite(view)
    if finite.sum()<2:return view,counts
    view[~finite]=np.interp(centers[~finite],centers[finite],view[finite])
    return view,counts

def norm_flux(v):
    centered=v-np.nanmedian(v);scale=max(abs(np.nanmin(centered)),1e-12)
    return centered/scale,scale

STELLAR=['koi_steff','koi_srad','koi_smass','koi_srho','koi_slogg','koi_smet']
DV=['tce_cap_stat','tce_hap_stat','log10_boot_fap','tce_rb_tcount0','tce_period','tce_prad']
CENTROID=['tce_fwm_stat','tce_dikco_msky','tce_dikco_msky_err','tce_dicco_msky','tce_dicco_msky_err']
SECONDARY=['tce_albedo_stat','tce_ptemp_stat','tce_maxmes','wst_depth']
OTHER=['tce_depth']
FEATURES=STELLAR+DV+CENTROID+SECONDARY+OTHER

def clean_scalars(m):
    a=m.copy();logp=pd.to_numeric(a.boot_fap,errors='coerce')
    a['log10_boot_fap']=np.where(logp.between(0,1),np.log10(logp.clip(lower=1e-300)),np.nan)
    strictly_positive=['koi_steff','koi_srad','koi_smass','koi_srho','tce_period','tce_prad','tce_depth']
    nonnegative=['tce_rb_tcount0','tce_fwm_stat','tce_dikco_msky','tce_dikco_msky_err','tce_dicco_msky','tce_dicco_msky_err','tce_maxmes']
    for c in strictly_positive:a.loc[a[c]<=0,c]=np.nan
    for c in nonnegative:a.loc[a[c]<0,c]=np.nan
    # Signed metallicity, secondary depth, and comparison statistics remain signed.
    a[FEATURES]=a[FEATURES].replace([np.inf,-np.inf],np.nan)
    return a

def main():
    m=clean_scalars(pd.read_csv(ROOT/'event_inputs_catalog.csv'))
    payload={name:[] for name in ['flux_global','flux_local','centroid_global','centroid_local','odd_local','even_local','secondary_local']}
    payload.update({name+'_counts':[] for name in list(payload)})
    kept=[];audit=[]
    with zipfile.ZipFile(ARCHIVE) as z:
        names={Path(n).name:n for n in z.namelist() if n.endswith('.csv')}
        for index,(kic,group) in enumerate(m.groupby('kic',sort=True)):
            with z.open(names[group.iloc[0]['file']]) as f:raw=pd.read_csv(f,usecols=['time','pdcsap_flux','mom_centr1','mom_centr2','sap_quality'])
            valid=np.isfinite(raw.time)&np.isfinite(raw.pdcsap_flux)&(raw.pdcsap_flux>0)&raw.sap_quality.eq(0)
            d=raw[valid].sort_values('time').groupby('time',as_index=False).median(numeric_only=True)
            t=d.time.to_numpy();f=d.pdcsap_flux.to_numpy();xy=d[['mom_centr1','mom_centr2']].to_numpy()
            for row_index,r in group.iterrows():
                p=float(r.tce_period);t0=float(r.tce_time0bk);dur=float(r.tce_duration)/24
                info={'event_id':r.event_id,'kic':int(kic),'label':int(r.label),'split':r.split,'cv_fold':int(r.cv_fold),'clean_points':len(t)}
                if len(t)<100 or not(0<dur<p):
                    info.update(usable=False,reason='invalid duration or too few clean points');audit.append(info);continue
                sec=float(r.tce_maxmesd);sec=phase(np.array([sec]),p,0)[0]
                # Half-width interpretation is documented as an implementation choice.
                padding=min(3*dur,abs(sec),p/2)
                padding=max(padding,dur/2)
                ph=phase(t,p,t0);mask=abs(ph)<=padding
                trend,fail=spline_trend(t,f,mask)
                flat=np.where(trend>0,f/trend-1,np.nan)
                gc=np.linspace(-p/2,p/2,301,endpoint=False)+p/602
                lc=np.linspace(-2.5*dur,2.5*dur,31)
                gw=max(p/301,.16*dur);lw=.16*dur
                fg,fgc=binned(ph,flat,gc,gw,p);fl,flc=binned(ph,flat,lc,lw,p)
                fg,fgscale=norm_flux(fg);fl,flscale=norm_flux(fl)
                cycles=np.floor((t-t0)/p+.5).astype(np.int64)
                odd,oc=binned(ph[cycles%2==1],flat[cycles%2==1],lc,lw,p)
                even,ec=binned(ph[cycles%2==0],flat[cycles%2==0],lc,lw,p)
                # Joint normalization preserves the odd/even relative depth.
                pair=np.r_[odd,even];pairmedian=np.nanmedian(pair);pairscale=max(abs(np.nanmin(pair-pairmedian)),1e-12)
                odd=(odd-pairmedian)/pairscale;even=(even-pairmedian)/pairscale
                primary_exclusion=min(1.5*dur,max(abs(sec)-dur/2,dur/2))
                secondary_allowed=abs(ph)>primary_exclusion
                sh=phase(t,p,t0+sec)
                sv,sc=binned(sh[secondary_allowed],flat[secondary_allowed],lc,lw,p)
                sv=(sv-np.nanmedian(flat))/max(flscale,abs(np.nanmin(sv-np.nanmedian(flat))),1e-12)
                ct=[];centroid_fallback=0
                for axis in range(2):
                    good=np.isfinite(xy[:,axis]);c=xy[good,axis]
                    if good.sum()<20:ct.append(np.full(len(t),np.nan));continue
                    ctrend,cfailed=spline_trend(t[good],c,mask[good]);centroid_fallback+=cfailed
                    out=~mask[good];base=np.mean(c[out]) if out.any() else np.mean(c)
                    residual=(c/ctrend-1)*base
                    allc=np.full(len(t),np.nan);allc[good]=residual;ct.append(allc)
                depth=float(r.tce_depth)*1e-6
                # Pixel-plane approximation: no WCS/quarter distortion information in CSV.
                motion=np.hypot(ct[0],ct[1])*3.98*abs(1/depth-1)
                cg,cgc=binned(ph,motion,gc,gw,p);cl,clc=binned(ph,motion,lc,lw,p)
                cg-=np.nanmedian(cg);cl-=np.nanmedian(cl)
                views={'flux_global':fg,'flux_local':fl,'centroid_global':cg,'centroid_local':cl,'odd_local':odd,'even_local':even,'secondary_local':sv}
                counts={'flux_global':fgc,'flux_local':flc,'centroid_global':cgc,'centroid_local':clc,'odd_local':oc,'even_local':ec,'secondary_local':sc}
                for name,v in counts.items():info[name+'_coverage']=float((v>0).mean())
                inside=abs(ph)<=dur/2
                percycle=pd.Series(cycles[inside]).value_counts()
                info['supported_transits']=int((percycle>=3).sum())
                info['flux_spline_fallback_segments']=fail;info['centroid_spline_fallback_segments']=centroid_fallback
                info['secondary_offset_days']=sec;info['secondary_near_primary']=bool(abs(sec)<dur)
                finite=all(np.isfinite(v).all() for v in views.values())
                cover=all(info[n+'_coverage']>=.8 for n in ['flux_global','centroid_global','flux_local','centroid_local','odd_local','even_local','secondary_local'])
                usable=finite and cover and info['supported_transits']>=2
                info['usable']=usable;info['reason']='passed' if usable else ('nonfinite view' if not finite else 'insufficient bin/transit coverage')
                audit.append(info)
                if usable:
                    kept.append(row_index)
                    for name,v in views.items():payload[name].append(v.astype(np.float32))
                    for name,v in counts.items():payload[name+'_counts'].append(v)
            if (index+1)%100==0:print('Prepared stars:',index+1,flush=True)
    a=pd.DataFrame(audit);a.to_csv(OUT/'view_quality_audit.csv',index=False)
    manifest=m.loc[kept,['event_id','kic','kepoi_name','tce_plnt_num','label','split','cv_fold']].reset_index(drop=True)
    manifest.to_csv(OUT/'manifest.csv',index=False)
    scalars=m.loc[kept,FEATURES].reset_index(drop=True);scalars.to_csv(OUT/'scalars_unscaled.csv',index=False)
    missing=scalars.isna().sum();missing.rename('missing_count').to_csv(OUT/'scalar_missingness.csv')
    packed={k:np.stack(v) for k,v in payload.items()}
    packed['event_id']=manifest.event_id.to_numpy(dtype='U40')
    packed['scalars']=scalars.to_numpy(dtype=np.float32)
    np.savez_compressed(OUT/'views_unscaled.npz',**packed)
    (OUT/'input_config.json').write_text(json.dumps(CONFIG,indent=2),encoding='utf-8')
    (OUT/'scalar_schema.json').write_text(json.dumps({'stellar':STELLAR,'dv':DV,'centroid':CENTROID,'secondary':SECONDARY,'primary_depth':OTHER,'ordered_features':FEATURES},indent=2),encoding='utf-8')
    checks={'events':len(manifest),'stars':int(manifest.kic.nunique()),'finite_views':all(np.isfinite(v).all() for k,v in packed.items() if k not in ['scalars','event_id']),'no_star_split_overlap':bool(manifest.groupby('kic').split.nunique().eq(1).all()),'no_star_fold_overlap':bool(manifest.groupby('kic').cv_fold.nunique().eq(1).all()),'source_sha256':hashlib.sha256((ROOT/'event_inputs_catalog.csv').read_bytes()).hexdigest(),'exact_original_exominer_inputs':False}
    assert checks['finite_views'] and checks['no_star_split_overlap'] and checks['no_star_fold_overlap']
    (OUT/'validation.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    print(json.dumps(checks),flush=True);print(manifest.groupby(['label','split']).size().to_string(),flush=True)
if __name__=='__main__':main()
