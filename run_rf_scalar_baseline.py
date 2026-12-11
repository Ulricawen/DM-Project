"""Fixed random-forest baseline on the exact ExoMiner event cohort and folds."""
from pathlib import Path
import os,sys,json,hashlib
sys.dont_write_bytecode=True
# Keep temporary files and plotting caches beside this script by default.
# Set KEPLER_RUNTIME_DIR to an absolute path to use another runtime directory.
# A relative override is resolved against the script directory, not the shell cwd.
SCRIPT_DIR = Path(__file__).resolve().parent
runtime_setting = Path(os.environ.get('KEPLER_RUNTIME_DIR', '.runtime')).expanduser()
RUNTIME_DIR = (runtime_setting if runtime_setting.is_absolute()
               else SCRIPT_DIR / runtime_setting).resolve()
for variable, subdirectory in (
    ('TEMP', 'temp'),
    ('TMP', 'temp'),
    ('JOBLIB_TEMP_FOLDER', 'joblib'),
    ('MPLCONFIGDIR', 'matplotlib'),
):
    runtime_path = RUNTIME_DIR / subdirectory
    runtime_path.mkdir(parents=True, exist_ok=True)
    os.environ[variable] = str(runtime_path)
# Refresh tempfile if another module imported it before this script.
import tempfile
tempfile.tempdir = os.environ['TEMP']
import numpy as np,pandas as pd,joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score,roc_auc_score,accuracy_score,precision_score,recall_score,f1_score,confusion_matrix,roc_curve,precision_recall_curve
ROOT=Path(__file__).resolve().parent;INPUT=ROOT/'prepared_inputs/folds';OUT=ROOT/'rf_scalar_baseline';OUT.mkdir(exist_ok=True)
PARAMS={'n_estimators':300,'min_samples_leaf':2,'max_features':'sqrt','class_weight':'balanced_subsample','random_state':42,'n_jobs':2}
def metrics(y,p):
 pred=p>=.5;tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
 return {'average_precision':float(average_precision_score(y,p)),'roc_auc':float(roc_auc_score(y,p)),'accuracy':float(accuracy_score(y,pred)),'precision':float(precision_score(y,pred,zero_division=0)),'recall':float(recall_score(y,pred)),'f1':float(f1_score(y,pred)),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),'n_events':len(y),'positive_prevalence':float(np.mean(y)),'threshold':.5}
def main():
 schema=json.loads((ROOT/'prepared_inputs/scalar_schema.json').read_text());features=schema['ordered_features']
 forbidden=['disposition','fpflag','av_','score','label','kic','kepid','split','cv_fold','event_id']
 assert len(features)==22 and not any(any(f in c for f in forbidden) for c in features)
 rows=[];oof=[]
 for fold in range(5):
  d=np.load(INPUT/f'fold_{fold}.npz',allow_pickle=False)
  assert set(d['train_kic']).isdisjoint(d['eval_kic'])
  model=RandomForestClassifier(**PARAMS).fit(d['train_scalars'],d['train_y']);p=model.predict_proba(d['eval_scalars'])[:,1]
  result=metrics(d['eval_y'],p);result['fold']=fold;rows.append(result)
  pred=pd.DataFrame({'event_id':d['eval_event_id'],'kic':d['eval_kic'],'y_true':d['eval_y'],'probability_planet':p,'prediction':(p>=.5).astype(int),'fold':fold});oof.append(pred)
  pred.to_csv(OUT/f'fold_{fold}_predictions.csv',index=False);joblib.dump(model,OUT/f'fold_{fold}_model.joblib')
  print('fold',fold,json.dumps(result),flush=True)
 pd.DataFrame(rows).to_csv(OUT/'cv_metrics.csv',index=False)
 pd.DataFrame(rows)[['average_precision','roc_auc','accuracy','precision','recall','f1']].agg(['mean','std']).to_csv(OUT/'cv_summary.csv')
 pd.concat(oof).to_csv(OUT/'oof_predictions.csv',index=False)
 d=np.load(INPUT/'final_train_test.npz',allow_pickle=False)
 model=RandomForestClassifier(**PARAMS).fit(d['train_scalars'],d['train_y']);p=model.predict_proba(d['eval_scalars'])[:,1]
 result=metrics(d['eval_y'],p);pd.DataFrame([result]).to_csv(OUT/'test_metrics.csv',index=False)
 pred=pd.DataFrame({'event_id':d['eval_event_id'],'kic':d['eval_kic'],'y_true':d['eval_y'],'probability_planet':p,'prediction':(p>=.5).astype(int)})
 pred.to_csv(OUT/'test_predictions.csv',index=False);joblib.dump(model,OUT/'final_model.joblib')
 assert np.allclose(p,joblib.load(OUT/'final_model.joblib').predict_proba(d['eval_scalars'])[:,1],rtol=0,atol=1e-14)
 pd.DataFrame({'feature':features,'impurity_importance':model.feature_importances_}).sort_values('impurity_importance',ascending=False).to_csv(OUT/'feature_importance.csv',index=False)
 exo=pd.read_csv(ROOT/'training_run/test_predictions.csv')
 paired=pred.merge(exo,on='event_id',validate='one_to_one',suffixes=('_rf','_exo'))
 assert len(paired)==109 and paired.y_true_rf.eq(paired.y_true_exo).all() and paired.kic_rf.eq(paired.kic_exo).all()
 paired.to_csv(OUT/'paired_test_predictions.csv',index=False)
 exometrics=pd.read_csv(ROOT/'training_run/test_metrics.csv').iloc[0].to_dict();exometrics['model']='ExoMiner adapted (curves + 22 scalars)';result['model']='Random Forest (22 scalars)'
 pd.DataFrame([result,exometrics]).to_csv(OUT/'model_comparison.csv',index=False)
 # Paired resampling uses whole stars to account for multiple events per star.
 rng=np.random.default_rng(42);stars=paired.kic_rf.unique();blocks={s:np.flatnonzero(paired.kic_rf.to_numpy()==s) for s in stars};diffs=[]
 for _ in range(2000):
  idx=np.concatenate([blocks[s] for s in rng.choice(stars,len(stars),replace=True)]);a=paired.iloc[idx];y=a.y_true_rf.to_numpy()
  if len(np.unique(y))<2:continue
  diffs.append(average_precision_score(y,a.probability_planet_exo)-average_precision_score(y,a.probability_planet_rf))
 interval=np.quantile(diffs,[.025,.975]);bootstrap={'metric':'AP_exominer_minus_AP_RF','observed_difference':float(exometrics['average_precision']-result['average_precision']),'paired_star_bootstrap_95pct':[float(x) for x in interval],'resamples':len(diffs),'scope':'fixed trained models and selected test cohort only; not full training variability'}
 (OUT/'paired_star_bootstrap.json').write_text(json.dumps(bootstrap,indent=2),encoding='utf-8')
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
 for name,probs in [('RF: 22 scalars',paired.probability_planet_rf),('ExoMiner adapted',paired.probability_planet_exo)]:
  y=paired.y_true_rf;fpr,tpr,_=roc_curve(y,probs);pr,re,_=precision_recall_curve(y,probs)
  axes[0].step(fpr,tpr,where='post',label=f'{name} (AUC {roc_auc_score(y,probs):.4f})');axes[1].step(re,pr,where='post',label=f'{name} (AP {average_precision_score(y,probs):.4f})')
 axes[0].plot([0,1],[0,1],'--',color='gray',lw=.8);axes[1].axhline(paired.y_true_rf.mean(),ls='--',color='gray',lw=.8)
 for ax in axes:ax.legend(fontsize=8);ax.grid(alpha=.2);ax.set_xlim(0,1);ax.set_ylim(0,1.02)
 axes[0].set(xlabel='False positive rate',ylabel='True positive rate',title='Same-event test ROC');axes[1].set(xlabel='Recall',ylabel='Precision',title='Same-event test precision-recall')
 fig.savefig(OUT/'comparison_roc_pr.png',dpi=160);plt.close(fig)
 (OUT/'config.json').write_text(json.dumps({'parameters':PARAMS,'features':features,'tuning':'none; fixed before fitting; threshold 0.5','input':'same preprocessed arrays as ExoMiner','claim':'scalar-only baseline; does not isolate architecture effect from curve information'},indent=2),encoding='utf-8')
 (OUT/'verification.json').write_text(json.dumps({'saved_model_prediction_match':True,'same_test_event_ids_labels_and_stars':True,'fold_star_disjoint':True,'forbidden_columns_excluded':True,'new_dependencies_installed':False},indent=2),encoding='utf-8')
 print('FINAL',json.dumps(result),flush=True);print('BOOTSTRAP',json.dumps(bootstrap),flush=True)
if __name__=='__main__':main()