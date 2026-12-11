"""Course-scale adaptation of the 2022 ExoMiner Figure 9 architecture.

Input and framework differences are documented in README_PREPARED_CN.txt.
Run from regular PowerShell if desktop app control blocks PyTorch DLL loading.
"""
from pathlib import Path
import os,sys,json,argparse,random,time,copy
ROOT=Path(__file__).resolve().parent
for name,rel in [('TEMP','temp'),('TMP','temp'),('TORCH_HOME','cache/torch'),('MPLCONFIGDIR','cache/matplotlib'),('XDG_CACHE_HOME','cache'),('PIP_CACHE_DIR','cache/pip')]:
    path=Path('F:/Kepler_Project')/rel;path.mkdir(parents=True,exist_ok=True);os.environ[name]=str(path)
sys.dont_write_bytecode=True
# Import the existing numerical stack before adding the extra dependency folder.
import numpy as np,pandas as pd,scipy,sklearn
sys.path.append(os.environ.get('KEPLER_DEPS', 'F:/Kepler_Project/deps'))
import torch
from torch import nn
from sklearn.metrics import average_precision_score,roc_auc_score,accuracy_score,precision_score,recall_score,f1_score,confusion_matrix,roc_curve,precision_recall_curve
VIEWS=['flux_global','flux_local','centroid_global','centroid_local','odd_local','even_local','secondary_local']
INPUT=ROOT/'prepared_inputs'/'folds'

class ConvTrunk(nn.Module):
    def __init__(self,global_view):
        super().__init__();layers=[];channels=1
        # Valid convolutions/pools and channel-wise PReLU are explicit implementation choices.
        for filters in ([16,32,64] if global_view else [16,32]):
            layers += [nn.Conv1d(channels,filters,6),nn.PReLU(filters),nn.MaxPool1d(8 if global_view else 6,stride=1)]
            channels=filters
        self.net=nn.Sequential(*layers)
        self.output_size=(265*64 if global_view else 11*32)
    def forward(self,x):return self.net(x.unsqueeze(1)).flatten(1)

class Branch(nn.Module):
    def __init__(self,global_view,n_scalar=0):
        super().__init__();self.trunk=ConvTrunk(global_view)
        self.fc=nn.Sequential(nn.Linear(self.trunk.output_size+n_scalar,4),nn.PReLU(4))
    def forward(self,x,s=None):
        h=self.trunk(x)
        if s is not None:h=torch.cat([h,s],dim=1)
        return self.fc(h)

class ExoMinerAdapted(nn.Module):
    def __init__(self):
        super().__init__()
        self.flux_global=Branch(True);self.flux_local=Branch(False,1)
        self.centroid_global=Branch(True);self.centroid_local=Branch(False,5)
        self.secondary=Branch(False,4)
        # Odd and even have exactly one shared convolutional trunk.
        self.odd_even_trunk=ConvTrunk(False)
        self.odd_even_fc=nn.Sequential(nn.Linear(self.odd_even_trunk.output_size,4),nn.PReLU(4))
        layers=[];width=6*4+6+6
        for _ in range(4):layers += [nn.Linear(width,128),nn.PReLU(128),nn.Dropout(.03)];width=128
        layers += [nn.Linear(128,1)];self.head=nn.Sequential(*layers)
    def forward(self,x):
        s=x['scalars']
        parts=[self.flux_global(x['flux_global']),self.flux_local(x['flux_local'],s[:,21:22]),self.centroid_global(x['centroid_global']),self.centroid_local(x['centroid_local'],s[:,12:17]),self.odd_even_fc(self.odd_even_trunk(x['odd_local'])-self.odd_even_trunk(x['even_local'])),self.secondary(x['secondary_local'],s[:,17:21]),s[:,:12]]
        return self.head(torch.cat(parts,dim=1)).squeeze(1)

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)

def load_data(name):
    d=np.load(INPUT/(name+'.npz'),allow_pickle=False)
    arrays={side:{k:torch.from_numpy(d[side+'_'+k].copy()).float() for k in VIEWS+['scalars']} for side in ['train','eval']}
    labels={side:torch.from_numpy(d[side+'_y'].copy()).float() for side in ['train','eval']}
    return d,arrays,labels

def predict(model,x):
    model.eval()
    with torch.no_grad():return torch.sigmoid(model(x)).numpy()

def metrics(y,p):
    pred=(p>=.5).astype(int);tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {'average_precision':float(average_precision_score(y,p)),'roc_auc':float(roc_auc_score(y,p)),'accuracy':float(accuracy_score(y,pred)),'precision':float(precision_score(y,pred,zero_division=0)),'recall':float(recall_score(y,pred,zero_division=0)),'f1':float(f1_score(y,pred,zero_division=0)),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),'n_events':int(len(y)),'positive_prevalence':float(np.mean(y)),'threshold':.5}

def train(model,x,y,epochs,learning_rate,validation=None,patience=12):
    opt=torch.optim.Adam(model.parameters(),lr=learning_rate)
    loss_fn=nn.BCEWithLogitsLoss();history=[];best=-np.inf;best_epoch=epochs;state=None;stale=0
    for epoch in range(1,epochs+1):
        model.train();order=torch.randperm(len(y));total=0.
        for indices in order.split(32):
            batch={k:v[indices] for k,v in x.items()};opt.zero_grad(set_to_none=True)
            loss=loss_fn(model(batch),y[indices])
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
            loss.backward();opt.step();total+=float(loss.detach())*len(indices)
        row={'epoch':epoch,'loss':total/len(y)}
        if validation is not None:
            vx,vy=validation;p=predict(model,vx);ap=float(average_precision_score(vy.numpy(),p));row['val_average_precision']=ap
            if ap>best+1e-6:best=ap;best_epoch=epoch;state=copy.deepcopy(model.state_dict());stale=0
            else:stale+=1
        history.append(row)
        if epoch==1 or epoch%10==0:print(json.dumps(row),flush=True)
        if validation is not None and stale>=patience:break
    if validation is not None:model.load_state_dict(state)
    return history,best_epoch

def save_predictions(out,name,d,p):
    result=pd.DataFrame({'event_id':d['eval_event_id'],'kic':d['eval_kic'],'y_true':d['eval_y'],'probability_planet':p,'prediction':(p>=.5).astype(int)})
    result.to_csv(out/(name+'_predictions.csv'),index=False)
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke-test',action='store_true');parser.add_argument('--epochs',type=int,default=60);parser.add_argument('--patience',type=int,default=12);parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args();out=ROOT/('smoke_check' if args.smoke_test else 'training_run');out.mkdir(exist_ok=True)
    seed_all(args.seed);model=ExoMinerAdapted()
    if args.smoke_test:
        d,x,y=load_data('fold_0');tiny={k:v[:4] for k,v in x['train'].items()};logits=model(tiny)
        loss=nn.BCEWithLogitsLoss()(logits,y['train'][:4]);loss.backward()
        assert logits.shape==(4,) and torch.isfinite(loss)
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        report={'passed':True,'torch_version':torch.__version__,'parameters':sum(p.numel() for p in model.parameters()),'loss':float(loss.detach()),'claim':'architecture adaptation, not exact reproduction'}
        (out/'smoke_result.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report),flush=True);return
    if args.epochs<1:raise ValueError('epochs must be positive')
    config={'seed':args.seed,'max_epochs':args.epochs,'patience':args.patience,'learning_rate':6.73e-5,'batch_size':32,'threshold':.5,'source':'https://arxiv.org/html/2111.10009v2','claim':'ExoMiner Figure 9 adaptation; see README for differences','torch_version':torch.__version__}
    (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    foldrows=[];predictions=[];bestepochs=[]
    for fold in range(5):
        print('Starting fold',fold,flush=True);seed_all(args.seed+fold);model=ExoMinerAdapted();d,x,y=load_data(f'fold_{fold}')
        history,best=train(model,x['train'],y['train'],args.epochs,6.73e-5,(x['eval'],y['eval']),args.patience)
        pd.DataFrame(history).to_csv(out/f'fold_{fold}_history.csv',index=False);torch.save(model.state_dict(),out/f'fold_{fold}_weights.pt')
        p=predict(model,x['eval']);pred=save_predictions(out,f'fold_{fold}',d,p);pred['fold']=fold;predictions.append(pred)
        row=metrics(d['eval_y'],p);row.update(fold=fold,best_epoch=best);foldrows.append(row);bestepochs.append(best);print(json.dumps(row),flush=True)
    cv=pd.DataFrame(foldrows);cv.to_csv(out/'cv_metrics.csv',index=False)
    cv[['average_precision','roc_auc','accuracy','precision','recall','f1']].agg(['mean','std']).to_csv(out/'cv_summary.csv')
    pd.concat(predictions,ignore_index=True).to_csv(out/'oof_predictions.csv',index=False)
    # Final epoch count is selected solely from training-fold validation histories.
    epochs=max(1,int(np.median(bestepochs)));seed_all(args.seed+100);model=ExoMinerAdapted();d,x,y=load_data('final_train_test')
    history,_=train(model,x['train'],y['train'],epochs,6.73e-5)
    pd.DataFrame(history).to_csv(out/'final_history.csv',index=False);torch.save(model.state_dict(),out/'final_weights.pt')
    p=predict(model,x['eval']);pred=save_predictions(out,'test',d,p);test=metrics(d['eval_y'],p);test['final_epochs']=epochs
    pd.DataFrame([test]).to_csv(out/'test_metrics.csv',index=False)
    # Verify the saved final weights reproduce the final probabilities.
    restored=ExoMinerAdapted();restored.load_state_dict(torch.load(out/'final_weights.pt',map_location='cpu',weights_only=True))
    assert np.array_equal(p,predict(restored,x['eval']))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fpr,tpr,_=roc_curve(d['eval_y'],p);precision,recall,_=precision_recall_curve(d['eval_y'],p)
    fig,ax=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
    ax[0].step(fpr,tpr,where='post');ax[0].plot([0,1],[0,1],'--',color='gray');ax[0].set(xlabel='False positive rate',ylabel='True positive rate',title=f"ROC AUC = {test['roc_auc']:.3f}")
    ax[1].step(recall,precision,where='post');ax[1].axhline(test['positive_prevalence'],ls='--',color='gray');ax[1].set(xlabel='Recall',ylabel='Precision',title=f"Average precision = {test['average_precision']:.3f}")
    cm=confusion_matrix(d['eval_y'],p>=.5,labels=[0,1]);ax[2].imshow(cm,cmap='Blues');ax[2].set(xticks=[0,1],yticks=[0,1],xticklabels=['FP','Planet'],yticklabels=['FP','Planet'],xlabel='Predicted',ylabel='True',title='Confusion matrix (threshold 0.5)')
    for i in range(2):
        for j in range(2):ax[2].text(j,i,str(cm[i,j]),ha='center',va='center')
    fig.savefig(out/'test_evaluation.png',dpi=160);plt.close(fig)
    (out/'completion.json').write_text(json.dumps({'complete':True,'saved_weights_reproduced_predictions':True,'final_epochs':epochs,'test_used_for_training':False},indent=2),encoding='utf-8')
    print('COMPLETE',json.dumps(test),flush=True)
if __name__=='__main__':main()
