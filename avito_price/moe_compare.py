"""Fit six policies on train OOF only and compare on the same validation rows."""
import csv
import time
import joblib
import numpy as np
from catboost import CatBoostClassifier
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .data import NONE,VERTICALS
from .metrics import exact_macro_f1
from .pair_eval import bootstrap
from .pair_io import read,save
from .neural_fusion import learn,SEEDS
from .pair_calibration import fit,transform

NAMES=['QA','R3','L2','D1','T2','CatBoost']

def inputs(rows):
    mask=np.arange(9)<np.array([len(r['opts']) for r in rows])[:,None]
    ps=np.zeros((*mask.shape,len(NAMES)))
    for i,r in enumerate(rows):
        k=len(r['opts'])-1
        if not k:
            ps[i,0]=1
            continue
        p=ps[i,:k+1]
        p[:,0]=softmax([0.,*r['qa']])
        p[:,2]=r['l2']
        p[0,3]=1-r['d1']
        p[1:,3]=r['d1']/k
        for j,key in [(1,'r3'),(4,'t2'),(5,'cat')]:
            a=np.array(r[key])
            if a.shape!=(k,):raise ValueError(key)
            p[1:,j]=a
            p[0,j]=np.prod(1-a)
        if not np.isfinite(p).all() or p.min()<0 or p.max()>1.00001:raise ValueError('invalid expert')
        p[:]=p.clip(1e-9)/p.clip(1e-9).sum(0)
    assert np.allclose(ps.sum(1),1)
    return mask,ps

def features(p,m,ds,vertical):
    cols=[np.broadcast_to(np.arange(9)==0,m.shape)[...,None],m.sum(1)[:,None,None],p,
          np.log(p.clip(1e-9)),p[:,:1],(p==p.max(1,keepdims=True)),
          np.diff(np.sort(p,axis=1)[:,-2:],axis=1),-(p*np.log(p.clip(1e-9))).sum(1,keepdims=True)]
    if vertical: cols.append(np.array([[d.vertical==v for v in VERTICALS] for d in ds])[:,None])
    return np.concatenate([np.broadcast_to(c,(*m.shape,c.shape[2])) for c in cols],axis=-1).astype('f')

def targets(ds,rows):
    return np.array([[j<len(r['opts']) and r['opts'][j]==d.target for j in range(9)] for d,r in zip(ds,rows)])

def compare(root,train,val,folds):
    records=[]
    for name,(_,idx) in folds.items():
        source=val if name=='val' else train
        part=read(root/name/'scores.json')
        assert [r['idx'] for r in part]==idx and all(r['fold']==name and source[r['idx']].chat_id==r['id'] for r in part)
        records.extend(part)
    n=len(records)-len(val)
    ds=[train[r['idx']] for r in records[:n]]+val
    mask,ps=inputs(records)
    y=targets(ds[:n],records[:n])
    ok=y.any(1)&mask[:n,1]
    dev=np.array([r['fold']=='0' for r in records[:n]])
    full=np.flatnonzero(ok)
    a,b=np.flatnonzero(ok&~dev),np.flatnonzero(ok&dev)
    save(root/'selection.json',dict(train=n,usable=len(full),dev=len(b),excluded_uncovered=int((~y.any(1)).sum()),seeds=SEEDS,primary='M4 vs M2',threshold=.5))
    dest=root/'fusion'
    dest.mkdir(exist_ok=True)
    summaries={}
    def mix(tag,x,p,label,rank=False):
        def ids(idx):return idx[label[idx,1:].any(1)] if rank else idx
        scores=[]
        weights=[]
        for seed in SEEDS:
            _,_,_,epochs,hist=learn('moe',seed,ids(a),ids(b),x,mask,p,label)
            net,mean,std,_,_=learn('moe',seed,ids(full),None,x,mask,p,label,epochs)
            z=np.clip((x[n:]-mean)/std,-8,8)*mask[n:,...,None]
            pred,_=net.forward(z,mask[n:],p[n:])
            np.savez(dest/f'{tag}_{seed}.npz',**net.params,mean=mean,std=std,epochs=epochs,loss=hist,weights=net.weights,probs=pred)
            scores.append(pred)
            weights.append(net.weights)
        w=np.mean(weights,0)
        summaries[tag]={v:dict(zip(NAMES,w[[d.vertical==v for d in val]].mean(0).tolist())) for v in VERTICALS if any(d.vertical==v for d in val)}
        return np.mean(scores,0)

    predictions={}
    timings={}
    x=features(ps,mask,ds,False)
    for tag in ('M0','M1','M2','M3','M4','M5'):
        print('Fusion',tag,flush=True)
        start=time.monotonic()
        if tag in ('M0','M1'):
            learner=make_pipeline(StandardScaler(),LogisticRegression(C=.5,max_iter=800)) if tag=='M0' else CatBoostClassifier(iterations=300,depth=5,learning_rate=.06,thread_count=4,random_seed=42,verbose=False,allow_writing_files=False)
            learner.fit(x[full][mask[full]],y[full][mask[full]].astype(int))
            joblib.dump(learner,dest/(tag+'.joblib'))
            out=np.zeros_like(mask[n:],dtype=float)
            out[mask[n:]]=learner.predict_proba(x[n:][mask[n:]])[:,1]
            out/=out.sum(1,keepdims=True)
        elif tag=='M3':
            # Each train row uses calibrators fit on other folds. Fold 0 is held out for early stopping.
            p=np.zeros_like(ps)
            cal={}
            for fold in ('0','1','2','3','4','val'):
                use=np.array([r['fold']==fold for r in records])
                train_idx=np.flatnonzero(ok & ~use[:n] & (~dev if fold!='val' else True))
                cal[fold]=[fit(ps[:n,:,j],mask[:n],y,train_idx,'bias') for j in range(len(NAMES))]
                for j,q in enumerate(cal[fold]):
                    p[use,:,j]=transform(ps[use,:,j],mask[use],q)
            save(dest/'calibration.json',cal)
            out=mix(tag,features(p,mask,ds,False),p,y)
        elif tag=='M4':
            rank=ps.copy()
            rank[:,0]=0
            rank/=rank.sum(1,keepdims=True).clip(1e-30)
            rank[~mask[:,1],0]=1
            choice=mix('M4_rank',x,rank,y,True)
            binary=np.zeros_like(ps)
            binary[:,0]=ps[:,0]
            binary[:,1]=1-ps[:,0]
            target=np.zeros_like(y)
            target[:,0]=y[:,0]
            target[:,1]=y[:,1:].any(1)
            prob=mix('M4_emit',x,binary,target)[:,1]
            out=choice*prob[:,None]
            out[:,0]=1-prob
        else:
            out=mix(tag,features(ps,mask,ds,tag=='M5'),ps,y)
        assert np.isfinite(out).all() and np.allclose(out.sum(1),1) and not out[~mask[n:]].any()
        predictions[tag]=out
        timings[tag]=time.monotonic()-start
    save(dest/'expert_weights.json',summaries)
    np.savez(dest/'predictions.npz',**predictions)
    evaluate(root,val,records[n:],predictions,timings)

def evaluate(root,ds,rows,predictions,timings):
    answers={}
    metrics={}
    for tag,p in predictions.items():
        rank=p[:,1:].argmax(1)+1
        selected=np.where(p[:,0]>.5,0,rank) if tag=='M4' else p.argmax(1)
        ans=answers[tag]=[r['opts'][j] for r,j in zip(rows,selected)]
        details=metrics[tag]=exact_macro_f1(ds,ans)
        details['seconds']=timings[tag]
        details['diagnostics']={}
        for v in ('all',*VERTICALS):
            ix=[i for i,d in enumerate(ds) if v=='all' or d.vertical==v]
            positive=[i for i in ix if ds[i].target!=NONE]
            hit=[i for i in positive if ds[i].target in rows[i]['opts']]
            top=[i for i in hit if rows[i]['opts'][rank[i]]==ds[i].target]
            details['diagnostics'][v]=dict(prices=len(positive),none=len(ix)-len(positive),union=sum(ds[i].target in rows[i]['union'] for i in positive),covered=len(hit),top=len(top),rejected=sum(ans[i]==NONE for i in top),false=sum(ds[i].target==NONE!=ans[i] for i in ix),miss=sum(ans[i]==NONE for i in positive),wrong=sum(ans[i]!=NONE and ans[i]!=ds[i].target for i in positive))
    for tag,ans in answers.items():
        for ref in ('M0','M1','M2'):
            base=answers[ref]
            metrics[tag][ref]=dict(delta=metrics[tag]['macro_f1']-metrics[ref]['macro_f1'],ci=bootstrap(ds,base,ans,dict(bootstrap=10000),42),fixed=sum(a!=d.target==b for d,a,b in zip(ds,base,ans)),broken=sum(a==d.target!=b for d,a,b in zip(ds,base,ans)))
    with (root/'predictions.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['chat_id','target',*answers])
        for i,d in enumerate(ds):writer.writerow([d.chat_id,d.target,*[a[i] for a in answers.values()]])
    with (root/'comparison.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['model','macro_f1',*VERTICALS,'top','covered','delta_M2','low','high','fixed','broken'])
        for k,m in metrics.items():
            c=m['M2']
            diag=m['diagnostics']['all']
            writer.writerow([k,m['macro_f1'],*[m['by_vertical'][v]['f1'] for v in VERTICALS],diag['top'],diag['covered'],c['delta'],*c['ci'],c['fixed'],c['broken']])
    save(root/'metrics.json',metrics)
    print((root/'comparison.csv').read_text())
