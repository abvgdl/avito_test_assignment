"""Fresh val-only inference benchmark. Never trains encoder/decoder weights."""
import argparse
import csv
import json
import time
from dataclasses import replace, asdict
from pathlib import Path

from .data import NONE, VERTICALS, load_dialogues
from .pair_io import read, save


def pair_prepare(pair, out, ds):
    """Recreate historical grouped-val stackers, outside inference timing."""
    import numpy as np
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits
    from .pair_ablation import BASE, SPECS, splits_for
    from .pair_mix import sources, features, stack_predict
    from .pair_io import group
    folder = pair/'val/full'
    pool = read(folder/'pool.json')
    assert [(r['id'],r['target'],r['group']) for r in pool] == [(d.chat_id,d.target,group(d)) for d in ds]
    cfg = read(folder/'config.json')['config']
    assert cfg['k']==8 and cfg['variant']=='full'
    cfg['shots']=['zero']
    cfg['fresh']=True
    save(out/'pair_config.json',cfg)
    ps,raw = sources(folder,pool,cfg)
    mask = np.arange(9)[None,:]<np.array([len(r['opts']) for r in pool])[:,None]
    ids,cols=np.where(mask)
    y=np.array([r['opts'].index(r['target']) if r['target'] in r['opts'] else -1 for r in pool])
    splits=list(splits_for(pool,read(folder/'folds.json')))
    archived=read(folder/'predictions.json')['answers']['A4:'+'+'.join(BASE)]
    for tag in ('A5','no_llm'):
        x=features(pool,ps,raw,SPECS[tag],mask)
        pred=np.zeros(mask.shape)
        models=[]
        for fit,test in splits:
            use=np.isin(ids,fit)
            model=make_pipeline(StandardScaler(),LogisticRegression(C=cfg['ensemble']['logistic_c'],max_iter=800))
            with threadpool_limits(limits=1):
                model.fit(x[use],(cols==y[ids])[use])
                pred[test]=stack_predict(model,x,mask)[test]
            models.append((model,test))
        ans=[r['opts'][j] for r,j in zip(pool,pred.argmax(1))]
        if tag=='A5' and ans!=archived:
            raise ValueError('Historical Pair A5 replay differs; check environment and source run')
        joblib.dump(models,out/(tag+'.joblib'))
        save(out/(tag+'_reference.json'),ans)


def pair_qa(pair,out,ds,cfg):
    import torch
    from transformers import AutoConfig, RobertaTokenizerFast, RobertaForQuestionAnswering
    from .pair_qa import windows,tensor,decode
    from .pair_io import batches
    from .stage4_store import digest
    spec=cfg['qa']
    path=pair/'qa/best.pt'
    info=read(pair/'qa/complete.json')
    assert digest(path)==info['sha']
    arch=pair/'qa/architecture'
    source=str(arch) if (arch/'config.json').is_file() else spec['model']
    args={} if source==str(arch) else {'revision':spec['revision']}
    tok=RobertaTokenizerFast.from_pretrained(source,**args)
    net=RobertaForQuestionAnswering(AutoConfig.from_pretrained(source,**args))
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    net.cuda().eval()
    records=[windows(d,tok,spec)[0] for d in ds]
    tasks=[(r[0],len(r[0]),r) for rows in records for r in rows]
    @torch.inference_mode()
    def forward(rows):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            p=net(**tensor(tok,rows))
        return [[a[:len(r[0])].float().tolist(),b[:len(r[0])].float().tolist()]
                for r,a,b in zip(rows,p.start_logits,p.end_logits)]
    values=iter(batches(out/'pair_qa.db',info,tasks,cfg['batch'],forward))
    return [decode(d,r,[next(values) for _ in r],spec) for d,r in zip(ds,records)]


def pair_finish(out,tag):
    import joblib
    import numpy as np
    from .pair_ablation import SPECS
    from .pair_mix import sources,features,stack_predict
    cfg=read(out/'pair_config.json')
    if tag=='no_llm':
        for name in ('qwen','tlite'):
            cfg[name]['enabled']=False
    pool=read(out/'pair_pool.json')
    ps,raw=sources(out,pool,cfg)
    mask=np.arange(9)[None,:]<np.array([len(r['opts']) for r in pool])[:,None]
    x=features(pool,ps,raw,SPECS[tag],mask)
    pred=np.zeros(mask.shape)
    for model,test in joblib.load(out/(tag+'.joblib')):
        # Only infer the held-out rows of each historical stacker.
        take=np.isin(np.where(mask)[0],test)
        pred[test]=stack_predict(model,x[take],mask[test])
    return [r['opts'][j] for r,j in zip(pool,pred.argmax(1))]


def moe_groups(out,ds):
    from .candidates import generate
    from .pair_pool import extend
    from .moe_oof import unique
    regex=generate(ds,'extended')
    qa=read(out/'Q1.json')
    groups=[unique(extend(d,g,q)) for d,g,q in zip(ds,regex,qa,strict=True)]
    return regex,qa,groups


def moe_top(out,ds):
    from .candidates import Candidate
    rows=read(out/'R3.json')
    return [[Candidate(**c) for c in r['top']] for r in rows]


def moe_expert(moe,out,ds,tag):
    from .budget_models import restore,score,extract
    from .moe_oof import options
    from .ranking import CatBoostScorer
    if tag=='cat':
        top=moe_top(out,ds)
        cat=CatBoostScorer(dict(seller_context=True,iterations=450,depth=6,learning_rate=.08,threads=4),42)
        cat.model.load_model(str(moe/'val/cat.cbm'))
        return cat.score(ds,top)
    spec,tok,net=restore(moe/'val',tag)
    if tag=='Q1':
        # The restored model is read from the original directory, SQLite is local.
        return extract(out,ds,spec,tok,net)
    if tag=='R3':
        regex,qa,groups=moe_groups(out,ds)
        spec=dict(spec,k=max(8,max(map(len,groups))))
        values=score(ds,options(groups),groups,spec,tok,net)
        result=[]
        for g,s,r,q in zip(groups,values,regex,qa,strict=True):
            order=sorted(range(len(g)),key=lambda j:-s[j])[:8]
            scores={}
            for c in q:
                scores[c['text']]=max(scores.get(c['text'],-1e9),c['score'])
            result.append(dict(top=[asdict(g[j]) for j in order],r3=[s[j] for j in order],
                               qa=[scores.get(g[j].text,-20.) for j in order],
                               union=[c.text for c in g],regex=[c.text for c in r]))
        return result
    top=moe_top(out,ds)
    return score(ds,options(top),top,spec,tok,net)


def moe_finish(moe,out,ds,tag):
    import numpy as np
    import joblib
    from .moe_compare import inputs,features
    from .pair_calibration import transform
    from .neural_fusion import SEEDS
    from .fusion_net import Net
    root=moe/'fusion'
    rankings=read(out/'R3.json')
    l2=read(out/'L2.json')
    if tag=='L2_direct':
        return [([NONE]+[c['text'] for c in r['top']])[int(np.argmax(p or [1.]))]
                for r,p in zip(rankings,l2,strict=True)]
    d1,t2,cat=[read(out/(k+'.json')) for k in ('D1','T2','cat')]
    rows=[dict(opts=[NONE]+[c['text'] for c in r['top']],qa=r['qa'],r3=r['r3'],
               l2=l2[i] or [1.],d1=d1[i][0],t2=t2[i],cat=cat[i]) for i,r in enumerate(rankings)]
    mask,ps=inputs(rows)
    x=features(ps,mask,ds,False)
    def mix(name,x,p):
        pred=[]
        for seed in SEEDS:
            with np.load(root/f'{name}_{seed}.npz') as z:
                net=Net('moe',x.shape[-1],p.shape[-1],seed)
                net.params={k:z[k] for k in net.params}
                prob,_=net.forward(np.clip((x-z['mean'])/z['std'],-8,8)*mask[...,None],mask,p)
                pred.append(prob)
        return np.mean(pred,0)
    if tag in ('M0','M1'):
        model=joblib.load(root/(tag+'.joblib'))
        p=np.zeros_like(mask,dtype=float)
        p[mask]=model.predict_proba(x[mask])[:,1]
        p/=p.sum(1,keepdims=True)
    elif tag=='M3':
        calibrated=np.zeros_like(ps)
        for j,q in enumerate(read(root/'calibration.json')['val']):
            calibrated[:,:,j]=transform(ps[:,:,j],mask,q)
        p=mix(tag,features(calibrated,mask,ds,False),calibrated)
    elif tag=='M4':
        rank=ps.copy()
        rank[:,0]=0
        rank/=rank.sum(1,keepdims=True).clip(1e-30)
        rank[~mask[:,1],0]=1
        choice=mix('M4_rank',x,rank)
        binary=np.zeros_like(ps)
        binary[:,0]=ps[:,0]
        binary[:,1]=1-ps[:,0]
        prob=mix('M4_emit',x,binary)[:,1]
        p=choice*prob[:,None]
        p[:,0]=1-prob
    else:
        p=mix(tag,features(ps,mask,ds,tag=='M5'),ps)
    rank=p[:,1:].argmax(1)+1
    selected=np.where(p[:,0]>.5,0,rank) if tag=='M4' else p.argmax(1)
    return [r['opts'][j] for r,j in zip(rows,selected)]


PIPELINES={
    'A5':['pair_qa','pair_pool','qwen','tlite','A5'],
    'no_llm':['pair_qa','pair_pool','no_llm'],
    'L2_direct':['Q1','R3','L2','L2_direct'],
    **{f'M{i}':['Q1','R3','L2','D1','T2','cat',f'M{i}'] for i in range(6)},
}
GPU={'pair_qa','pair_pool','qwen','tlite','Q1','R3','L2','D1','T2'}


def run(pair,moe,out,val,stage,decoder_batch=None):
    if decoder_batch is not None and decoder_batch < 1:
        raise ValueError("decoder_batch must be positive")
    import torch
    from .stage4_store import digest
    out.mkdir(parents=True,exist_ok=True)
    ds=load_dialogues(val,True)
    clean=[replace(d,target=None) for d in ds]
    if stage=='pair_prepare':
        if not (out/'pair_prepare.done.json').exists():
            pair_prepare(pair,out,ds)
            save(out/'pair_prepare.done.json',{'complete':True})
        return
    if stage=='report':
        return report(out,moe,ds)
    marker=out/(stage+'.done.json')
    if marker.is_file():
        print('Completed:',stage,flush=True)
        return
    # Fresh stage, never time a partially cached stage after an interruption.
    for name in {'pair_qa':['pair_qa'],'pair_pool':['e5'],'qwen':['qwen'],'tlite':['tlite'],'Q1':['Q1']}.get(stage,[]):
        for suffix in ('.db','.db-wal','.db-shm','.db-journal'):
            (out/(name+suffix)).unlink(missing_ok=True)
    gpu=stage in GPU
    if gpu:
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    if stage=='pair_qa':
        value=pair_qa(pair,out,clean,read(out/'pair_config.json'))
    elif stage=='pair_pool':
        from .pair_pool import build
        for name in ('checkpoint','model.cbm','dialogue_presence.joblib'):
            link=out/name
            if not link.exists():link.symlink_to((pair/name).resolve())
        value=build(out,clean,read(out/'pair_config.json'),read(out/'pair_qa.json'))
    elif stage in ('qwen','tlite'):
        from .pair_llm import score
        # The original zero-shot path still checks the frozen demonstration IDs.
        config=read(out/'pair_config.json')
        if decoder_batch is not None:
            config=dict(config,batch=min(config['batch'],decoder_batch))
        print('Decoder initial batch:',config['batch'],flush=True)
        score(out,out,stage,config,load_dialogues(pair/'train.csv',True),
              clean,read(out/'pair_pool.json'))
        value={'score_file':stage+'_zero.json'}
    elif stage in ('A5','no_llm'):
        value=pair_finish(out,stage)
    elif stage in ('Q1','R3','L2','D1','T2','cat'):
        if stage=='Q1' and not (out/'models').exists():
            (out/'models').symlink_to((moe/'val/models').resolve(),target_is_directory=True)
        value=moe_expert(moe,out,clean,stage)
    elif stage=='L2_direct' or stage.startswith('M'):
        value=moe_finish(moe,out,clean,stage)
    else:
        raise ValueError(stage)
    save(out/(stage+'.json'),value)
    if gpu:torch.cuda.synchronize()
    seconds=time.monotonic()-start
    stats=dict(seconds=seconds,rows=len(ds),device=torch.cuda.get_device_name(0) if gpu else 'CPU',
               peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30 if gpu else 0,
               peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30 if gpu else 0,
               torch=torch.__version__,val_sha256=digest(val))
    if stage in ('qwen','tlite'):
        stats['initial_batch']=config['batch']
    save(marker,stats)
    # Large scratch SQLite files are reproducible, not weights.
    for name in {'pair_qa':['pair_qa'],'pair_pool':['e5'],'qwen':['qwen'],'tlite':['tlite'],'Q1':['Q1']}.get(stage,[]):
        (out/(name+'.db')).unlink(missing_ok=True)
    print(stage,stats,flush=True)


def report(out,moe,ds):
    from .metrics import exact_macro_f1
    data={}
    predictions={}
    for tag,stages in PIPELINES.items():
        if not all((out/(s+'.done.json')).is_file() for s in stages):continue
        pred=read(out/(tag+'.json'))
        predictions[tag]=pred
        m=exact_macro_f1(ds,pred)
        times=[read(out/(s+'.done.json')) for s in stages]
        total=sum(t['seconds'] for t in times)
        reference=None
        if tag in ('A5','no_llm'):
            reference=read(out/(tag+'_reference.json'))
        elif tag.startswith('M') and (moe/'predictions.csv').is_file():
            with (moe/'predictions.csv').open() as f:
                rows=list(csv.DictReader(f))
            assert [r['chat_id'] for r in rows]==[d.chat_id for d in ds]
            reference=[r[tag] for r in rows]
        m.update(seconds=total,dialogues_per_second=len(ds)/total,
                 peak_allocated_gib=max(t['peak_allocated_gib'] for t in times),
                 peak_reserved_gib=max(t['peak_reserved_gib'] for t in times),
                 reference_macro_f1=exact_macro_f1(ds,reference)['macro_f1'] if reference is not None else None,
                 reference_differences=sum(a!=b for a,b in zip(pred,reference)) if reference is not None else None,
                 stages=stages)
        data[tag]=m
    save(out/'metrics.json',data)
    with (out/'comparison.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['model','macro_f1',*VERTICALS,'seconds','dialogues_per_second','peak_allocated_gib','peak_reserved_gib','reference_macro_f1','reference_differences'])
        for tag,m in data.items():
            w.writerow([tag,m['macro_f1'],*[m['by_vertical'][v]['f1'] for v in VERTICALS],
                        *[m[k] for k in ('seconds','dialogues_per_second','peak_allocated_gib','peak_reserved_gib','reference_macro_f1','reference_differences')]])
    with (out/'predictions.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['chat_id','target',*predictions])
        for i,d in enumerate(ds):w.writerow([d.chat_id,d.target,*[p[i] for p in predictions.values()]])
    print((out/'comparison.csv').read_text(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('pair','moe','out','val'):p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--stage',required=True)
    p.add_argument('--decoder-batch',type=int,default=None)
    run(**vars(p.parse_args()))
