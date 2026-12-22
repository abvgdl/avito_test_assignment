"""Decoder-free expert scores for five grouped train folds and validation."""
import argparse
import fcntl
import shutil
import time
from dataclasses import replace
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold

from .data import NONE, load_dialogues
from .pair_io import group, read, save
from .stage4_store import digest
from .candidates import generate
from .pair_pool import extend
from .ranking import CatBoostScorer
from .encoder_ranker import ROLES


def document(d, tok, length=512):
    prefix = [tok.cls_token_id, *tok.encode(d.vertical, add_special_tokens=False)]
    body = []
    for msg in d.messages:
        body.append(tok.convert_tokens_to_ids(ROLES[msg.side]))
        body.extend(tok.encode(msg.text, add_special_tokens=False, verbose=False))
    capacity = length - len(prefix) - 1
    if len(body) > capacity:
        left = capacity // 3
        body = body[:left] + [tok.sep_token_id] + body[-(capacity-left-1):]
    return prefix + body + [tok.sep_token_id]


def split(ds, n, seed):
    groups = [group(d) for d in ds]
    y = [d.vertical + str(d.target != NONE) for d in ds]
    return StratifiedGroupKFold(n, shuffle=True, random_state=seed).split(y, y, groups)


def plan(train, val):
    blocked = {group(d) for d in val}
    keep = [i for i,d in enumerate(train) if group(d) not in blocked]
    clean = [train[i] for i in keep]
    result = {}
    for k,(tr,te) in enumerate(split(clean, 5, 42)):
        result[str(k)] = ([keep[i] for i in tr], [keep[i] for i in te])
    result['val'] = (keep, list(range(len(val))))
    assert sorted(i for k,(_,ids) in result.items() if k!='val' for i in ids) == keep
    return result


def options(groups):
    return [dict(options=[dict(index=j,text=c.text) for j,c in enumerate(g)]) for g in groups]


def unique(cs):
    return list({c.text:c for c in cs if c.text and c.text != NONE}.values())


def run_fold(folder, train, test, ids, keep_weights):
    import torch
    from .budget_models import fit, score, specification, extract
    from .stage5_train import release

    folder.mkdir(exist_ok=True)
    fit_ids, dev = next(split(train, 10, 57))
    assert not {group(d) for d in train}.intersection(map(group, test))
    ds = [replace(d, target=None) for d in test]
    base = [unique(g) for g in generate(train, 'extended')]
    rows = options(base)

    def job(name, groups=None):
        path = folder/(name+'.json')
        md = folder/'models'/name
        if not path.exists():
            started = time.monotonic()
            for tmp in md.glob('*.pt.tmp'):
                tmp.unlink()
            free = shutil.disk_usage(folder).free/2**30
            print(folder.name, name, 'free GiB', round(free,1), flush=True)
            if free < 16:
                raise RuntimeError('Нужно 16 ГиБ свободного диска для атомарных чекпойнтов')
            spec = specification(name)
            if name in ('D1','T2'):
                spec.update(size='ru', model=specification('R3')['model'],
                            revision=specification('R3')['revision'],
                            kind='presence' if name=='D1' else 'binary',
                            length=512 if name=='D1' else 256, epochs=10, lr=1e-5)
            if name in ('R3','T2'):
                spec.update(k=max(8,max(map(len,base))))
            torch.cuda.reset_peak_memory_stats()
            tok,net = fit(folder,spec,train,rows,base,fit_ids.tolist(),dev.tolist(),
                          time.time()+365*86400, microbatch=2 if spec['length']==512 else 4)
            if name=='Q1':
                values = extract(folder,ds,spec,tok,net)
            else:
                if name=='R3':
                    spec = dict(spec,k=max(8,max(map(len,groups))))
                values = score(ds,options(groups),groups,spec,tok,net)
            assert len(values)==len(ds)
            save(md/'cost.json',dict(seconds=time.monotonic()-started,
                                     peak_gib=torch.cuda.max_memory_allocated()/2**30))
            save(path,values)
            del net,tok
            release()
        values = read(path)
        if not keep_weights:
            (md/'best.pt').unlink(missing_ok=True)
        if name=='Q1':
            (folder/'Q1.db').unlink(missing_ok=True)
        return values

    qa = job('Q1')
    regex = generate(ds,'extended')
    groups = [unique(extend(d,g,q)) for d,g,q in zip(ds,regex,qa,strict=True)]
    r3 = job('R3',groups)
    order = [sorted(range(len(g)),key=lambda j:-s[j])[:8] for g,s in zip(groups,r3,strict=True)]
    top = [[g[j] for j in idx] for g,idx in zip(groups,order)]
    l2 = job('L2',top)
    d1 = job('D1',top)
    t2 = job('T2',top)
    cat = CatBoostScorer(dict(seller_context=True,iterations=450,depth=6,learning_rate=.08,threads=4),42)
    cat.fit(train,base)
    cat.model.save_model(str(folder/'cat.cbm'))
    cs = cat.score(ds,top)
    records = []
    for i,g in enumerate(top):
        opts = [NONE]+[c.text for c in g]
        assert len(g)==len(t2[i])==len(cs[i]) and len(d1[i])==1
        assert len(l2[i])==len(opts) or not g
        q = {}
        for c in qa[i]:
            q[c['text']] = max(q.get(c['text'],-1e9),c['score'])
        spans = []
        for c in g:
            msg = ds[i].messages[c.message_index]
            assert not msg.side and msg.text[c.start:c.end]==c.text
            spans.append([c.message_index,c.start,c.end])
        records.append(dict(idx=ids[i],id=ds[i].chat_id,fold=folder.name,opts=opts,spans=spans,
            union=[c.text for c in groups[i]],regex=[c.text for c in regex[i]],
            qa=[q.get(c.text,-20.) for c in g],r3=[r3[i][j] for j in order[i]],
            l2=l2[i] or [1.],d1=d1[i][0],t2=t2[i],cat=cs[i]))
    save(folder/'scores.json',records)


def main(root, phase, keep=False):
    train,val = [load_dialogues(root/(n+'.csv'),True) for n in ('train','val')]
    manifest = dict(data=[digest(root/(n+'.csv')) for n in ('train','val')],keep=keep,
                    code={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')})
    file = root/'manifest.json'
    if file.exists() and read(file)!=manifest:
        raise ValueError('Изменились данные, код или настройки. Используйте другую папку запуска.')
    save(file,manifest)
    if (root/'folds.json').exists():
        folds = read(root/'folds.json')
    else:
        folds = plan(train,val)
        save(root/'folds.json',folds)
    print('Train/val',len(train),len(val),'Train after overlap exclusion',len(folds['val'][0]),flush=True)
    if phase=='plan':
        return
    for k,(a,b) in folds.items():
        folder = root/k
        if phase in ('all',k) and not (folder/'scores.json').exists():
            run_fold(folder,[train[i] for i in a],[(val if k=='val' else train)[i] for i in b],
                     b,keep or k=='val')
    if phase in ('all','compare'):
        from .moe_compare import compare
        compare(root,train,val,folds)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--phase',choices=['all','plan','compare','val',*map(str,range(5))],default='all')
    parser.add_argument('--keep',action='store_true')
    args = parser.parse_args()
    with (args.root/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(**vars(args))
