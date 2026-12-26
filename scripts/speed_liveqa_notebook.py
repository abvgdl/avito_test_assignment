"""Generate the 40 GB benchmark with an explicitly substituted Live QA checkpoint."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'notebooks/architecture_speed_a100_40gb.ipynb'
DEST=ROOT/'notebooks/architecture_speed_liveqa_a100_40gb.ipynb'

RESTORE=r"""# Restore only Pair inference inputs, never retrain or copy a large QA checkpoint.
def sha_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
    return h.hexdigest()
def find_archive(name):
    for p in (VOLUME/name,Path.cwd()/name,Path.home()/name):
        if p.is_file():return p
    raise FileNotFoundError(f'Загрузите {name} в {VOLUME}')
inputs=Path(PAIR_INPUTS) if PAIR_INPUTS else find_archive('pair_inputs.zip')
report_archive=Path(PAIR_REPORT) if PAIR_REPORT else find_archive('pair_report.zip')
qa=Path(LIVE_QA)
qa_meta=qa.parent/'complete.json'
assert qa.is_file() and qa_meta.is_file(), (qa,qa_meta)
expected_live='2c41bca796f74071ef431375e1eec00d9dbc6df9a23d4051e13ea3ef399c21bc'
expected_pair='a2c46161ecd03fb4cf54363d16d09c22e5427c1c6b6acd2366c2e31ff9345b4c'
qa_sha=sha_file(qa)
assert qa_sha==expected_live==json.loads(qa_meta.read_text())['sha'], 'Это не проверенный checkpoint Live'
PAIR_ROOT.mkdir(parents=True,exist_ok=True)
def extract_selected(z,names):
    for name in names:
        # All paths selected explicitly or from the checkpoint/ directory.
        rel=Path(name)
        if rel.is_absolute() or '..' in rel.parts:raise ValueError(name)
        dst=PAIR_ROOT/rel
        dst.parent.mkdir(parents=True,exist_ok=True)
        if dst.is_file():
            with z.open(name) as a,dst.open('rb') as b:
                same=True
                while True:
                    x,y=a.read(2**20),b.read(2**20)
                    if x!=y:same=False;break
                    if not x:break
            if not same:raise ValueError(f'Содержимое уже существующего файла отличается: {dst}')
            continue
        tmp=dst.with_name(dst.name+'.partial')
        with z.open(name) as a,tmp.open('wb') as b:shutil.copyfileobj(a,b,2**20)
        tmp.replace(dst)
with zipfile.ZipFile(inputs) as z,zipfile.ZipFile(report_archive) as r:
    manifest=json.loads(z.read('manifest.json'))
    assert manifest==json.loads(r.read('manifest.json')), 'Архивы Pair относятся к разным запускам'
    assert sha_file(VAL)==manifest['val.csv'], 'val.csv не совпадает с исходным Pair'
    assert json.loads(r.read('qa/complete.json'))['sha']==expected_pair, 'Не тот исходный Pair report'
    names=['train.csv','model.cbm','dialogue_presence.joblib']+[n for n in z.namelist() if n.startswith('checkpoint/') and not n.endswith('/')]
    assert 'checkpoint/model.safetensors' in names and 'checkpoint/config.json' in names
    extract_selected(z,names)
    for name in ('train.csv','model.cbm','dialogue_presence.joblib'):
        assert sha_file(PAIR_ROOT/name)==manifest[name], name
    extract_selected(r,[f'val/full/{n}.json' for n in ('pool','config','folds','predictions','qwen_zero','tlite_zero')])
(PAIR_ROOT/'qa').mkdir(exist_ok=True)
for source,name in ((qa,'best.pt'),(qa_meta,'complete.json')):
    dst=PAIR_ROOT/'qa'/name
    if dst.is_symlink() or dst.exists():
        if dst.resolve()!=source.resolve():raise ValueError(f'Неожиданный файл: {dst}')
    else:dst.symlink_to(source.resolve())
profile=dict(variant='Pair_liveQA',qa_sha256=qa_sha,original_pair_qa_sha256=expected_pair,
             qa_path=str(qa),historical_stacker=True,decoder_batch=DECODER_BATCH,
             input_archive_sha256=sha_file(inputs),report_archive_sha256=sha_file(report_archive))
profile_path=root/'pair_profile.json'
old_manifest=root/'benchmark_manifest.json'
if old_manifest.exists() and not profile_path.exists():
    previous=json.loads(old_manifest.read_text())
    if previous.get('pair_artifacts'):
        raise RuntimeError('В этом RUN уже использовался другой Pair; укажите новый RUN.')
if profile_path.exists() and json.loads(profile_path.read_text())!=profile:
    raise RuntimeError('Изменились входы Pair_liveQA: используйте другой RUN')
profile_path.write_text(json.dumps(profile,indent=2))
print('Pair_liveQA готов:',PAIR_ROOT)
"""
RELABEL=r"""def relabel_report():
    # The backend uses A5/no_llm internally; reports must not mislabel substitution.
    import csv
    aliases={'A5':'Pair_liveQA','no_llm':'Pair_liveQA_no_llm'}
    m=root/'metrics.json'
    data=json.loads(m.read_text())
    for k in aliases:
        if k in data:
            data[aliases[k]]=data.pop(k)
            data[aliases[k]]['qa_sha256']=qa_sha
            data[aliases[k]]['reference_note']='Historical original Pair with different QA; not identical-weight reproduction'
    m.write_text(json.dumps(data,ensure_ascii=False,indent=2))
    for name in ('comparison.csv','predictions.csv'):
        p=root/name
        with p.open(newline='') as f:rows=list(csv.reader(f))
        if not rows:continue
        if name=='comparison.csv':
            for row in rows[1:]:row[0]=aliases.get(row[0],row[0])
        else:rows[0]=[aliases.get(k,k) for k in rows[0]]
        tmp=p.with_suffix('.partial')
        with tmp.open('w',newline='') as f:csv.writer(f).writerows(rows)
        tmp.replace(p)
"""
CACHE=r"""# Check pinned decoder files before timing, not during inference.
if DECODER_READY:
    config=json.loads((PAIR_ROOT/'val/full/config.json').read_text())['config']
    cache_check='''import sys
from pathlib import Path
from avito_price.decoder_backend import missing_snapshot_files, decoder_source
import json
config=json.loads(sys.argv[1])
cache=Path(sys.argv[2])
for name in ('qwen','tlite'):
    s=config[name]
    path=cache/f"models--{s['model'].replace('/','--')}"/'snapshots'/s['revision']
    missing=missing_snapshot_files(path)
    if missing and sys.argv[3]=='1':
        decoder_source(s['model'],s['revision'])
        missing=missing_snapshot_files(path)
    if missing:raise FileNotFoundError(f"{name}: {path}: {missing}")
    print(name,'cache OK')
'''
    cache_env=dict(dec_env)
    if DOWNLOAD_MISSING_DECODERS:
        cache_env.update(HF_HUB_OFFLINE='0',TRANSFORMERS_OFFLINE='0')
    check_result=subprocess.run([dec_python,'-c',cache_check,json.dumps(config),str(HF/'hub'),str(int(DOWNLOAD_MISSING_DECODERS))],cwd=src,env=cache_env)
    if check_result.returncode:
        DECODER_READY=False
        print('Кэш LLM неполный: Pair_liveQA без LLM доступен. Для скачивания вне замера включите DOWNLOAD_MISSING_DECODERS=True и повторите запуск.')
"""

def build():
    nb=json.loads(SOURCE.read_text())
    cells=nb['cells']
    def set_source(cell,s):
        if cell['cell_type']=='code':compile(s,'notebook cell','exec')
        cell['source']=s.splitlines(True)
    def code(s):
        cell=dict(cell_type='code',metadata={},execution_count=None,outputs=[])
        set_source(cell,s)
        return cell
    s=''.join(cells[0]['source'])
    set_source(cells[0],s+'\n**Pair_liveQA:** заменён только QA-чекпойнт (проверенный Live), исторический селектор и остальные модели сохраняются. Загрузи pair_inputs.zip и pair_report.zip в persistent_volume. Новые предсказания сравниваются с историческим Pair, не являются точным воспроизведением. Если предыдущий MoE запуск завершён на той же GPU, используется тот же RUN и его готовые стадии.\n')
    s=''.join(cells[1]['source']).replace("PAIR_ROOT=VOLUME/'runs/pair/pair_v1'","PAIR_ROOT=VOLUME/'runs/pair/pair_liveqa_speed_inputs'\nPAIR_INPUTS=None # по умолчанию persistent_volume/pair_inputs.zip\nPAIR_REPORT=None # по умолчанию persistent_volume/pair_report.zip\nLIVE_QA=VOLUME/'runs/pair/live_v1/qa/best.pt'\nDOWNLOAD_MISSING_DECODERS=False # True только если есть место и время на скачивание")
    set_source(cells[1],s)
    s=''.join(cells[3]['source'])
    a=s.index('if pair_missing(PAIR_ROOT):')
    b=s.index('missing_pair=pair_missing(PAIR_ROOT)',a)
    s=s[:a]+s[b:]
    s=s.replace("pair_artifacts={str(p):[p.stat().st_size,p.stat().st_mtime_ns] for p in pair_files(PAIR_ROOT)} if PAIR_READY else None","pair_artifacts={str(p):[p.stat().st_size,p.stat().st_mtime_ns] for p in pair_files(PAIR_ROOT)+[p for p in (PAIR_ROOT/'checkpoint').rglob('*') if p.is_file()]} if PAIR_READY else None")
    set_source(cells[3],s)
    # Keep the original payload, source digest, and MoE run identity untouched.
    s=''.join(cells[5]['source'])
    s=RELABEL+'\n'+s
    s=s.replace("step('report')\n    archive()", "step('report')\n    relabel_report()\n    archive()")
    s=s.replace("'benchmark_manifest.json'))","'benchmark_manifest.json','pair_profile.json'))")
    set_source(cells[5],s)
    s=''.join(cells[-1]['source']).replace("step('report')\narchive()","step('report')\nrelabel_report()\narchive()")
    set_source(cells[-1],s)
    # Cache checks are untimed and happen before invoking any GPU jobs.
    cells.insert(5,code(CACHE))
    cells.insert(3,code(RESTORE))
    return json.dumps(nb,ensure_ascii=False,indent=1)+'\n'

if __name__=='__main__':
    DEST.write_text(build())
    print(DEST)
