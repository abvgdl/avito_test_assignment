"""Generate self-contained JupyterLab inference benchmark."""
import argparse,base64,io,json,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--gpu",choices=("40","80"),default="80")
args=parser.parse_args()
cells=[]
def md(s):cells.append(dict(cell_type='markdown',metadata={},source=s.splitlines(True)))
def code(s):
    compile(s,'notebook cell','exec')
    cells.append(dict(cell_type='code',metadata={},source=s.splitlines(True),execution_count=None,outputs=[]))
md("""# Сравнение качества и скорости финальных архитектур (A100)
Только полный val.csv. Веса экспертов не обучаются. Pair A5 и no_llm используют восстановленные исторические grouped-val логрег-стекеры (вне замера); это исследовательский cross-fit на val. MoE использует замороженные fusion-веса из train OOF.
Полное сравнение: A100 80 ГБ (Pair BF16). На 20 ГБ установите FULL_PAIR=False. Повторный запуск пропускает законченные стадии; незавершённая стадия пересчитывается с чистым кэшем. Результаты разных GPU не смешиваются. Ни test.csv, ни старые веса не изменяются. Если Pair не найден, выполняются MoE/L2; можно позже добавить Pair в тот же RUN.
""")
code("""from pathlib import Path
import os,sys,json,shutil,hashlib,subprocess,time,fcntl,zipfile,io,base64
from IPython.display import display,FileLink
VOLUME=Path('/home/jovyan/persistent_volume')
PAIR_ROOT=VOLUME/'runs/pair/pair_v1'
MOE_ROOT=VOLUME/'runs/moe_v2_20gb'
VAL=MOE_ROOT/'val.csv'
HF=VOLUME/'runs/pair/hf'
RUN='architecture_speed_v1'
FULL_PAIR=True # False на MIG 20 ГБ
ENCODER_DEPS=None # путь к deps_* из MoE, если не найден автоматически
DECODER_PYTHON=None # путь .../env-.../bin/python из Pair
assert VOLUME.is_dir(),VOLUME
root=VOLUME/'runs'/RUN
root.mkdir(parents=True,exist_ok=True)
if 'lock' in globals():lock.close()
lock=(root/'run.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
print(root,'Свободно ГиБ',round(shutil.disk_usage(root).free/2**30,2))
""")
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted((ROOT/'avito_price').rglob('*')):
        if p.is_file() and p.suffix in ('.py','.yaml','.yml'):z.write(p,p.relative_to(ROOT))
    for n in ('requirements-moe.txt','requirements-encoder.txt','requirements-pair.txt'):z.write(ROOT/n,n)
code("payload=base64.b64decode("+repr(base64.b64encode(buf.getvalue()).decode())+")\nsource_sha=hashlib.sha256(payload).hexdigest()\nsrc=root/('src_'+source_sha[:12])\nwith zipfile.ZipFile(io.BytesIO(payload)) as z:z.extractall(src)\nprint(source_sha)\n")
code("""# MoE is independently usable even if the historical Pair run is missing.
def pair_files(path):
    return [path/'train.csv',path/'checkpoint/config.json',path/'model.cbm',
            path/'dialogue_presence.joblib',path/'qa/best.pt',path/'qa/complete.json',
            *[path/'val/full'/f'{n}.json' for n in ('pool','config','folds','predictions','qwen_zero','tlite_zero')]]
def pair_missing(path):
    return [str(p) for p in pair_files(path) if not p.is_file()]
if pair_missing(PAIR_ROOT):
    alternatives=[p for p in (VOLUME/'runs/pair').glob('*') if p.is_dir() and not pair_missing(p)]
    if len(alternatives)==1:
        PAIR_ROOT=alternatives[0]
        print('Найден полный Pair:',PAIR_ROOT)
    elif alternatives:
        print('Найдено несколько Pair:',alternatives,'Укажите PAIR_ROOT вручную.')
missing_pair=pair_missing(PAIR_ROOT)
PAIR_READY=not missing_pair
if not PAIR_READY:
    print('Pair временно пропущен. MoE/L2 продолжат работу. Не найдены:\\n'+'\\n'.join(missing_pair))
required=[VAL,MOE_ROOT/'val/cat.cbm',MOE_ROOT/'fusion/M0.joblib',MOE_ROOT/'fusion/M1.joblib',MOE_ROOT/'fusion/calibration.json']
for name in ('Q1','R3','L2','D1','T2'):
    required += [MOE_ROOT/'val/models'/name/'best.pt',MOE_ROOT/'val/models'/name/'trained.json',MOE_ROOT/'val/models'/name/'architecture/config.json']
for name in ('M2','M3','M4_rank','M4_emit','M5'):
    required += [MOE_ROOT/'fusion'/f'{name}_{seed}.npz' for seed in (42,123,777)]
missing=[str(p) for p in required if not p.is_file()]
if missing:raise FileNotFoundError('Не найдены артефакты старых запусков:\\n'+'\\n'.join(missing))
if shutil.disk_usage(root).free<3*2**30:raise RuntimeError('Нужно минимум 3 ГиБ свободного диска; старые веса не удаляем')
signature=dict(source=source_sha,val=hashlib.sha256(VAL.read_bytes()).hexdigest(),
               artifacts={str(p):[p.stat().st_size,p.stat().st_mtime_ns] for p in required})
pair_artifacts={str(p):[p.stat().st_size,p.stat().st_mtime_ns] for p in pair_files(PAIR_ROOT)} if PAIR_READY else None
print('val SHA',signature['val'])
""")
code("""# Старый encoder runtime и отдельный decoder runtime (без конфликтов CUDA).
base=dict(os.environ,PYTHONNOUSERSITE='1',USE_TF='0',USE_TORCH='1',
          TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
          HF_HOME=str(HF),HF_HUB_CACHE=str(HF/'hub'),AVITO_DECODER_HUB_CACHE=str(HF/'hub'),
          HF_HUB_OFFLINE='1',HF_HUB_DISABLE_XET='1',PYTHONUNBUFFERED='1')
launch='import transformers.utils.import_utils as u;u._torchvision_available=u._torchaudio_available=u._librosa_available=False;'
probe='import torch,transformers,sklearn,catboost,json; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(json.dumps(dict(gpu=torch.cuda.get_device_name(0),total=torch.cuda.mem_get_info()[1],free=torch.cuda.mem_get_info()[0],torch=torch.__version__,transformers=transformers.__version__,sklearn=sklearn.__version__,catboost=catboost.__version__)))'
def check(p,env,expected,encoder):
    r=subprocess.run([str(p),'-c',(launch if encoder else '')+probe],env=env,cwd=src,capture_output=True,text=True)
    if r.returncode:print(r.stderr[-1000:]);return None
    d=json.loads(r.stdout.splitlines()[-1])
    return d if d['transformers']==expected and d['sklearn']=='1.6.1' and d['catboost']=='1.2.8' else None
enc_python=sys.executable
choices=[Path(ENCODER_DEPS)] if ENCODER_DEPS else sorted(MOE_ROOT.glob('deps_*'),reverse=True)+[None]
for deps in choices:
    enc_env=dict(base,PYTHONPATH=os.pathsep.join([str(src)]+([str(deps)] if deps else [])))
    enc_info=check(enc_python,enc_env,'4.51.3',True)
    if enc_info:break
else:
    deps=root/'encoder_deps'
    subprocess.run([enc_python,'-m','pip','install','--target',str(deps),'--upgrade','--no-cache-dir','--progress-bar','off','--index-url','https://pypi.org/simple','-r',str(src/'requirements-moe.txt')],check=True)
    enc_env=dict(base,PYTHONPATH=os.pathsep.join([str(src),str(deps)]))
    enc_info=check(enc_python,enc_env,'4.51.3',True)
    if not enc_info:raise RuntimeError('Не удалось подготовить encoder runtime')
print('Encoder:',enc_info)
if enc_info['free']<14*2**30:raise RuntimeError('Нужно 14 ГиБ свободной VRAM')
dec_info=None
DECODER_READY=PAIR_READY and FULL_PAIR and enc_info['free']>30*2**30
if PAIR_READY and FULL_PAIR and not DECODER_READY:print('Меньше 30 ГиБ свободной VRAM: декодеры пропущены; Pair no_llm доступен.')
if DECODER_READY:
    choices=[Path(DECODER_PYTHON)] if DECODER_PYTHON else sorted((VOLUME/'runs/pair').glob('env-*/bin/python'))
    for p in choices:
        lib=p.parent.parent/'lib'/('python'+str(sys.version_info.major)+'.'+str(sys.version_info.minor))/'site-packages'
        dec_env=dict(base,PYTHONPATH=str(src),LD_LIBRARY_PATH=':'.join([str(q) for q in (lib/'nvidia').glob('*/lib')]+[str(lib/'torch/lib'),os.getenv('LD_LIBRARY_PATH','')]))
        dec_info=check(p,dec_env,'5.5.0',False)
        if dec_info:dec_python=str(p);break
    if not dec_info:
        DECODER_READY=False
        print('Decoder runtime не найден; A5 пропущен. Укажите DECODER_PYTHON из прошлого запуска.')
    elif dec_info['free']<=30*2**30:
        DECODER_READY=False
        print('Недостаточно VRAM в decoder runtime; A5 пропущен.')
    else:print('Decoder:',dec_info)
signature['encoder']={k:v for k,v in enc_info.items() if k!='free'}
manifest=root/'benchmark_manifest.json'
old=json.loads(manifest.read_text()) if manifest.exists() else {}
if old:
    # Former manifests recorded all artifacts together. Accept only if the
    # already measured MoE inputs and hardware are identical.
    prior_artifacts=old.get('artifacts',{})
    common={k:v for k,v in signature.items() if k!='artifacts'}
    if any(old.get(k)!=v for k,v in common.items()) or any(prior_artifacts.get(k)!=v for k,v in signature['artifacts'].items()):
        raise RuntimeError('Изменились веса, данные, код или GPU. Укажите другой RUN.')
old_pair=old.get('pair_artifacts') or {k:v for k,v in old.get('artifacts',{}).items() if k not in signature['artifacts']} or None
if old_pair and pair_artifacts and old_pair!=pair_artifacts:raise RuntimeError('Изменились входы Pair; используйте другой RUN.')
signature['pair_artifacts']=pair_artifacts or old_pair
signature['decoder']={k:v for k,v in dec_info.items() if k!='free'} if dec_info else old.get('decoder')
if old.get('decoder') and old['decoder']!=signature['decoder']:raise RuntimeError('Другой decoder runtime; новый RUN')
manifest.write_text(json.dumps(signature,indent=2))
""")
code("""def step(stage):
    is_dec=stage in ('qwen','tlite')
    py,en=(dec_python,dec_env) if is_dec else (enc_python,enc_env)
    prefix='import runpy;runpy.run_module("avito_price.speed_benchmark",run_name="__main__")'
    cmd=[py,'-u','-c',('' if is_dec else launch)+prefix,'--pair',str(PAIR_ROOT),'--moe',str(MOE_ROOT),'--out',str(root),'--val',str(VAL),'--stage',stage]
    log=root/(stage+'.log')
    print(stage,'→',log,flush=True)
    with log.open('a',encoding='utf8') as f:
        proc=subprocess.Popen(cmd,cwd=src,env=en,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',pass_fds=(lock.fileno(),))
        last=0
        try:
            for line in proc.stdout:
                f.write(line);f.flush()
                if '%' not in line or time.monotonic()-last>25:
                    print(line.rstrip(),flush=True);last=time.monotonic()
            if proc.wait():raise RuntimeError(stage+'\\n'+log.read_text()[-5000:])
        finally:
            if proc.poll() is None:proc.terminate();proc.wait()
def archive():
    tmp=root/'speed_report.partial'
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in root.iterdir():
            if p.is_file() and (p.name.endswith('.done.json') or p.suffix=='.log' or p.name in ('comparison.csv','metrics.json','predictions.csv','benchmark_manifest.json')):
                z.write(p,p.name)
    tmp.replace(root/'speed_report.zip')
def stage(name):
    if not (root/(name+'.done.json')).is_file():step(name)
    else:print('Пропускаем',name)
    step('report')
    archive()
""")
md("## 1. MoE и L2 напрямую — сначала получаем результаты без генеративных LLM.")
code("""for s in ('Q1','R3','L2','L2_direct','D1','T2','cat','M0','M1','M2','M3','M4','M5'):
    stage(s)
""")
md("## 2. Pair — восстановление исторических стекеров вне замера. Старые прогнозы только для cross-fit и проверки, эксперты пересчитываются.")
code("""if PAIR_READY:
    for s in ('pair_prepare','pair_qa','pair_pool','no_llm'):
        stage(s)
    if DECODER_READY:
        for s in ('qwen','tlite','A5'):stage(s)
    else:print('A5 пропущен; результаты MoE/L2 и Pair no_llm сохраняются.')
else:print('Pair пропущен: нужны артефакты старого запуска. MoE/L2 завершены.')
""")
md("## 3. Отчёт. Время — сумма холодных стадий (загрузка моделей, подготовка, вычисление, запись), без установки зависимостей, скачивания и обучения. Throughput всего val, не latency p95. Пик VRAM — максимум пиков стадий. При возобновлении учитывается только успешно завершённый чистый запуск стадии.")
code("""step('report')
archive()
print((root/'comparison.csv').read_text())
display(FileLink(os.path.relpath(root/'speed_report.zip')))
display(FileLink(os.path.relpath(root/'comparison.csv')))
lock.close()
""")
nb=dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python')),nbformat=4,nbformat_minor=4)
if args.gpu=="40":
    # Keep the 80 GB profile intact. Limit only the decoder batch, not encoder
    # batches, options, precision, prompts or model checkpoints.
    for cell in cells:
        text="".join(cell["source"])
        text=text.replace("A100 80 ГБ (Pair BF16)", "A100 40 ГБ (Pair BF16, начальный батч декодеров 8, при OOM — уменьшение до 1)")
        text=text.replace("RUN='architecture_speed_v1'", "RUN='architecture_speed_a100_40gb_v1'\nDECODER_BATCH=8")
        text=text.replace("signature=dict(source=source_sha,val=", "signature=dict(decoder_batch=DECODER_BATCH,source=source_sha,val=")
        text=text.replace("    log=root/(stage+'.log')", "    if is_dec:cmd+=['--decoder-batch',str(DECODER_BATCH)]\n    log=root/(stage+'.log')")
        if cell["cell_type"]=="code":compile(text,"40 GB notebook cell","exec")
        cell["source"]=text.splitlines(True)
path=ROOT/'notebooks'/('architecture_speed_a100_40gb.ipynb' if args.gpu=="40" else 'architecture_speed_a100.ipynb')
path.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n')
print(path)
