"""Generate a code-only notebook with a verified separate input archive."""
import json,io,zipfile,base64,hashlib,sys,subprocess
from pathlib import Path

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):
            h.update(chunk)
    return h.hexdigest()

buf=io.BytesIO()
with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
    for name in ['__init__','data','candidates','metrics','encoder_ranker','stage4_store','pair_io','pair_eval',
                 'stage5','stage5_eval','stage5_train','stage5_model']:
        path=Path(f'avito_price/{name}.py')
        z.writestr(str(path),path.read_bytes())
    z.writestr('launch.py',"""import transformers.utils.import_utils as utils
utils._torchvision_available = utils._torchaudio_available = utils._librosa_available = False
import runpy
runpy.run_module('avito_price.stage5',run_name='__main__')
""")
cells=[]
def add(s,md=False):
    cell=dict(cell_type='markdown' if md else 'code',metadata={},source=s.strip().splitlines(True))
    if not md:
        compile(s,'cell','exec')
        cell.update(outputs=[], execution_count=None)
    cells.append(cell)

add('''# Этап 5 · выбор цены покупателя · A100
Положите stage5_inputs.zip и этот ноутбук в persistent_volume. Python 3.10 или 3.11, системный PyTorch с CUDA и BF16.
Выполните Run All. При обрыве повторите Run All с тем же RUN. Не запускайте две копии одновременно.
Требуется интернет при первой установке и загрузке базовых моделей. Рекомендуется 30 ГиБ свободного места.

В результате появятся stage5_report.zip, stage5_weights.zip и answer.csv. Если лидер val отличается от
основной версии, появится также answer_best_val.csv. Эти файлы приватные. Отправки на платформу нет.
Все выходы лежат в runs/stage5/stage5_v1 внутри постоянного тома. Промежуточный отчёт обновляется по этапам.
Только файл complete.json означает завершение экспорта.''',True)
add('''from pathlib import Path
import base64, json, zipfile, time, sys, os, hashlib, subprocess, fcntl, shutil
RUN = 'stage5_v1'
VOLUME = None
config = dict(seed=42, batch=32, epochs=5, patience=2, hard_weight=3.0, large_lr=1e-5)
paths={(p/n).resolve() for p in (Path.cwd(),Path.home(),Path('/home/jovyan'),Path('/'))
       for n in ('persistent_volume','persistnet_volume') if (p/n).is_dir()}
if VOLUME is None and len(paths)!=1:
    raise RuntimeError(f'Укажите VOLUME вручную. Найдено {paths}')
volume=Path(VOLUME).expanduser().resolve(strict=True) if VOLUME else paths.pop()
assert RUN.isidentifier()
folder=volume/'runs'/'stage5'/RUN
folder.mkdir(parents=True,exist_ok=True)
if 'lock' in globals(): lock.close()
lock=(folder/'run.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
print('Каталог',folder,'Свободно ГиБ',round(shutil.disk_usage(folder).free/2**30,1))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''): h.update(chunk)
    return h.hexdigest()
expected=%r
git_sha=%r
'''%(sha(sys.argv[1]),subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
add('''# Встроенный код. Файл ZIP содержит данные и сохранённые веса.
source=base64.b64decode(%r)
config.update(git=git_sha,source=hashlib.sha256(source).hexdigest(),inputs=expected)
cfg=folder/'config.json'
if cfg.exists() and json.loads(cfg.read_text())!=config:
    raise RuntimeError('Для изменённой конфигурации укажите другое имя RUN')
cfg.write_text(json.dumps(config))
(folder/'source.zip').write_bytes(source)
code=folder/'src'
with zipfile.ZipFile(folder/'source.zip') as z: z.extractall(code)
inp=folder/'inputs'
if not (folder/'unpacked.ok').exists():
    archive=next((p/'stage5_inputs.zip' for p in (volume,Path.cwd(),Path.home(),Path('/home/jovyan'))
                  if (p/'stage5_inputs.zip').is_file() and sha(p/'stage5_inputs.zip')==expected),None)
    if not archive: raise FileNotFoundError('Нужен оригинальный stage5_inputs.zip рядом с ноутбуком или на томе')
    with zipfile.ZipFile(archive) as z: z.extractall(inp)
for name,value in json.loads((inp/'manifest.json').read_text()).items():
    assert sha(inp/name)==value,name
(folder/'unpacked.ok').touch()
print('Входные данные и веса проверены')
'''%base64.b64encode(buf.getvalue()).decode())
add(r'''# Системный CUDA PyTorch остаётся прежним. Дополнительные пакеты устанавливаются отдельно.
deps=volume/'runs/stage5'/('deps-4513-'+sys.implementation.cache_tag)
logs=folder/'logs'
logs.mkdir(exist_ok=True)
env=dict(os.environ,PYTHONPATH=os.pathsep.join([str(code),str(deps)]),PYTHONNOUSERSITE='1',
         USE_TF='0',USE_TORCH='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',
         HF_HOME=str(volume/'runs/stage5/hf'),HF_HUB_DOWNLOAD_TIMEOUT='180',HF_HUB_DISABLE_XET='1')
def logged(args,name):
    path=logs/(name+'.log')
    print('Журнал',path,flush=True)
    with path.open('a',encoding='utf-8') as out:
        print(time.ctime(),file=out,flush=True)
        with subprocess.Popen([sys.executable,*args],cwd=code,env=env,stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT,text=True,errors='replace',pass_fds=(lock.fileno(),)) as proc:
            try:
                last=0
                for line in proc.stdout:
                    out.write(line)
                    out.flush()
                    if '%' not in line or time.monotonic()-last>8 or '100%' in line:
                        print(line,end='',flush=True)
                        last=time.monotonic()
            except BaseException:
                proc.terminate()
                raise
            if proc.wait(): raise RuntimeError(f'Этап {name} остановлен. Журнал {path}\n'+path.read_text()[-2000:])
def job(name):
    if (folder/'complete.json').exists():
        print('Уже завершено',name)
        return
    logged(['-u','launch.py',str(folder),name],name)
if not (folder/'complete.json').exists():
    logged(['-c',"import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.__version__, torch.cuda.get_device_name(0), 'VRAM свободно ГиБ',torch.cuda.mem_get_info()[0]/2**30)"],'device')
    if not (deps/'.ok').exists():
        logged(['-m','pip','install','--progress-bar','off','--only-binary=:all:','--retries','5',
                '--target',str(deps),'--upgrade','--index-url','https://pypi.org/simple',
                'numpy==1.26.4','transformers==4.51.3','huggingface-hub==0.34.4',
                'tokenizers==0.21.4','sentencepiece==0.2.0','tqdm==4.67.1'],'setup')
    logged(['-c',"import transformers.utils.import_utils as u; u._torchvision_available=u._torchaudio_available=u._librosa_available=False; from transformers import RobertaForSequenceClassification,BertForSequenceClassification,XLMRobertaForSequenceClassification; import torch, transformers; print(torch.__version__,transformers.__version__)"],'probe')
    (deps/'.ok').touch()''')
add('''# 1. Контроль B, smoke на 96 диалогах и Top-1/3/5/8
job('smoke')
job('frozen')''')
add('''# 2. Сравнение на одинаковом обучающем разбиении, 256 и 512 токенов
job('matched')
job('context512')''')
add('''# 1б. Дообучение на конкурирующих суммах
job('all_candidates')''')
add('''# 3. Увеличение модели
job('base')
job('ru')''')
add('''# 4. Четыре отложенных прогона и повышенный вес уверенных ошибок
for k in range(1,5):
    job('mine'+str(k))
job('hard')''')
add('''# 5. Совместное решение по вариантам и NONE
job('list_small')
job('list_best')''')
add('''# Фиксация выбора, инференс на test и экспорт
job('finish')
from IPython.display import FileLink,display
from csv import DictReader
with (folder/'comparison.csv').open() as f:
    for row in DictReader(f):
        print(f"{row['name']:20} Macro-F1 {float(row['macro_f1']):.5f}   Services {float(row['Services']):.5f}")
submission=json.loads((folder/'submission.json').read_text())
print(submission)
for name in ['stage5_report.zip','stage5_weights.zip',*submission]:
    p=folder/name
    if name.endswith('.zip'):
        with zipfile.ZipFile(p) as z: assert z.testzip() is None
    else:
        assert sha(p)==submission[name]['sha256']
    print(p,round(p.stat().st_size/2**20,2),'МиБ')
    if p.is_relative_to(Path.cwd()): display(FileLink(str(p.relative_to(Path.cwd()))))
(folder/'complete.json').write_text(json.dumps(dict(finished=time.time(),submission=submission)))
lock.close()
print('Этап 5 завершён')''')
Path('notebooks/stage5_a100.ipynb').write_text(json.dumps(dict(cells=cells,nbformat=4,nbformat_minor=4,
    metadata=dict(kernelspec=dict(name='python3',language='python',display_name='Python 3'))),
    ensure_ascii=False,indent=1))
