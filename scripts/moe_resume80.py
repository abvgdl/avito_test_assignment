"""Build a standalone resume-only notebook from the exact 20 GiB source bundle."""
import ast
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "notebooks"
SOURCE = BASE / "moe_v2_a100_20gb.ipynb"
TARGET = BASE / "moe_v2_resume_a100_80gb.ipynb"
PIN = "e0195a37402ba2798794b2fa80dc8c51e4ddf36692545848f925825a443d5da8"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def change(text, old, new):
    if text.count(old) != 1:
        raise ValueError(old)
    return text.replace(old, new)


def training(src):
    src = change(src, "def fit(folder,", """def resume_micro(state, requested):
    if state is not None and state.get('profile') == 'a100_80':
        return min(state['micro'], requested)
    return requested


def fit(folder,""")
    src = change(src, "history,first,micro = state['history'],state['step'],state['micro']",
                 """history,first = state['history'],state['step']
            micro = resume_micro(state, micro)
            print('Resume',spec['name'],'step',first,'micro',state['micro'],'->',micro,flush=True)""")
    src = change(src, "n = math.ceil(len(train)/batch)",
                 """print(spec['name'],'micro',micro,'effective batch',batch,flush=True)
        n = math.ceil(len(train)/batch)""")
    src = change(src, "step=step,micro=micro,rng=", "step=step,micro=micro,profile='a100_80',rng=")
    src = change(src, "micro //= 2", """micro //= 2
                        print('GPU OOM, retry with micro',micro,flush=True)""")
    src = change(src, ",'осталось секунд',int(deadline-time.time())", "")
    return src


def runner(src):
    src = change(src, "microbatch=2 if spec['length']==512 else 4",
                 "batch=32, microbatch=16 if spec['length']==512 else 32")
    src = change(src, "    if file.exists() and read(file)!=manifest:", """    import os, json
    expected = read(file)
    if manifest['code'] != json.loads(os.environ['MOE80_CODE']):
        raise ValueError('Нарушена целостность кода профиля 80 ГБ')
    if expected['code'] != json.loads(os.environ['MOE20_CODE']):
        raise ValueError('Исходный запуск несовместим с профилем 80 ГБ')
    if manifest['data'] != expected['data'] or manifest['keep'] != expected['keep']:""")
    src = change(src, "    save(file,manifest)", """    if not (root/'folds.json').is_file():
        raise FileNotFoundError('Для продолжения нужен folds.json')
    manifest.update(profile='a100_80',batch=32,micro_512=16,micro_256=32)
    save(root/'profile_80gb.json',manifest)""")
    src = change(src, "    if phase=='plan':", """    if folds != {k:list(v) for k,v in plan(train,val).items()}:
        raise ValueError('Разбиение отличается от исходного. Проверьте версию sklearn и данные.')
    if phase=='plan':""")
    return src


INTRO = """# MoE v2 · продолжение на A100 80 ГБ

Остановите старый процесс, подключите тот же persistent_volume и запустите Run All.
Оставьте RUN='moe_v2_20gb'. Ноутбук продолжает существующий запуск, не создавая новый.
Если на старой машине меняли RUN, укажите прежнее имя. Используйте то же ядро Python с CUDA.

Микробатчи Q1, L2, D1 увеличены до 16, R3 и T2 до 32. Батч обновления остаётся 32.
Веса, оптимизатор, история и генераторы случайных чисел загружаются с последнего завершённого чекпойнта.
Работа после него повторится. Изменения в dropout и округлении могут менять метрики.
При нехватке VRAM обучение уменьшает микробатч. Не запускайте обе версии одновременно.
"""

PREFLIGHT = """import hashlib,os,sys,json,zipfile,shutil,time,fcntl,subprocess
from pathlib import Path
from IPython.display import FileLink,display

RUN='moe_v2_20gb'
PHASE='all'
volume=Path('/home/jovyan/persistent_volume')
root=volume/'runs'/RUN
if not (3,10)<=sys.version_info[:2]<(3,13):
    raise RuntimeError('Нужен Python 3.10–3.12')
for name in ('manifest.json','folds.json','train.csv','val.csv'):
    if not (root/name).is_file():
        raise FileNotFoundError(f'Нет {root/name}. Подключите прежний persistent_volume. Обучение не начато.')
with (root/'.run.lock').open('a') as lock:
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError('Старый запуск ещё работает. Сначала остановите его.')
    manifest=json.loads((root/'manifest.json').read_text())
    KEEP_FOLDS=manifest['keep']
    if manifest['data'] != [hashlib.sha256((root/n).read_bytes()).hexdigest() for n in ('train.csv','val.csv')]:
        raise ValueError('CSV отличаются от исходного запуска')
    print(root,'свободно ГиБ',round(shutil.disk_usage(root).free/2**30,1))
    progress=False
    for fold in ('0','1','2','3','4','val'):
        folder=root/fold
        if (folder/'scores.json').exists():
            print(fold,'готов')
            progress=True
            continue
        for name in ('Q1','R3','L2','D1','T2'):
            md=folder/'models'/name
            if (folder/(name+'.json')).exists():
                print(fold,name,'прогнозы готовы')
                progress=True
            elif (md/'trained.json').exists():
                if not (md/'best.pt').exists():
                    raise FileNotFoundError(md/'best.pt')
                print(fold,name,'обучена, остался инференс')
                progress=True
            elif (md/'resume.json').exists():
                state=json.loads((md/'resume.json').read_text())
                if not (md/state['file']).is_file():
                    raise FileNotFoundError(md/state['file'])
                print(fold,name,'продолжим из',state['file'])
                progress=True
            elif md.exists():
                print(fold,name,'нет завершённого чекпойнта, эта модель начнётся заново')
    if not progress:
        raise RuntimeError('Не найдено ни одного сохранённого результата или чекпойнта. Проверьте RUN и диск.')
"""


def build():
    nb = json.loads(SOURCE.read_text())
    cells = nb["cells"]
    original = json.loads("".join(cells[2]["source"])[8:].split("\npayload=")[0])
    if sha(json.dumps(original, sort_keys=True).encode()) != PIN:
        raise ValueError("Unknown 20 GiB notebook")
    hashes = {Path(k).name: sha(v.encode()) for k,v in original.items() if k.endswith(".py")}
    sources = dict(original)
    for key, adapt in [("budget_models", training), ("moe_oof", runner)]:
        name = f"avito_price/{key}.py"
        sources[name] = adapt(original[name])
    payload = json.dumps(sources,sort_keys=True).encode()
    init = "sources=" + json.dumps(sources,ensure_ascii=False,indent=1) + "\n"
    init += f"""payload=json.dumps(sources,sort_keys=True).encode()
old_hashes={hashes!r}
if hashlib.sha256(payload).hexdigest()!={sha(payload)!r} or manifest['code']!=old_hashes:
    raise ValueError('Код не совпадает с проверенной парой версий 20 и 80 ГБ')
"""
    setup = "".join(cells[3]["source"])
    setup = change(setup, "def logged(cmd,tag):", """env['MOE20_CODE']=json.dumps(old_hashes)
env['MOE80_CODE']=json.dumps({Path(k).name:hashlib.sha256(v.encode()).hexdigest() for k,v in sources.items() if k.endswith('.py')})
def logged(cmd,tag):""")
    setup = change(setup, "assert torch.cuda.mem_get_info()[0]>14*2**30",
                   "assert torch.cuda.mem_get_info()[1]>70*2**30, \"Нужна полная A100 80 ГБ\"")
    setup = change(setup, "if '%' not in line or", "if '100%' in line or '%' not in line or")
    for index, src in [(0,INTRO),(1,PREFLIGHT),(2,init),(3,setup)]:
        cells[index]["source"] = src.splitlines(True)
    for cell in cells:
        if cell["cell_type"]=="code":
            ast.parse("".join(cell["source"]))
    return json.dumps(nb,indent=1,ensure_ascii=False)+"\n"


if __name__ == "__main__":
    TARGET.write_text(build())
