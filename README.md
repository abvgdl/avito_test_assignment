# Извлечение максимальной цены покупателя

Бейзлайн извлекает из диалога фрагмент, в котором покупатель сообщает, сколько готов заплатить. Для каждого `chat_id` результат содержит исходный фрагмент сообщения или `NONE`.

| Этап | Модель | Результат | Файл прогнозов |
| --- | --- | --- | --- |
| 1 | `extended` + CatBoost с контекстом продавца | **0,7630 macro-F1** на `val.csv` | `answer.csv` |
| 2 | `services_context` + `dialogue_presence` | **0,77879 macro-F1** на `val.csv` | `runs/dialogue_presence/stepik/answer.csv` |

## Этап 1. Генерация кандидатов и CatBoost

### Запуск

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m avito_price.run
python -m unittest discover -s tests -v
```

Запускайте из корня проекта. Код проверен с Python 3.9 и CatBoost 1.2.8 на CPU. Положите `train.csv`, `val.csv` и `test.csv` в `data/`. Первые два файла содержат `chat_id,vertical,payload,target`, тестовый содержит `chat_id,vertical,payload`. `payload` — JSON-массив с полями `text` и `side`. `side=false` обозначает покупателя. Индексы сообщений и символьные смещения начинаются с нуля, правая граница фрагмента исключается.

По умолчанию `stage=full` обучает CatBoost на `train`, подбирает один порог `NONE` по `val` и сохраняет прогнозы на `test`. В `runs/` для каждого запуска сохраняются разрешённая конфигурация, хеши входных данных и списков кандидатов, метрики, время, версия зависимостей, модель, прогнозы и ошибки на валидации. `answer.csv` имеет поля `chat_id,target_price` и повторяет порядок строк `test.csv`.

### Воспроизведение абляций

Все параметры заданы в [baseline.yaml](avito_price/conf/baseline.yaml). `numeric` извлекает суммы с цифрами, единицами и границами диапазонов. `extended` добавляет суммы словами и разговорные формы. Кандидаты берутся только из реплик покупателя. Для CatBoost можно отключить признаки из реплик продавца через `model.seller_context=false`.

```bash
# Генерация и её оценка отдельно от модели
python -m avito_price.run stage=generate generator.mode=numeric output_dir=runs/candidates_numeric
python -m avito_price.run stage=generate generator.mode=extended output_dir=runs/candidates_extended

# Сравнение двух скореров на одинаковом наборе extended
python -m avito_price.run -m stage=evaluate generator.mode=extended \
  candidate_dir=runs/candidates_extended model.name=rules,catboost

# Сравнение генераторов с фиксированным алгоритмом и настройками CatBoost
python -m avito_price.run stage=evaluate generator.mode=numeric \
  candidate_dir=runs/candidates_numeric output_dir=runs/numeric_catboost
python -m avito_price.run stage=evaluate generator.mode=extended \
  candidate_dir=runs/candidates_extended output_dir=runs/extended_catboost

# Запуск сохранённой модели и порога на test
python -m avito_price.run stage=predict checkpoint_dir=runs/extended_catboost \
  candidate_dir=runs/candidates_extended output_dir=runs/final
```

`candidate_dir` переиспользует сохранённые CSV кандидатов и проверяет их хеши вместе с хешами исходных данных. `output_dir` должен указывать на каталог нового запуска. Если Hydra отсутствует и зависимости CatBoost и PyYAML уже установлены, `python -m avito_price.run --plain KEY=VALUE ...` читает тот же YAML для одиночного запуска. Для перебора конфигураций Hydra нужен установленный `hydra-core`.

## Этап 2. Классификация наличия цены в диалоге

### Итоговый вариант `dialogue_presence`

Ранжировщик CatBoost с признаками `services_context` выбирает лучший фрагмент. Логистическая регрессия на TF‑IDF всего диалога оценивает вероятность того, что покупатель назвал свою цену. Модель получает реплики в исходном порядке с метками `BUYER` и `SELLER` и вертикаль. Выбранный фрагмент выдаётся, если произведение скора CatBoost и этой вероятности достигает **0,095**.

На `val.csv` вариант получил **0,77879 macro-F1** против 0,74410 у CatBoost с переподобранным порогом. F1 Services — **0,52632** против 0,41758. Пороги подбирались на пяти отложенных фолдах `train.csv`. В исходном запуске проверенный файл для Stepik сохранён в `runs/dialogue_presence/stepik/answer.csv`.

### Промежуточный TF‑IDF-фильтр

```bash
python -m avito_price.run stage=evaluate price_classifier.enabled=true \
  candidate_dir=runs/candidates_extended output_dir=runs/extended_catboost_price_classifier
```

TF‑IDF по символьным 3–5-граммам и словесным 1–2-граммам кодирует реплики покупателя. Логистическая регрессия дополнительно получает вертикаль и признаки генерации кандидатов. Метка `PRICE` соответствует `target != NONE`. Обе модели учатся на `train`. При включённом классификаторе `val` делится на две части со стратификацией по вертикали и наличию цены. Пороги подбираются на первой части. Метрики классификации и сравнение CatBoost с фильтром и без него считаются на второй части.

Итог сравнения берётся из `price_classifier` в `metrics.json`. `price_classifier_predictions.csv` содержит вероятности, признаки принадлежности к части валидации и оба прогноза. `price_classifier_grid.csv` содержит результаты подбора порогов. Фильтр включается тем же `price_classifier.enabled=true` при `stage=full` или `stage=predict` с чекпойнтом обученного классификатора.

С этим фильтром на платформе получено **0,75012 macro-F1**. Goods — 0,859, Transport — 0,884, Realty — 0,789, Services — 0,468.

### Диагностика перед экспериментом с энкодером

Положите архивы предыдущих запусков `dialogue_presence_evaluation.zip` и `services_evaluation.zip` в `runs/encoder/reference/`.

```bash
python -m avito_price.encoder_diagnostics
# Запуск с тем же YAML в среде без Hydra
python -m avito_price.encoder_diagnostics --plain
```

Команда проверяет SHA-256 `train.csv` и `val.csv` и воспроизводит ответы при пороге 0,095 по сохранённым скорам. В `runs/encoder/diagnosis/` сохраняются полный рейтинг кандидатов на `val`, метрики, конфиг и повторно обученный чекпойнт `dialogue_presence`. На отложенных фолдах `train` больше всего ошибок возникло при решении о выдаче цены. По результатам этой диагностики обучение энкодера пропущено.

### Отдельный эксперимент с ранжировщиком RuBERT-tiny2

Для запуска в JupyterLab нужен доступный CUDA-драйвер и PyTorch с CUDA. Установите зависимости энкодера в окружение выбранного ядра. `requirements-encoder.txt` фиксирует NumPy 1.26.4 для совместимости со старым CUDA-образом JupyterLab. Архивы `dialogue_presence_evaluation.zip` и `services_evaluation.zip` должны находиться в `runs/encoder/reference/`.

```bash
python -m pip install -r requirements-encoder.txt
nvidia-smi -L
python -m avito_price.encoder_reranking --config-name encoder_reranking_a100
```

Если в каталоге прерванного запуска уже есть `config.json`, для повтора задайте новый `output_dir`, например `output_dir=runs/encoder/reranking_a100_retry`.

Профиль A100 использует 256 токенов, батч 32 и три эпохи. На поддерживаемых CUDA-устройствах включается BF16. Модель учится на диалогах с точной ценой и конкурирующими кандидатами. Для каждого примера роли и границы текущего кандидата отмечены отдельными токенами. Списки кандидатов на `val.csv` сверяются с этапом 2. До чтения `val.csv` пороги произведения скоров подбираются на фолде 0 из архивных `train`-прогнозов. На `val` сравниваются CatBoost с исходным порогом, CatBoost с переподобранным порогом и RuBERT-tiny2 с теми же вероятностями `dialogue_presence`.

В `runs/encoder/reranking_a100/checkpoint/` сохраняются веса `model.safetensors`, токенизатор и конфиг модели. После оценки скрипт собирает `encoder_checkpoint.zip` с этой папкой, конфигом запуска, порогами и метриками. Архив можно скачать из JupyterLab и распаковать в каталог запуска для повторного инференса. Классификатор `dialogue_presence` загружается из отдельного чекпойнта диагностики.

`selected_policy` в `metrics.json` показывает выбранный вариант. При выборе `encoder` можно сформировать и проверить `answer.csv` из сохранённых моделей:

```bash
python -m avito_price.encoder_diagnostics
python -m avito_price.encoder_reranking --config-name encoder_reranking_a100 \
  phase=submission evaluation_run=runs/encoder/reranking_a100 \
  output_dir=runs/encoder/reranking_stepik
```

#### Дополнительные эпохи и более крупный энкодер на A100

Обновите код в распакованном проекте. Оставьте `train.csv`, `val.csv` и оба архива прошлых оценок на прежних местах. В JupyterLab запустите `%pip install -r requirements-encoder.txt`. Если ядро уже импортировало NumPy или Transformers, перезапустите его. Профили используют установленный в образе PyTorch с CUDA и NumPy 1.26.4.

Выполните эту ячейку из папки проекта. Сначала она разбирает прошлый прогон, если он сохранился на диске, затем последовательно обучает обе модели. Каждый запуск получает новую папку.

```python
from pathlib import Path
from subprocess import run
from sys import executable
from uuid import uuid4

import torch

assert torch.cuda.is_available(), "В ядре JupyterLab недоступна CUDA"
print(torch.cuda.get_device_name(0), flush=True)

common = [executable, "-m", "avito_price.encoder_reranking"]
old_run = Path("runs/encoder/reranking_a100_1b2dc191")
if (old_run / "val_rankings.jsonl").is_file():
    audit = f"runs/encoder/tiny2_previous_audit_{uuid4().hex[:8]}"
    print(audit, flush=True)
    run([*common, "phase=audit", f"evaluation_run={old_run}", f"output_dir={audit}"], check=True)

for profile in ("encoder_reranking_tiny2_a100", "encoder_reranking_e5_a100"):
    output = f"runs/encoder/{profile}_{uuid4().hex[:8]}"
    print(output, flush=True)
    run([*common, "--config-name", profile, f"output_dir={output}"], check=True)
```

Оба профиля используют одинаковые обучающие примеры, до восьми эпох, 256 токенов, батч 32 и `learning_rate=2e-5`. Меняется предобученная модель. После каждой эпохи измеряется top‑1 до `NONE` на одном и том же отложенном фолде 0 внутри `train`. По нему выбирается эпоха с максимальным числом точных первых кандидатов, при равенстве — более ранняя. Порог каждой модели подбирается для выбранной эпохи на этом же фолде. После фиксации эпохи и порога модель заново обучается на всём `train` и оценивается на `val.csv`. `test.csv` в этих запусках не используется.

`calibration_epochs.json` содержит сравнение эпох, в том числе третьей эпохи Tiny2 и E5. `metrics.json` содержит F1, top‑1 и разбор ошибок по вертикалям. В `decision_audit.json` можно сравнить скоры энкодера при пороге CatBoost и при собственном пороге энкодера. В `val_decisions.jsonl` есть решения по каждому диалогу, произведение скоров и признаки позиции, торга и совпадения с ценой продавца для случаев, где модели расходятся в выборе точного первого кандидата. Каждый обучающий запуск сохраняет свой `encoder_checkpoint.zip`.

#### Длинные прогоны Tiny2 и E5 на A100

Профили можно запускать независимо. У Tiny2 30 эпох, у E5-small 10. У каждого профиля две стадии обучения. Сначала модель обучается с исключённым фолдом 0 и измеряет на нём top‑1 после каждой эпохи. По скорам последней эпохи подбирается порог. Затем модель обучается на всём `train.csv` столько же эпох и оценивается на `val.csv`.

```bash
python -m avito_price.encoder_reranking --config-name encoder_reranking_tiny2_30_a100
python -m avito_price.encoder_reranking --config-name encoder_reranking_e5_10_a100
```

`calibration_epochs.json` обновляется после каждой эпохи на отложенном фолде. В итоговых метриках `best_top1_epoch` показывает максимум на этом фолде, а `selected_epoch` — длительность обучения на всём `train`. Параметр `refit_last_epoch=false` позволяет обучить итоговую модель до лучшей эпохи, как в прежнем прогоне Tiny2 с выбором эпохи.

## Метрики

| Что проверяем | Метрика |
| --- | --- |
| Генерация | Доля диалогов с ценой, где есть точный целевой фрагмент, и среднее число кандидатов на диалог |
| Ранжирование | Recall@1/3/5 и MRR, в том числе только по диалогам, где генератор нашёл целевой фрагмент |
| Весь пайплайн | Macro-F1 по Goods, Transport, Realty и Services. Совпадение проверяется посимвольно. `NONE` означает отсутствие извлечённого фрагмента |

В каждой вертикали локальный F1 равен `2 × число точных совпадений по цене / (число предсказаний цены + число размеченных цен)`. Встроенный `oracle` выбирает точное совпадение везде, где оно есть среди кандидатов, и показывает верхнюю границу F1 для этого набора спанов. На этапе 1 порог подбирался на всём `val.csv`. У промежуточного TF‑IDF-фильтра пороги подбирались на первой части `val.csv`, а качество оценивалось на второй. Для `dialogue_presence` пороги зафиксированы по прогнозам на отложенных фолдах `train.csv` до оценки на `val.csv`.

[Журнал экспериментов и разбор ошибок](EXPERIMENTS.md)
