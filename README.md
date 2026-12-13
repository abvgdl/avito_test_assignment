# Извлечение максимальной цены покупателя

Бейзлайн извлекает из диалога фрагмент, в котором покупатель сообщает, сколько готов заплатить. Для каждого `chat_id` результат содержит исходный фрагмент сообщения или `NONE`. Лучший запуск на `val.csv` дал **0,7630 macro-F1** по четырём вертикалям. Его прогнозы на `test.csv` записаны в `answer.csv`.

## Запуск

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m avito_price.run
python -m unittest discover -s tests -v
```

Запускайте из корня проекта. Код проверен с Python 3.9 и CatBoost 1.2.8 на CPU. Положите `train.csv`, `val.csv` и `test.csv` в `data/`. Первые два файла содержат `chat_id,vertical,payload,target`, тестовый содержит `chat_id,vertical,payload`. `payload` — JSON-массив с полями `text` и `side`. `side=false` обозначает покупателя. Индексы сообщений и символьные смещения начинаются с нуля, правая граница фрагмента исключается.

По умолчанию `stage=full` обучает CatBoost на `train`, подбирает один порог `NONE` по `val` и сохраняет прогнозы на `test`. В `runs/` для каждого запуска сохраняются разрешённая конфигурация, хеши входных данных и списков кандидатов, метрики, время, версия зависимостей, модель, прогнозы и ошибки на валидации. `answer.csv` имеет поля `chat_id,target_price` и повторяет порядок строк `test.csv`.

## Воспроизведение абляций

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

### Классификатор PRICE/NONE

```bash
python -m avito_price.run stage=evaluate price_classifier.enabled=true \
  candidate_dir=runs/candidates_extended output_dir=runs/extended_catboost_price_classifier
```

TF‑IDF по символьным 3–5-граммам и словесным 1–2-граммам кодирует реплики покупателя. Логистическая регрессия дополнительно получает вертикаль и признаки генерации кандидатов. Метка `PRICE` соответствует `target != NONE`. Обе модели учатся на `train`. При включённом классификаторе `val` делится на две части со стратификацией по вертикали и наличию цены. Пороги подбираются на первой части. Метрики классификации и сравнение CatBoost с фильтром и без него считаются на второй части.

Итог сравнения берётся из `price_classifier` в `metrics.json`. `price_classifier_predictions.csv` содержит вероятности, признаки принадлежности к части валидации и оба прогноза. `price_classifier_grid.csv` содержит результаты подбора порогов. Фильтр включается тем же `price_classifier.enabled=true` при `stage=full` или `stage=predict` с чекпойнтом обученного классификатора.

## Метрики

| Что проверяем | Метрика |
| --- | --- |
| Генерация | Доля диалогов с ценой, где есть точный целевой фрагмент, и среднее число кандидатов на диалог |
| Ранжирование | Recall@1/3/5 и MRR, в том числе только по диалогам, где генератор нашёл целевой фрагмент |
| Весь пайплайн | Macro-F1 по Goods, Transport, Realty и Services. Совпадение проверяется посимвольно. `NONE` означает отсутствие извлечённого фрагмента |

В каждой вертикали F1 равен `2 × число точных совпадений по цене / (число предсказаний цены + число размеченных цен)`. Встроенный `oracle` выбирает точное совпадение везде, где оно есть среди кандидатов, и показывает верхнюю границу F1 для этого набора спанов. Порог подбирается на той же валидации, для которой приведены результаты.

[Журнал экспериментов и разбор ошибок](EXPERIMENTS.md)
