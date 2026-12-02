# Лабораторная работа №6. Регрессия

Дисциплина — Технологии анализа данных Datamining.

## Как запустить

Установить Python и выполнить команды из папки проекта. Данные лежат в файле `data/boston.csv`.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python boston_data.py
python explore.py
python regression.py
```

## Пункты задания

| Пункты | Что сделано | Файл |
| --- | --- | --- |
| 1–3 | Загрузка данных, проверка типов и пропусков | [boston_data.py](boston_data.py) |
| 4–8 | Корреляционная матрица, тепловая карта и диаграммы рассеяния | [explore.py](explore.py) |
| 9–13 | Подготовка выборок, линейная регрессия, прогнозы и метрики | [regression.py](regression.py) |
| 14 | Диаграмма «ящик с усами» и границы выбросов | [explore.py](explore.py) |
| 15–17 | Модели после удаления выбросов и сравнение метрик | [regression.py](regression.py) |

Диаграммы, прогнозы и таблицы сохраняются в папку `results`. Показатели моделей собраны в `results/metrics.csv`.

В отчёте есть решения, результаты и полный код. [PDF](report/ХалиловАА_Отчет_ЛР6.pdf) · [Word](report/ХалиловАА_Отчет_ЛР6.docx)
