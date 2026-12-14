# M5 Forecasting — Accuracy Baseline (LightGBM)

Baseline-решение для соревнования M5 Forecasting — Accuracy: прогноз ежедневных продаж 30 490 временных рядов (товар × магазин) на 28 дней вперёд для 10 магазинов Walmart в трёх штатах США.

Задача: multi-step forecasting, горизонт 28 дней, 30 490 рядов.
Метрика: WRMSSE, взвешенная RMSSE по 12 уровням иерархии.
Подход: глобальная регрессия LightGBM на табличных признаках: лаги, скользящие статистики, календарь, SNAP, относительная цена.
Статус: воспроизводимый baseline с временной валидацией. Это не соревновательное top-решение.

## Содержание

- Стек
- Структура проекта
- Быстрый старт
- Подготовка данных
- Запуск пайплайна
- Конфигурация
- Методология
- Оценка качества
- Ограничения baseline
- План развития
- Разработка и проверки
- Воспроизводимость окружения

## Стек

- Python 3.11–3.13, проверено на 3.13
- LightGBM с objective tweedie, scikit-learn
- pandas, numpy
- Poetry: pyproject.toml, poetry.lock
- Ruff для линтинга и форматирования, Mypy для типизации
- pytest, pytest-cov
- pre-commit, GitHub Actions
- пакет m5-wrmsse для расчёта метрики

## Структура проекта

```text
.
├── configs/
│   └── config.yaml
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── scripts/
│   ├── train.py
│   └── predict.py
├── src/
│   └── m5_forecast/
│       ├── config.py
│       ├── data/
│       │   ├── load.py
│       │   └── transform.py
│       ├── features/
│       │   └── build.py
│       ├── models/
│       │   ├── train.py
│       │   └── predict.py
│       ├── evaluation/
│       │   └── metrics.py
│       └── utils/
│           ├── io.py
│           └── log.py
├── tests/
│   ├── test_config.py
│   └── test_transform.py
├── .github/workflows/ci.yml
├── .pre-commit-config.yaml
├── .vscode/settings.json
├── Makefile
├── pyproject.toml
├── poetry.lock
└── poetry.toml
