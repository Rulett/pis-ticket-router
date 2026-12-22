# Ticket Router — автоматическая маршрутизация тикетов техподдержки


Система по теме и тексту русскоязычного обращения определяет одну из пяти категорий
(`tech_support`, `billing`, `access`, `product_info`, `security_incident`), выбирает очередь техподдержки
и отдаёт результат через REST API (FastAPI) и демонстрационный веб-интерфейс (Streamlit).
Основная модель — дообученная `bert-base-multilingual-cased` (mBERT), baseline — TF-IDF + логистическая регрессия.


## Структура репозитория

```
src/
  backend/
    app/                        REST API (FastAPI)
      main.py                   создание приложения, middleware, обработчики ошибок
      api/                      маршруты (routes/) и общее состояние сервиса (deps.py)
      core/                     настройки и пути
      db/                       хранилище результатов и обратной связи (PostgreSQL / JSONL)
      schemas/                  модели запросов и ответов
      services/                 загрузка моделей и маршрутизация по очередям
      utils/                    метрики качества
    configs/routing.json        категории -> очереди, приоритет, SLA, порог уверенности
    migrations/, alembic.ini    миграции схемы базы данных (Alembic)
    ml/                         данные, обучение, оценка, выгрузка обратной связи, нагрузочный тест
    tests/                      pytest: маршрутизация, хранилище, API
  ui/                           веб-интерфейс Streamlit
data/
  raw/, processed/              синтетический набор и выборки train/val/test
  challenge/                    контрольный набор из 150 обращений вне шаблонов генератора
models/                         веса обученных моделей
reports/                        метрики, матрицы ошибок, эксперименты, графики EDA
infra/
  docker/                       Dockerfile для API и интерфейса
  docker-compose.yml            PostgreSQL, API и интерфейс
  .env.example                  пример настроек базы данных и модели
  requirements/                 зависимости образов (api.txt, ui.txt) и разработки (dev.txt)
pyproject.toml                  метаданные проекта и настройки pytest
.github/workflows/ci.yml        CI: проверка данных, тесты, сборка образов
```

## Подготовка данных

- `data/raw/tickets_raw.csv` — исходный синтетический набор (1 525 RU-тикетов, 5 категорий).
- `src/backend/ml/prepare_data.py` — очистка HTML/пробелов, удаление точных и нечётких дубликатов (TF-IDF cos >= 0.85), стратифицированный split 70/15/15 (`random_state=42`).
- `src/backend/ml/run_eda.py` — расчёт перцентилей токенов mBERT и генерация графиков в `reports/`.

```bash
python src/backend/ml/prepare_data.py && python src/backend/ml/run_eda.py
python src/backend/ml/verify_data.py  
```

## Обучение и оценка

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r infra/requirements/dev.txt
python src/backend/ml/train_baseline.py
python src/backend/ml/train_encoder.py --model bert-base-multilingual-cased --out models/mbert --lr 3e-5 --epochs 3
python src/backend/ml/train_encoder.py --model cointegrated/rubert-tiny2 --out models/rubert_tiny2 --lr 3e-4 --epochs 5
python src/backend/ml/evaluate.py
```

## Запуск системы (Docker)

```bash
cp infra/.env.example infra/.env
docker compose -f infra/docker-compose.yml up --build -d
# API:        http://localhost:8000/docs
# Health:     http://localhost:8000/health
# Интерфейс:  http://localhost:8501
# PostgreSQL: localhost:5432, база ticket_router
```

Настройки базы данных и модели задаются в `infra/.env`. Модель выбирается переменными: `MODEL_NAME=mbert` (по умолчанию), `MODEL_NAME=rubert_tiny2`,
или `MODEL_BACKEND=tfidf MODEL_NAME=baseline`.

Пример запроса:

```bash
curl -X POST http://localhost:8000/v1/tickets/classify \
  -H "Content-Type: application/json" \
  -d '{"subject": "Списали дважды", "body": "С карты дважды списали оплату за подписку"}'
```

## Хранение результатов и обратная связь

В Docker Compose результаты классификации сохраняются в PostgreSQL 18 (сервис `db`, том `pgdata`):

- `predictions` — тема и текст тикета, категория, уверенность, очередь, флаг ручной сортировки, модель, время ответа;
- `feedback` — категория, которую подтвердил или исправил оператор.

Схема базы создаётся и обновляется миграциями Alembic. Сервис api при запуске дожидается готовности базы и сам применяет
недостающие миграции. Вручную это делается так:

```bash
DATABASE_URL=postgresql+psycopg://router:router@localhost:5432/ticket_router \
  alembic -c src/backend/alembic.ini upgrade head
```

Новая миграция после изменения таблиц в `app/db/storage.py`:

```bash
alembic -c src/backend/alembic.ini revision --autogenerate -m "describe change"
```

Оператор отправляет решение из интерфейса или запросом:

```bash
curl -X POST http://localhost:8000/v1/tickets/<request_id>/feedback \
  -H "Content-Type: application/json" \
  -d '{"correct_category": "billing", "comment": "проверено"}'
```

Проверенные обращения выгружаются в формате обучающих выборок для дообучения модели:

```bash
DATABASE_URL=postgresql+psycopg://router:router@localhost:5432/ticket_router \
  python src/backend/ml/export_feedback.py --out data/feedback/labelled.csv
```

Без `DATABASE_URL` (локальный запуск) те же данные пишутся в `logs/requests.jsonl` и `logs/feedback.jsonl`.

## Запуск без Docker

```bash
uvicorn app.main:app --app-dir src/backend --port 8000
API_URL=http://localhost:8000 streamlit run src/ui/streamlit_app.py
```

## Тесты

```bash
pytest
python src/backend/ml/benchmark_api.py --url http://localhost:8000 --n 200 --workers 8
```
