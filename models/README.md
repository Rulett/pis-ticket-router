# Артефакты моделей

Для получения весов модели:

1. Скачать архивы из раздела **Releases** репозитория и распаковать сюда (`models/mbert`, `models/rubert_tiny2`).
2. Обучить локально:

```bash
python src/backend/ml/train_baseline.py                       # models/baseline
python src/backend/ml/train_encoder.py --model bert-base-multilingual-cased --out models/mbert --lr 3e-5 --epochs 3
python src/backend/ml/train_encoder.py --model cointegrated/rubert-tiny2 --out models/rubert_tiny2 --lr 3e-4 --epochs 5
```
