# Weather Forecasting: LSTM vs Transformer (PyTorch)

![Python](https://img.shields.io/badge/Python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11%2Bcu128-ee4c2c)
![License](https://img.shields.io/badge/License-MIT-green)

Проект по прогнозированию влажности и температуры воздуха на основе истории из 72 последовательных наблюдений (~9 суток при шаге 3 часа). Сравниваю две архитектуры — LSTM и Transformer — с простым baseline (persistence) на отложенной тестовой выборке.

По MAE LSTM выигрывает у baseline на 37.3% (влажность) и 46.7% (температура).

![MAE comparison](training_results/plots/mae_comparison.png)

## Результаты на тесте (с 29.12.2023)

**Влажность:**

| Модель | MAE, % | RMSE | R² |
|---|---|---|---|
| Baseline | 8.194 | 11.710 | 0.6082 |
| LSTM | **5.137** | **7.302** | **0.8476** |
| Transformer | 5.160 | 7.367 | 0.8449 |

**Температура:**

| Модель | MAE, °C | RMSE | R² |
|---|---|---|---|
| Baseline | 1.732 | 2.415 | 0.9514 |
| LSTM | **0.924** | **1.294** | **0.9860** |
| Transformer | 0.948 | 1.328 | 0.9853 |

На таком объёме данных LSTM оказалась чуть стабильнее и точнее Transformer'а по обоим параметрам. Полные результаты лежат в [`training_results/training_results.json`](training_results/training_results.json).

![R2 comparison](training_results/plots/r2_comparison.png)

## Данные

- Источник: [pogodaiklimat.ru](https://pogodaiklimat.ru), Москва (станция 27612).
- 33 246 наблюдений с 01.01.2014 по 30.09.2025.
- Шаг в основном 3 часа, но попадаются часовые участки и пропуски.
- Влажность 12–100%, температура −29.9…+34.6 °C.

## Что внутри

- 12 признаков: сырые ряды, циклические (час, месяц, день года) и скользящие mean/std за 24 наблюдения. Скользящие окна причинные, без заглядывания в будущее.
- RobustScaler (квантили 25–75), обучается только на train. Значения клипятся в ±5.
- Хронологический сплит 70/15/15: train до 06.01.2022, val до 29.12.2023, test — всё после.
- Метрики считаются в исходном масштабе, по сырым (не клипнутым) целям.
- Последовательности, попадающие в разрывы больше 6 часов, отбрасываются — это около 3% данных (1 080 штук).
- Оптимизация: AdamW (lr 1e-3, weight decay 1e-4), Huber loss, ReduceLROnPlateau, early stopping (patience 15), gradient clipping, AMP (mixed precision), сид 42.
- LSTM: 2 слоя по 256, всего 835 841 параметр. Transformer: 3 слоя, d_model 128, 4 головы, 604 801 параметр.
- Обучение всех 4 моделей занимает около 5.5 минут на RTX 3070.

![Training losses](training_results/plots/training_losses.png)

## Как запустить

Нужен Python 3.12. Обученные модели уже лежат в репозитории, так что можно сразу запускать интерактивный режим.

```powershell
git clone https://github.com/USERNAME/weather-forecast-ml.git
cd weather-forecast-ml
py -3.12 -m venv venv
venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128   # для GPU NVIDIA
pip install -r requirements.txt
python main.py