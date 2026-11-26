"""
Прогнозирование влажности и температуры по 72 последовательным наблюдениям.
Модели: LSTM и Transformer (PyTorch). Сравнение с наивным baseline (persistence).
Интерактивный режим: оценка на любую дату по историческим аналогам (климатологическая).

Запуск: python main.py   (Python 3.10+)
"""

import copy
import json
import math
import pickle
import time
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import RobustScaler
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset

# ------------------------------ Конфигурация ---------------------------------
SEED = 42
SEQUENCE_LENGTH = 72
EPOCHS = 50
BATCH_SIZE = 512
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
EARLY_STOP_PATIENCE = 15
CLIP_VALUE = 5.0
TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15
MAX_GAP_HOURS = 6  # последовательности через разрывы больше этого отбрасываются

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset"
RESULTS_DIR = BASE_DIR / "training_results"
MODELS_DIR = RESULTS_DIR / "models"
PLOTS_DIR = RESULTS_DIR / "plots"

FEATURES = [
    "humidity", "temperature",
    "hour_sin", "hour_cos", "month_sin", "month_cos", "day_sin", "day_cos",
    "humidity_rolling_mean", "humidity_rolling_std",
    "temperature_rolling_mean", "temperature_rolling_std",
]
TARGETS = {"humidity": 0, "temperature": 1}

HUMIDITY_FILES = ["humidity_series_combined.csv", "humidity.csv", "humidity_data.csv"]
TEMPERATURE_FILES = ["temperature_series_combined.csv", "temperature.csv", "temperature_data.csv"]


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_device() -> torch.device:
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        props = torch.cuda.get_device_properties(0)
        print(f"Устройство: cuda ({props.name}, {props.total_memory / 1024 ** 3:.1f} GB)")
        return torch.device("cuda")
    print("Устройство: cpu (CUDA недоступна, обучение будет медленнее)")
    return torch.device("cpu")


DEVICE = setup_device()
USE_AMP = DEVICE.type == "cuda"


# ------------------------------ Модели ---------------------------------------
class LSTMWeatherModel(nn.Module):
    """LSTM: последний скрытый статус -> MLP -> скалярный прогноз."""

    def __init__(self, input_size, hidden_size=256, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, dropout=dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 128), nn.ReLU(),
            nn.Dropout(0.1), nn.Linear(128, 1),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class TransformerWeatherModel(nn.Module):
    """Transformer-энкодер с синусоидальными позиционными кодировками -> mean pooling -> MLP."""

    def __init__(self, input_size, d_model=128, nhead=4, num_layers=3,
                 dropout=0.2, max_seq_length=SEQUENCE_LENGTH):
        super().__init__()
        self.input_projection = nn.Linear(input_size, d_model)
        self.register_buffer("positional_encoding",
                             self._sinusoidal_pe(max_seq_length, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=512,
            dropout=dropout, batch_first=True, activation="relu",
        )
        self.transformer_encoder = nn.TransformerEncoder(layer, num_layers)
        self.fc = nn.Sequential(nn.Linear(d_model, 64), nn.ReLU(), nn.Linear(64, 1))

    @staticmethod
    def _sinusoidal_pe(max_len, d_model):
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return pe.unsqueeze(0)

    def forward(self, x):
        x = self.input_projection(x)
        x = x + self.positional_encoding[:, : x.size(1), :]
        x = self.transformer_encoder(x)
        return self.fc(x.mean(dim=1))


# ------------------------------ Данные ---------------------------------------
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Единая генерация признаков для обучения и инференса.
    Все скользящие окна причинные (center=False), без подглядывания в будущее."""
    df = df.copy()
    dt = df["datetime"]
    df["hour_sin"] = np.sin(2 * np.pi * dt.dt.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * dt.dt.hour / 24)
    df["month_sin"] = np.sin(2 * np.pi * dt.dt.month / 12)
    df["month_cos"] = np.cos(2 * np.pi * dt.dt.month / 12)
    df["day_sin"] = np.sin(2 * np.pi * dt.dt.day_of_year / 365)
    df["day_cos"] = np.cos(2 * np.pi * dt.dt.day_of_year / 365)
    for col in ("humidity", "temperature"):
        df[f"{col}_rolling_mean"] = df[col].rolling(24, min_periods=1).mean()
        df[f"{col}_rolling_std"] = df[col].rolling(24, min_periods=2).std().fillna(0.0)
    return df


def find_data_files():
    def find(names):
        for name in names:
            path = DATA_DIR / name
            if path.exists():
                return path
        return None
    return find(HUMIDITY_FILES), find(TEMPERATURE_FILES)


def load_dataset():
    """Загрузка, очистка и объединение рядов влажности и температуры."""
    hum_path, temp_path = find_data_files()
    if hum_path is None or temp_path is None:
        print(f"Не найдены файлы данных в {DATA_DIR}/.")
        print("Ожидаются humidity_series_combined.csv и temperature_series_combined.csv")
        return None

    hum = pd.read_csv(hum_path)
    temp = pd.read_csv(temp_path)
    for df, col in ((hum, "humidity"), (temp, "temperature")):
        if "datetime" not in df.columns or col not in df.columns:
            print(f"В файле '{col}' нужны колонки 'datetime' и '{col}'. Найдено: {list(df.columns)}")
            return None

    for df in (hum, temp):
        df["datetime"] = pd.to_datetime(df["datetime"], dayfirst=True, errors="coerce")
    hum = hum.dropna(subset=["datetime", "humidity"]).sort_values("datetime").drop_duplicates("datetime")
    temp = temp.dropna(subset=["datetime", "temperature"]).sort_values("datetime").drop_duplicates("datetime")

    df = pd.merge(hum[["datetime", "humidity"]], temp[["datetime", "temperature"]],
                  on="datetime", how="inner").dropna().reset_index(drop=True)
    if df.empty:
        print("После объединения не осталось данных.")
        return None

    print(f"Загружено {len(df):,} записей: {df['datetime'].min()} — {df['datetime'].max()}")
    print(f"Влажность: {df['humidity'].min():.1f}…{df['humidity'].max():.1f}% | "
          f"Температура: {df['temperature'].min():.1f}…{df['temperature'].max():.1f}°C")
    return df


def prepare_data(df: pd.DataFrame, sequence_length: int = SEQUENCE_LENGTH) -> dict:
    """Хронологический сплит 70/15/15. Scaler — только на train.
    Последовательности, пересекающие разрывы данных (> MAX_GAP_HOURS), отбрасываются."""
    df = build_features(df)
    raw = df[FEATURES].to_numpy(dtype=np.float64)
    times = df["datetime"].to_numpy()

    gaps_h = np.diff(times).astype("timedelta64[h]").astype(np.int64)
    valid = np.lib.stride_tricks.sliding_window_view(gaps_h <= MAX_GAP_HOURS, sequence_length).all(axis=1)

    n_total = len(df) - sequence_length
    n_seq = int(valid.sum())
    if n_seq < 100:
        raise ValueError(f"Слишком мало данных: {n_seq} последовательностей")

    train_end = int(n_seq * TRAIN_FRACTION)
    val_end = int(n_seq * (TRAIN_FRACTION + VAL_FRACTION))

    target_rows = np.arange(sequence_length, len(df))[valid]
    fit_end = int(target_rows[train_end - 1]) + 1
    scaler = RobustScaler(quantile_range=(25, 75)).fit(raw[:fit_end])
    scaled = np.clip(scaler.transform(raw), -CLIP_VALUE, CLIP_VALUE).astype(np.float32)

    windows = np.lib.stride_tricks.sliding_window_view(scaled, sequence_length, axis=0)[:-1]
    X = np.ascontiguousarray(windows.transpose(0, 2, 1))[valid]
    y_scaled = scaled[sequence_length:][valid]
    y_raw = raw[sequence_length:, :2][valid]
    baseline_raw = raw[sequence_length - 1: -1, :2][valid]
    target_dt = times[sequence_length:][valid]

    def t(a):
        return torch.from_numpy(np.ascontiguousarray(a))

    data = {
        "X_train": t(X[:train_end]), "X_val": t(X[train_end:val_end]), "X_test": t(X[val_end:]),
        "y_train": {k: t(y_scaled[:train_end, i]) for k, i in TARGETS.items()},
        "y_val": {k: t(y_scaled[train_end:val_end, i]) for k, i in TARGETS.items()},
        "y_val_raw": {k: y_raw[train_end:val_end, i] for k, i in TARGETS.items()},
        "y_test_raw": {k: y_raw[val_end:, i] for k, i in TARGETS.items()},
        "baseline_test": {k: baseline_raw[val_end:, i] for k, i in TARGETS.items()},
        "scaler": scaler,
    }
    print(f"Последовательностей: {n_total:,} | отброшено (разрывы > {MAX_GAP_HOURS} ч): "
          f"{n_total - n_seq:,} | итого: {n_seq:,}")
    print(f"Train {train_end:,} / val {val_end - train_end:,} / test {n_seq - val_end:,}")
    print(f"Граница train/val: {pd.Timestamp(target_dt[train_end])} | "
          f"val/test: {pd.Timestamp(target_dt[val_end])}")
    return data


def save_preprocessing_artifacts(scaler: RobustScaler) -> None:
    with open(MODELS_DIR / "weather_scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open(MODELS_DIR / "features.json", "w", encoding="utf-8") as f:
        json.dump(FEATURES, f, ensure_ascii=False, indent=2)


def inverse_target(values, scaler: RobustScaler, idx: int):
    return np.asarray(values) * scaler.scale_[idx] + scaler.center_[idx]


def compute_metrics(y_true, y_pred) -> dict:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def evaluate_baseline(data: dict) -> dict:
    print("\nBaseline (persistence), test:")
    results = {}
    for target in TARGETS:
        results[target] = compute_metrics(data["y_test_raw"][target], data["baseline_test"][target])
        m = results[target]
        print(f"  {target:12s} MAE={m['mae']:.3f}  RMSE={m['rmse']:.3f}  R2={m['r2']:.4f}")
    return results


# ------------------------------ Обучение -------------------------------------
def train_model(model, X_train, y_train, X_val, y_val, model_name: str, epochs: int = EPOCHS) -> dict:
    model.to(DEVICE)
    pin = USE_AMP
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=BATCH_SIZE,
                              shuffle=True, pin_memory=pin)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=BATCH_SIZE,
                            shuffle=False, pin_memory=pin)

    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
    criterion = nn.HuberLoss()
    grad_scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

    history = {"train": [], "val": []}
    best_val, best_state, bad_epochs = float("inf"), None, 0
    print(f"\nОбучение: {model_name} | параметров: {sum(p.numel() for p in model.parameters()):,}")
    start = time.time()

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE, non_blocking=pin), yb.to(DEVICE, non_blocking=pin)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=USE_AMP):
                loss = criterion(model(xb).squeeze(-1), yb)
            grad_scaler.scale(loss).backward()
            grad_scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            grad_scaler.step(optimizer)
            grad_scaler.update()
            train_loss += loss.item()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE, non_blocking=pin), yb.to(DEVICE, non_blocking=pin)
                with torch.amp.autocast("cuda", enabled=USE_AMP):
                    val_loss += criterion(model(xb).squeeze(-1), yb).item()

        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        history["train"].append(train_loss)
        history["val"].append(val_loss)

        prev_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_loss)
        new_lr = optimizer.param_groups[0]["lr"]
        if new_lr < prev_lr:
            print(f"  LR снижен: {prev_lr:.2e} -> {new_lr:.2e}")

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"  Эпоха {epoch:3d}/{epochs} | train {train_loss:.4f} | "
                  f"val {val_loss:.4f} | {time.time() - epoch_start:.1f}с")
        if bad_epochs >= EARLY_STOP_PATIENCE:
            print(f"  Early stopping на эпохе {epoch} (лучшая val: {best_val:.4f})")
            break

    model.load_state_dict(best_state)
    print(f"  Готово за {time.time() - start:.1f}с | лучшая val loss: {best_val:.4f}")
    return history


@torch.no_grad()
def predict_scaled(model, X: torch.Tensor, batch_size: int = 1024) -> np.ndarray:
    model.eval()
    outs = []
    for start in range(0, len(X), batch_size):
        batch = X[start:start + batch_size].to(DEVICE)
        with torch.amp.autocast("cuda", enabled=USE_AMP):
            outs.append(model(batch).float().cpu())
    return torch.cat(outs).numpy().ravel()


def evaluate_models(models: dict, data: dict) -> dict:
    results = {target: {} for target in TARGETS}
    for (target, arch), model in models.items():
        idx = TARGETS[target]
        val_pred = inverse_target(predict_scaled(model, data["X_val"]), data["scaler"], idx)
        test_pred = inverse_target(predict_scaled(model, data["X_test"]), data["scaler"], idx)
        results[target][arch] = {
            "val": compute_metrics(data["y_val_raw"][target], val_pred),
            "test": compute_metrics(data["y_test_raw"][target], test_pred),
        }
    return results


# ------------------------------ Графики --------------------------------------
def plot_training_losses(histories: list, names: list) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("Функции потерь при обучении", fontsize=16, fontweight="bold")
    for ax, name, hist in zip(axes.flat, names, histories):
        epochs = range(1, len(hist["train"]) + 1)
        ax.plot(epochs, hist["train"], label="train", linewidth=2)
        ax.plot(epochs, hist["val"], label="val", linewidth=2, linestyle="--")
        ax.axvline(int(np.argmin(hist["val"])) + 1, color="red", linestyle=":", alpha=0.6)
        ax.set_title(name, fontweight="bold")
        ax.set_xlabel("Эпоха")
        ax.set_ylabel("Huber loss")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "training_losses.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_metric_comparison(results: dict, baseline: dict, metric: str,
                           filename: str, title: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, target, label in zip(axes, TARGETS, ("Влажность", "Температура")):
        archs = list(results[target])
        labels = ["Baseline"] + [a.upper() if a == "lstm" else a.capitalize() for a in archs]
        values = [baseline[target][metric]] + [results[target][a]["test"][metric] for a in archs]
        bars = ax.bar(labels, values, color=["gray", "steelblue", "darkorange"], alpha=0.85)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontweight="bold")
        base = values[0]
        if metric == "mae" and base > 0:
            for i, v in enumerate(values[1:], start=1):
                ax.text(i, v / 2, f"{(base - v) / base * 100:+.1f}%",
                        ha="center", va="center", color="white", fontweight="bold")
        if metric == "r2":
            ax.set_ylim(min(0.0, min(values) - 0.1), max(1.0, max(values) + 0.1))
        ax.set_title(f"{title}: {label}", fontweight="bold")
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / filename, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ------------------------------ Прогнозатор (исторические аналоги) -----------
class WeatherPredictor:
    """Интерактивный прогноз на любую дату по историческим аналогам.
    Контекст собирается из наблюдений за тот же календарный период (месяц, день ±1)
    прошлых лет. Это климатологическая оценка типичных условий, а не оперативный прогноз.
    """

    def __init__(self, historical_df: pd.DataFrame):
        with open(MODELS_DIR / "weather_scaler.pkl", "rb") as f:
            self.scaler = pickle.load(f)
        with open(MODELS_DIR / "features.json", encoding="utf-8") as f:
            self.features = json.load(f)
        with open(MODELS_DIR / "model_info.json", encoding="utf-8") as f:
            self.model_info = json.load(f)
        self.hist = historical_df.set_index("datetime").sort_index()
        self.cache = {}

    def _model(self, arch: str, target: str):
        key = (arch, target)
        if key not in self.cache:
            classes = {"lstm": LSTMWeatherModel, "transformer": TransformerWeatherModel}
            model = classes[arch](self.model_info["input_size"]).to(DEVICE)
            model.load_state_dict(torch.load(MODELS_DIR / f"{arch}_{target}.pth",
                                             map_location=DEVICE, weights_only=True))
            model.eval()
            self.cache[key] = model
        return self.cache[key]

    def _context(self, target_dt: datetime):
        seq = self.model_info.get("sequence_length", SEQUENCE_LENGTH)
        idx = self.hist.index
        mask = ((idx.month == target_dt.month)
                & (np.abs(idx.day - target_dt.day) <= 1)
                & (idx.year < target_dt.year))
        pool = self.hist.loc[mask]
        if pool.empty:
            pool = self.hist
        pool = pool.reset_index()
        # Блоки «год-месяц-день»: внутри блока наблюдения идут хронологически,
        # блоки — от свежих лет к старым (аналогия «недавнее прошлое важнее»)
        keys = sorted(pool[["year", "month", "day"]].drop_duplicates().itertuples(index=False, name=None),
                      reverse=True) if "year" in pool else []
        pool["year"] = pool["datetime"].dt.year
        pool["month"] = pool["datetime"].dt.month
        pool["day"] = pool["datetime"].dt.day
        keys = sorted(pool[["year", "month", "day"]].drop_duplicates().itertuples(index=False, name=None),
                      reverse=True)
        blocks = [g.sort_values("datetime") for _, g in pool.groupby(["year", "month", "day"])]
        blocks.sort(key=lambda g: g["datetime"].iloc[0], reverse=True)
        parts, total = [], 0
        for b in blocks:
            parts.append(b)
            total += len(b)
            if total >= seq:
                break
        context = pd.concat(parts, ignore_index=True)
        if len(context) < seq:
            context = pd.concat([context] * math.ceil(seq / len(context)), ignore_index=True)
        return build_features(context).tail(seq), "analog"

    def predict(self, date_str: str, hour: int) -> dict:
        target_dt = datetime.strptime(date_str, "%d.%m.%Y").replace(hour=hour)
        context, mode = self._context(target_dt)
        raw = context[self.features].to_numpy(dtype=np.float64)
        scaled = np.clip(self.scaler.transform(raw), -CLIP_VALUE, CLIP_VALUE).astype(np.float32)
        x = torch.from_numpy(scaled).unsqueeze(0).to(DEVICE)

        preds = {}
        for target, i in TARGETS.items():
            arch = self.model_info["best_models"][target]
            with torch.no_grad():
                out = self._model(arch, target)(x).item()
            preds[target] = float(inverse_target(out, self.scaler, i))

        return {
            "date": date_str,
            "time": f"{hour:02d}:00",
            "humidity": round(min(100.0, max(0.0, preds["humidity"])), 1),
            "temperature": round(preds["temperature"], 1),
            "mode": mode,
            "models": dict(self.model_info["best_models"]),
        }


def _print_prediction(p: dict) -> None:
    print(f"\n  {p['date']} {p['time']}: влажность {p['humidity']}%, "
          f"температура {p['temperature']}°C")
    print(f"  Модели: влажность — {p['models']['humidity']}, "
          f"температура — {p['models']['temperature']}")
    print("  Режим: исторические аналоги (климатологическая оценка типичных условий).")


def interactive_predict_mode() -> None:
    print("\n" + "=" * 60)
    print("ИНТЕРАКТИВНЫЙ РЕЖИМ ПРОГНОЗИРОВАНИЯ")
    print("=" * 60)
    required = [MODELS_DIR / f"{a}_{t}.pth" for t in TARGETS for a in ("lstm", "transformer")]
    required += [MODELS_DIR / n for n in ("weather_scaler.pkl", "features.json", "model_info.json")]
    missing = [p.name for p in required if not p.exists()]
    if missing:
        print(f"Отсутствуют файлы: {', '.join(missing)}")
        print("Сначала обучите модели (пункт 1 главного меню).")
        return

    df = load_dataset()
    if df is None:
        return
    predictor = WeatherPredictor(df)

    while True:
        print("\n1. Прогноз на конкретную дату и час\n2. Выйти в главное меню")
        choice = input("Введите номер (1-2): ").strip()
        if choice == "2":
            return
        if choice != "1":
            print("Неверный выбор. Введите 1 или 2.")
            continue

        date_str = input("Дата (ДД.ММ.ГГГГ): ").strip()
        try:
            datetime.strptime(date_str, "%d.%m.%Y")
        except ValueError:
            print("Неверный формат даты. Пример: 15.12.2025")
            continue
        hour_str = input("Час (0-23): ").strip()
        try:
            hour = int(hour_str)
        except ValueError:
            print("Час должен быть целым числом от 0 до 23.")
            continue
        if not 0 <= hour <= 23:
            print("Час должен быть в диапазоне 0-23.")
            continue

        try:
            _print_prediction(predictor.predict(date_str, hour))
        except Exception as e:
            print(f"Не удалось выполнить прогноз: {e}")


def make_automatic_predictions() -> None:
    print("\n" + "=" * 60)
    print("АВТОМАТИЧЕСКИЙ ПРОГНОЗ НА КОНКРЕТНЫЕ ДАТЫ")
    print("=" * 60)
    df = load_dataset()
    if df is None:
        return
    predictor = WeatherPredictor(df)
    target_dates = [("15.12.2025", [6, 12, 18]), ("18.12.2025", [6, 12, 18])]
    results = []
    for date_str, hours in target_dates:
        for hour in hours:
            try:
                p = predictor.predict(date_str, hour)
                results.append(p)
                _print_prediction(p)
            except Exception as e:
                print(f"  {date_str} {hour:02d}:00 — ошибка: {e}")
    if results:
        path = RESULTS_DIR / "automatic_predictions.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"generation_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                       "predictions": results}, f, ensure_ascii=False, indent=2)
        print(f"\nПрогнозы сохранены: {path}")


# ------------------------------ Основной пайплайн ----------------------------
def main_training() -> None:
    set_seed()
    start = time.time()
    print("\n" + "=" * 60)
    print("ОБУЧЕНИЕ МОДЕЛЕЙ ПРОГНОЗИРОВАНИЯ ПОГОДЫ")
    print("=" * 60)

    df = load_dataset()
    if df is None:
        return
    data = prepare_data(df)
    save_preprocessing_artifacts(data["scaler"])
    baseline = evaluate_baseline(data)

    models, histories, names = {}, [], []
    for target in TARGETS:
        for arch, cls in (("lstm", LSTMWeatherModel), ("transformer", TransformerWeatherModel)):
            name = f"{arch.upper()} / {target}"
            model = cls(len(FEATURES))
            histories.append(train_model(
                model, data["X_train"], data["y_train"][target],
                data["X_val"], data["y_val"][target], name))
            names.append(name)
            models[(target, arch)] = model
            torch.save(model.state_dict(), MODELS_DIR / f"{arch}_{target}.pth")
            print(f"  Сохранено: {arch}_{target}.pth")

    results = evaluate_models(models, data)
    best = {t: min(results[t], key=lambda a: results[t][a]["val"]["mae"]) for t in TARGETS}

    print("\n" + "=" * 60)
    print("РЕЗУЛЬТАТЫ НА TEST (исходный масштаб)")
    print("=" * 60)
    for target in TARGETS:
        print(f"\n{target}:")
        for arch, m in results[target].items():
            t = m["test"]
            mark = " <- лучшая (по val)" if arch == best[target] else ""
            print(f"  {arch:12s} MAE={t['mae']:.3f}  RMSE={t['rmse']:.3f}  R2={t['r2']:.4f}{mark}")

    improvement = {}
    for target in TARGETS:
        base = baseline[target]["mae"]
        best_mae = results[target][best[target]]["test"]["mae"]
        improvement[target] = float((base - best_mae) / base * 100) if base > 0 else 0.0
        print(f"Улучшение к baseline ({target}): {improvement[target]:+.1f}%")

    plot_training_losses(histories, names)
    plot_metric_comparison(results, baseline, "mae", "mae_comparison.png", "MAE (test)")
    plot_metric_comparison(results, baseline, "r2", "r2_comparison.png", "R² (test)")
    print(f"Графики сохранены в {PLOTS_DIR}/")

    summary = {
        "training_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "config": {"seed": SEED, "sequence_length": SEQUENCE_LENGTH, "epochs": EPOCHS,
                   "batch_size": BATCH_SIZE, "train_fraction": TRAIN_FRACTION,
                   "val_fraction": VAL_FRACTION, "max_gap_hours": MAX_GAP_HOURS},
        "baseline_test": baseline,
        "model_results": results,
        "best_models": best,
        "improvement_over_baseline": improvement,
    }
    with open(RESULTS_DIR / "training_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(MODELS_DIR / "model_info.json", "w", encoding="utf-8") as f:
        json.dump({"input_size": len(FEATURES), "sequence_length": SEQUENCE_LENGTH,
                   "features": FEATURES, "best_models": best}, f, ensure_ascii=False, indent=2)

    print(f"\nОбучение завершено за {time.time() - start:.1f}с. Модели: 4.")
    make_automatic_predictions()


def main() -> None:
    for d in (DATA_DIR, RESULTS_DIR, MODELS_DIR, PLOTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    while True:
        print("\n" + "=" * 60)
        print("ПРОГНОЗИРОВАНИЕ ПОГОДЫ — ГЛАВНОЕ МЕНЮ")
        print("=" * 60)
        print("1. Обучить все модели (LSTM и Transformer, влажность и температура)")
        print("2. Интерактивный прогноз (на уже обученных моделях)")
        print("3. Выйти")
        mode = input("Введите номер (1-3): ").strip()
        if mode == "1":
            confirm = input("Обучить 4 модели? (~10 мин на GPU) [да/нет]: ").strip().lower()
            if confirm in ("да", "д", "yes", "y"):
                main_training()
            else:
                print("Обучение отменено.")
        elif mode == "2":
            interactive_predict_mode()
        elif mode == "3":
            print("До свидания!")
            return
        else:
            print("Неверный выбор. Введите 1, 2 или 3.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nПрервано пользователем.")