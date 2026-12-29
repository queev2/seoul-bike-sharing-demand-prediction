from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "rented_bike_count"

FEATURES = [
  "temperature",
  "humidity",
  "wind_speed",
  "visibility",
  "dew_point",
  "solar_radiation",
  "rainfall",
  "snowfall",
  "holiday",
  "hour_sin",
  "hour_cos",
  "weekday_sin",
  "weekday_cos",
]

META = ["date", "hour", "weekday", "month", "season"]

_COLUMN_PREFIXES = {
  "date": "date",
  "rented bike count": TARGET,
  "hour": "hour",
  "temperature": "temperature",
  "humidity": "humidity",
  "wind speed": "wind_speed",
  "visibility": "visibility",
  "dew point": "dew_point",
  "solar radiation": "solar_radiation",
  "rainfall": "rainfall",
  "snowfall": "snowfall",
  "seasons": "season",
  "holiday": "holiday",
  "functioning day": "functioning_day",
}


def load_raw(path: Path) -> pd.DataFrame:
  try:
    df = pd.read_csv(path, encoding="utf-8")
  except UnicodeDecodeError:
    df = pd.read_csv(path, encoding="latin-1")

  rename = {}
  for column in df.columns:
    for prefix, new_name in _COLUMN_PREFIXES.items():
      if column.strip().lower().startswith(prefix):
        rename[column] = new_name
  df = df.rename(columns=rename)

  missing = set(_COLUMN_PREFIXES.values()) - set(df.columns)
  if missing:
    raise ValueError(f"Fehlende Spalten: {sorted(missing)}")
  return df


def filter_functioning_days(df: pd.DataFrame) -> pd.DataFrame:
  keep = df["functioning_day"].str.strip().str.lower() == "yes"
  return df.loc[keep].drop(columns="functioning_day").reset_index(drop=True)


def _add_cyclic(df: pd.DataFrame, column: str, period: int) -> None:
  angle = 2 * np.pi * df[column] / period
  df[f"{column}_sin"] = np.sin(angle)
  df[f"{column}_cos"] = np.cos(angle)


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
  df = df.copy()
  df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y")
  df["weekday"] = df["date"].dt.dayofweek  # 0 = Montag
  df["month"] = df["date"].dt.month
  _add_cyclic(df, "hour", 24)
  _add_cyclic(df, "weekday", 7)
  df["holiday"] = (df["holiday"].str.strip().str.lower() == "holiday").astype(int)
  return df


def prepare_data(path: Path) -> pd.DataFrame:
  df = load_raw(path)
  df = filter_functioning_days(df)
  df = add_time_features(df)
  return df[META + FEATURES + [TARGET]]


CONTINUOUS = [
  "temperature",
  "humidity",
  "wind_speed",
  "visibility",
  "dew_point",
  "solar_radiation",
  "rainfall",
  "snowfall",
]


class Preprocessor:
  def __init__(self, features: list[str] = FEATURES):
    self.features = list(features)
    self.scaled = [f for f in self.features if f in CONTINUOUS]

  def fit(self, train: pd.DataFrame) -> "Preprocessor":
    self.x_mean = train[self.scaled].mean()
    self.x_std = train[self.scaled].std(ddof=0).replace(0, 1)
    y = np.log1p(train[TARGET].to_numpy(dtype=float))
    self.y_mean = y.mean()
    self.y_std = y.std() or 1.0
    return self

  def transform_x(self, df: pd.DataFrame) -> np.ndarray:
    x = df[self.features].astype(float)
    x[self.scaled] = (x[self.scaled] - self.x_mean) / self.x_std
    return x.to_numpy(dtype=np.float32)

  def transform_y(self, df: pd.DataFrame) -> np.ndarray:
    y = np.log1p(df[TARGET].to_numpy(dtype=float))
    return ((y - self.y_mean) / self.y_std).astype(np.float32)

  def inverse_y(self, y_scaled: np.ndarray) -> np.ndarray:
    y = np.asarray(y_scaled, dtype=float) * self.y_std + self.y_mean
    return np.clip(np.expm1(y), 0, None)