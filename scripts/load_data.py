"""Aufruf aus dem Projektordner: python scripts/load_data.py"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bike_ood.data import FEATURES, TARGET, Preprocessor, prepare_data  # noqa: E402


def main() -> None:
  df = prepare_data(ROOT / "data" / "raw" / "SeoulBikeData.csv")
  print(f"Zeilen: {len(df)}")
  print(f"Zeitraum: {df['date'].min():%d.%m.%Y} bis {df['date'].max():%d.%m.%Y}")
  print(f"Features ({len(FEATURES)}): {', '.join(FEATURES)}")
  print(f"Zielvariable: {TARGET}")
  print("\nStunden je Saison:")
  print(df["season"].value_counts().to_string())
  print(f"\nFehlende Werte: {int(df.isna().sum().sum())}")

  # Funktionstest: im echten Experiment fit() nur auf den Trainingsdaten
  prep = Preprocessor().fit(df)
  restored = prep.inverse_y(prep.transform_y(df))
  print(f"X-Form: {prep.transform_x(df).shape}")
  print(f"Max. Fehler der Rücktransformation: {abs(restored - df[TARGET]).max():.4f}")


if __name__ == "__main__":
  main()
