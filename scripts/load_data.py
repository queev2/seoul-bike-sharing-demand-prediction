from pathlib import Path
import pandas as pd 

pd.set_option("display.max_rows", 100, "display.max_columns", 100)

BASE_DIR = Path(__file__).resolve().parent.parent
csv_path = BASE_DIR / "data" / "raw" / "SeoulBikeData.csv"

df = pd.read_csv(csv_path, encoding="unicode_escape", parse_dates=[0])
print(df.head(5))