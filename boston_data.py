from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
TARGET = "MEDV"
FEATURE_COUNT = 5


def load_data():
    return pd.read_csv(ROOT / "data" / "boston.csv").apply(pd.to_numeric)


def fill_medians(data):
    return data.fillna(data.median())


def price_correlations(data):
    return data.corr()[TARGET].drop(TARGET).sort_values(key=abs, ascending=False)


def outlier_bounds(prices):
    q1, q3 = prices.quantile([0.25, 0.75])
    step = 1.5 * (q3 - q1)
    return q1, q3, q1 - step, q3 + step


if __name__ == "__main__":
    data = load_data()
    print("Размер таблицы:", data.shape)
    print("\nТипы данных")
    print(data.dtypes.to_string())
    print("\nПропуски до заполнения")
    print(data.isna().sum().to_string())
    remaining = fill_medians(data).isna().sum().sum()
    print("\nПропусков после заполнения:", remaining)
