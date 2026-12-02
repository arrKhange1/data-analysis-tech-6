import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from boston_data import FEATURE_COUNT, RESULTS, TARGET
from boston_data import fill_medians, load_data, outlier_bounds, price_correlations


def split_data(data):
    return train_test_split(data, test_size=0.25, random_state=42)


def train_and_measure(model, train, test, features, name, scores):
    model.fit(train[features], train[TARGET])
    for label, sample in (("train", train), ("test", test)):
        actual = sample[TARGET]
        predicted = model.predict(sample[features])
        scores.append({
            "Модель": name, "Выборка": label, "Строки": len(sample),
            "R2": r2_score(actual, predicted),
            "RMSE": root_mean_squared_error(actual, predicted),
        })
        pd.DataFrame({
            "MEDV": actual, "Прогноз MEDV": predicted,
        }).to_csv(RESULTS / f"{name}_{label}.csv", index_label="Индекс")


def main():
    RESULTS.mkdir(exist_ok=True)
    data = load_data().dropna(subset=[TARGET])
    train, test = split_data(data)

    # При выборе признаков учитываем корреляции только на обучающей выборке.
    ranked = price_correlations(fill_medians(train))
    features = ranked.head(FEATURE_COUNT).index.tolist()
    print("Факторные признаки:", ", ".join(features))
    scores = []
    baseline = make_pipeline(
        SimpleImputer(strategy="median"), LinearRegression(),
    )
    train_and_measure(baseline, train, test, features, "linear_full", scores)

    # Для сравнения моделей после удаления выбросов используем один разрез.
    _, _, lower, upper = outlier_bounds(data[TARGET])
    filtered = data.loc[data[TARGET].between(lower, upper)]
    train, test = split_data(filtered)
    linear = make_pipeline(SimpleImputer(strategy="median"), LinearRegression())
    ridge = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1),
    )
    cubic = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        PolynomialFeatures(degree=3, include_bias=False), LinearRegression(),
    )
    models = [
        ("linear_clean", linear), ("ridge_clean", ridge), ("cubic_clean", cubic),
    ]
    for name, model in models:
        train_and_measure(model, train, test, features, name, scores)

    metrics = pd.DataFrame(scores)
    metrics.to_csv(RESULTS / "metrics.csv", index=False)
    print(metrics.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
