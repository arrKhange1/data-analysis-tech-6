import seaborn as sns
from matplotlib.figure import Figure

from boston_data import FEATURE_COUNT, RESULTS, TARGET
from boston_data import fill_medians, load_data, outlier_bounds
from boston_data import price_correlations


def draw_heatmap(corr):
    figure = Figure(figsize=(7.6, 6.4), layout="constrained")
    axis = figure.subplots()
    sns.heatmap(
        corr, cmap="vlag", vmin=-1, vmax=1, square=True, annot=True, fmt=".2f",
        annot_kws={"size": 7}, cbar_kws={"shrink": 0.78}, ax=axis,
    )
    axis.tick_params(axis="x", labelrotation=45)
    axis.tick_params(axis="y", labelrotation=0)
    figure.savefig(RESULTS / "correlation.png", dpi=190)


def draw_scatterplots(data, features):
    figure = Figure(figsize=(8.2, 5.4), layout="constrained")
    axes = figure.subplots(2, 3, sharey=True).ravel()
    for axis, name in zip(axes, features):
        sns.scatterplot(
            data=data, x=name, y=TARGET, s=13, alpha=0.65, linewidth=0,
            color="#285f93", ax=axis,
        )
        axis.set_ylabel("MEDV, тыс. долл.")
        axis.grid(alpha=0.22)
    for axis in axes[len(features):]:
        axis.set_visible(False)
    figure.savefig(RESULTS / "features.png", dpi=190)


def draw_boxplot(prices):
    q1, q3, lower, upper = outlier_bounds(prices)
    unusual = prices.loc[~prices.between(lower, upper)]
    figure = Figure(figsize=(8, 2.55), layout="constrained")
    axis = figure.subplots()
    axis.boxplot(prices, orientation="horizontal", widths=0.38)
    axis.set(xlabel="MEDV, тыс. долл.", yticks=[])
    axis.grid(axis="x", alpha=0.22)
    figure.savefig(RESULTS / "price_boxplot.png", dpi=190)
    print(f"Квартили: {q1:.3f} и {q3:.3f}")
    print(f"Границы выбросов: {lower:.4f} и {upper:.4f}")
    print(f"Число выбросов: {len(unusual)}")
    print(unusual.value_counts().sort_index().to_string())


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    data = fill_medians(load_data())
    correlation = data.corr()
    correlation.to_csv(RESULTS / "correlation.csv")
    ranking = price_correlations(data)
    features = ranking.head(FEATURE_COUNT)
    print("Признаки с наибольшей корреляцией с MEDV")
    print(features.round(4).to_string())
    draw_heatmap(correlation)
    draw_scatterplots(data, features.index)
    draw_boxplot(data[TARGET])
