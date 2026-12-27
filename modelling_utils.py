"""Shared functions for the Barro Alto notebooks."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, RepeatedKFold
from sklearn.multioutput import MultiOutputRegressor
from sklearn.svm import SVR

TARGETS = ["NI", "FE", "MGO", "AL2O3"]
NAMES = ["Ni", "Fe", "MgO", "Al2O3"]


def select_top_layer(df):
    """Keep samples from the top 0.5 m with complete measurements."""
    return df[df["Depth (m)"] == 0.5].dropna(subset=TARGETS)


def get_spectra(df):
    """Return the wavelength columns, which have numeric names."""
    def is_wavelength(name):
        try:
            return float(name) >= 350
        except ValueError:
            return False

    X = df[[column for column in df.columns if is_wavelength(column)]]
    return X.set_axis(X.columns.astype(str), axis=1)


def get_model(name):
    """Return an estimator and the hyperparameters to test."""
    if name == "PLSR":
        return PLSRegression(), {"n_components": list(range(1, 11))}
    if name == "SVR":
        return SVR(), {
            "C": [0.1, 1, 10, 100],
            "gamma": [0.01, 0.1, 1, "scale", "auto"],
            "epsilon": [0.1, 0.2, 0.3],
        }
    if name == "RF":
        return RandomForestRegressor(random_state=42), {
            "n_estimators": [10, 50, 100, 150],
            "max_depth": [None, 5, 10, 20],
        }
    if name == "XGBoost":
        from xgboost import XGBRegressor

        return XGBRegressor(), {
            "learning_rate": [0.1, 0.3, 0.5],
            "max_depth": [3, 6, 8],
            "n_estimators": [50, 100, 200],
        }
    raise ValueError(f"Unknown model: {name}")


def tune_model(name, X_train, y_train):
    """Tune one model per target with repeated 10-fold cross-validation."""
    estimator, grid = get_model(name)
    grid = {f"estimator__{key}": values for key, values in grid.items()}
    cv = RepeatedKFold(n_splits=10, n_repeats=10, random_state=42)
    search = GridSearchCV(MultiOutputRegressor(estimator), grid, cv=cv, n_jobs=-1, verbose=1)
    return search.fit(X_train, y_train)


def plot_predictions(measured, predicted, title):
    """Print the errors and plot measured against predicted values."""
    r2 = [r2_score(measured[:, i], predicted[:, i]) for i in range(len(NAMES))]
    rmse = [root_mean_squared_error(measured[:, i], predicted[:, i]) for i in range(len(NAMES))]
    print(pd.DataFrame({"Variable": NAMES, "R2": r2, "RMSE": rmse}))

    fig, axes = plt.subplots(2, 2, figsize=(8, 6))
    for i, ax in enumerate(axes.flatten()):
        x, y = measured[:, i], predicted[:, i]
        limits = [min(x.min(), y.min()), max(x.max(), y.max())]
        ax.scatter(x, y)
        ax.plot(x, np.poly1d(np.polyfit(x, y, 1))(x), "r")
        ax.plot(limits, limits, "g--")
        ax.text(0.95, 0.05, f"R2= {r2[i]:.2f}\nRMSE = {rmse[i]:.2f}",
                transform=ax.transAxes, ha="right", va="bottom")
        ax.set_title(f"{title}_{NAMES[i]}")
        ax.set_xlabel("Actual Value")
        ax.set_ylabel("Predicted Value")
    plt.tight_layout()
    plt.show()
