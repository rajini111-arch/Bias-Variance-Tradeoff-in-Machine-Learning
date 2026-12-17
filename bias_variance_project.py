"""
Bias-Variance Tradeoff in Machine Learning
Advanced Experimental Analysis using Polynomial Regression

Project question:
"Explain the concept of bias-variance tradeoff in machine learning. Provide an example."

This program:
1. Generates a noisy nonlinear regression dataset.
2. Compares polynomial models of different complexity.
3. Measures train/test MSE and cross-validation MSE.
4. Empirically estimates bias^2 and variance using repeated training samples.
5. Creates plots for underfitting, good fit, and overfitting.
6. Saves results as CSV files and PNG figures.

Author: Rajini C
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error

warnings.filterwarnings("ignore")

# -----------------------------
# Configuration
# -----------------------------
RANDOM_STATE = 42
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

DEGREES = list(range(1, 16))
N_SAMPLES = 80
NOISE_STD = 0.20

# Degrees used for detailed visualization
VISUAL_DEGREES = [1, 3, 5, 10, 15]

# Repeated datasets used for empirical bias-variance estimation
N_REPETITIONS = 100

# -----------------------------
# 1. True data-generating process
# -----------------------------
def true_function(x):
    """Underlying function that the ML model is trying to learn."""
    return np.sin(x)


def generate_dataset(seed, n_samples=N_SAMPLES):
    """
    Generate noisy observations from y = sin(x) + Gaussian noise.
    The hidden true function remains sin(x).
    """
    rng = np.random.default_rng(seed)

    x = np.sort(rng.uniform(0, 10, n_samples))
    y_true = true_function(x)
    y = y_true + rng.normal(0, NOISE_STD, n_samples)

    return x.reshape(-1, 1), y


def build_polynomial_model(degree):
    """Create polynomial regression model of a chosen degree."""
    return Pipeline(
        [
            ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
            ("linear", LinearRegression()),
        ]
    )


# -----------------------------
# 2. One train/test experiment
# -----------------------------
def train_test_experiment():
    """Compare models using one fixed train/test split."""

    X, y = generate_dataset(RANDOM_STATE)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=RANDOM_STATE,
    )

    rows = []

    # Use the same split for every degree
    for degree in DEGREES:
        model = build_polynomial_model(degree)
        model.fit(X_train, y_train)

        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)

        train_mse = mean_squared_error(y_train, train_pred)
        test_mse = mean_squared_error(y_test, test_pred)

        rows.append(
            {
                "degree": degree,
                "train_mse": train_mse,
                "test_mse": test_mse,
            }
        )

    results = pd.DataFrame(rows)
    results.to_csv(OUTPUT_DIR / "train_test_results.csv", index=False)

    return X_train, X_test, y_train, y_test, results


# -----------------------------
# 3. Cross-validation experiment
# -----------------------------
def cross_validation_experiment(X, y):
    """
    Estimate generalization performance using 5-fold cross-validation.
    Lower CV MSE means better average predictive performance.
    """

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    rows = []

    for degree in DEGREES:
        model = build_polynomial_model(degree)

        scores = cross_val_score(
            model,
            X,
            y,
            cv=cv,
            scoring="neg_mean_squared_error",
        )

        cv_mse = -scores

        rows.append(
            {
                "degree": degree,
                "cv_mse_mean": cv_mse.mean(),
                "cv_mse_std": cv_mse.std(),
            }
        )

    results = pd.DataFrame(rows)
    results.to_csv(OUTPUT_DIR / "cross_validation_results.csv", index=False)

    return results


# -----------------------------
# 4. Empirical bias-variance decomposition
# -----------------------------
def empirical_bias_variance():
    """
    Estimate bias^2 and variance empirically.

    We repeatedly generate independent training sets.
    Each model predicts the same dense test grid.

    For each x:
        Bias^2 = (average prediction - true function)^2
        Variance = average[(prediction - average prediction)^2]

    Expected test MSE is approximately:
        Bias^2 + Variance + irreducible noise
    """

    rng = np.random.default_rng(RANDOM_STATE)

    X_grid = np.linspace(0, 10, 200).reshape(-1, 1)
    y_true = true_function(X_grid.ravel())

    rows = []

    for degree in DEGREES:
        all_predictions = []

        for _ in range(N_REPETITIONS):
            # Different training sample each repetition
            seed = int(rng.integers(0, 1_000_000_000))
            X_train, y_train = generate_dataset(seed)

            model = build_polynomial_model(degree)
            model.fit(X_train, y_train)

            predictions = model.predict(X_grid)
            all_predictions.append(predictions)

        predictions = np.asarray(all_predictions)

        mean_prediction = predictions.mean(axis=0)

        bias_squared = np.mean(
            (mean_prediction - y_true) ** 2
        )

        variance = np.mean(
            (predictions - mean_prediction) ** 2
        )

        total_estimated_error = (
            bias_squared + variance + NOISE_STD**2
        )

        rows.append(
            {
                "degree": degree,
                "bias_squared": bias_squared,
                "variance": variance,
                "noise_variance": NOISE_STD**2,
                "estimated_total_error": total_estimated_error,
            }
        )

    results = pd.DataFrame(rows)
    results.to_csv(
        OUTPUT_DIR / "bias_variance_results.csv",
        index=False,
    )

    return results


# -----------------------------
# 5. Visualization
# -----------------------------
def plot_train_test_error(results):
    plt.figure(figsize=(10, 6))

    plt.plot(
        results["degree"],
        results["train_mse"],
        marker="o",
        label="Training MSE",
    )

    plt.plot(
        results["degree"],
        results["test_mse"],
        marker="o",
        label="Testing MSE",
    )

    best_degree = results.loc[
        results["test_mse"].idxmin(), "degree"
    ]

    plt.axvline(
        best_degree,
        linestyle="--",
        label=f"Lowest test MSE: degree {best_degree}",
    )

    plt.xlabel("Polynomial Degree")
    plt.ylabel("Mean Squared Error")
    plt.title("Training vs Testing Error")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "01_train_vs_test_error.png",
        dpi=300,
    )
    plt.close()


def plot_cross_validation(cv_results):
    plt.figure(figsize=(10, 6))

    plt.errorbar(
        cv_results["degree"],
        cv_results["cv_mse_mean"],
        yerr=cv_results["cv_mse_std"],
        marker="o",
        capsize=4,
        label="5-Fold CV MSE",
    )

    best_degree = cv_results.loc[
        cv_results["cv_mse_mean"].idxmin(), "degree"
    ]

    plt.axvline(
        best_degree,
        linestyle="--",
        label=f"Lowest CV MSE: degree {best_degree}",
    )

    plt.xlabel("Polynomial Degree")
    plt.ylabel("Cross-Validation MSE")
    plt.title("Model Complexity vs Cross-Validation Error")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "02_cross_validation_error.png",
        dpi=300,
    )
    plt.close()


def plot_bias_variance(bv_results):
    plt.figure(figsize=(10, 6))

    plt.plot(
        bv_results["degree"],
        bv_results["bias_squared"],
        marker="o",
        label="Bias²",
    )

    plt.plot(
        bv_results["degree"],
        bv_results["variance"],
        marker="o",
        label="Variance",
    )

    plt.plot(
        bv_results["degree"],
        bv_results["estimated_total_error"],
        marker="o",
        label="Bias² + Variance + Noise",
    )

    plt.xlabel("Polynomial Degree")
    plt.ylabel("Error / Variability")
    plt.title("Empirical Bias-Variance Tradeoff")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "03_bias_variance_tradeoff.png",
        dpi=300,
    )
    plt.close()


def plot_model_fits(X_train, y_train):
    """
    Show representative models:
    degree 1  -> underfitting tendency
    degree 5  -> flexible fit
    degree 15 -> overfitting tendency
    """

    x_grid = np.linspace(0, 10, 500).reshape(-1, 1)
    y_true = true_function(x_grid.ravel())

    for degree in VISUAL_DEGREES:
        model = build_polynomial_model(degree)
        model.fit(X_train, y_train)

        y_pred = model.predict(x_grid)

        plt.figure(figsize=(10, 6))

        plt.scatter(
            X_train,
            y_train,
            label="Training data",
            alpha=0.7,
        )

        plt.plot(
            x_grid,
            y_true,
            linestyle="--",
            label="True function",
        )

        plt.plot(
            x_grid,
            y_pred,
            linewidth=2,
            label=f"Polynomial degree {degree}",
        )

        plt.xlabel("X")
        plt.ylabel("Y")
        plt.title(f"Polynomial Regression — Degree {degree}")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / f"04_model_degree_{degree}.png",
            dpi=300,
        )
        plt.close()


def plot_error_components(bv_results):
    plt.figure(figsize=(10, 6))

    plt.stackplot(
        bv_results["degree"],
        bv_results["bias_squared"],
        bv_results["variance"],
        np.full(len(bv_results), NOISE_STD**2),
        labels=["Bias²", "Variance", "Irreducible Noise"],
        alpha=0.7,
    )

    plt.xlabel("Polynomial Degree")
    plt.ylabel("Error Components")
    plt.title("Bias² + Variance + Irreducible Noise")
    plt.legend(loc="upper left")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "05_error_components.png",
        dpi=300,
    )
    plt.close()


# -----------------------------
# 6. Optional regularization study
# -----------------------------
def ridge_regularization_experiment(X, y):
    """
    Demonstrate that regularization can reduce variance
    for a high-degree polynomial model.

    Degree 15 is intentionally flexible.
    Ridge controls its coefficient magnitudes.
    """

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=RANDOM_STATE,
    )

    alphas = [0, 0.001, 0.01, 0.1, 1, 10, 100]

    rows = []

    for alpha in alphas:

        if alpha == 0:
            model = build_polynomial_model(15)
        else:
            model = Pipeline(
                [
                    (
                        "poly",
                        PolynomialFeatures(
                            degree=15,
                            include_bias=False,
                        ),
                    ),
                    (
                        "ridge",
                        Ridge(alpha=alpha),
                    ),
                ]
            )

        model.fit(X_train, y_train)

        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)

        rows.append(
            {
                "alpha": alpha,
                "train_mse": mean_squared_error(
                    y_train, train_pred
                ),
                "test_mse": mean_squared_error(
                    y_test, test_pred
                ),
            }
        )

    results = pd.DataFrame(rows)

    results.to_csv(
        OUTPUT_DIR / "ridge_regularization_results.csv",
        index=False,
    )

    return results


def plot_ridge_results(results):
    plt.figure(figsize=(10, 6))

    plt.semilogx(
        results["alpha"].replace(0, 1e-6),
        results["train_mse"],
        marker="o",
        label="Training MSE",
    )

    plt.semilogx(
        results["alpha"].replace(0, 1e-6),
        results["test_mse"],
        marker="o",
        label="Testing MSE",
    )

    plt.xlabel("Ridge Alpha (log scale)")
    plt.ylabel("Mean Squared Error")
    plt.title("Regularization on a High-Complexity Model")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "06_ridge_regularization.png",
        dpi=300,
    )
    plt.close()


# -----------------------------
# 7. Main program
# -----------------------------
def main():
    print("=" * 70)
    print("BIAS-VARIANCE TRADEOFF: ADVANCED EXPERIMENT")
    print("=" * 70)

    # One fixed experiment
    X_train, X_test, y_train, y_test, train_test = (
        train_test_experiment()
    )

    print("\nTRAIN / TEST RESULTS")
    print(train_test.round(5).to_string(index=False))

    # Cross-validation
    X_all, y_all = generate_dataset(RANDOM_STATE)

    cv_results = cross_validation_experiment(
        X_all, y_all
    )

    print("\n5-FOLD CROSS-VALIDATION RESULTS")
    print(cv_results.round(5).to_string(index=False))

    # Empirical bias-variance
    bv_results = empirical_bias_variance()

    print("\nEMPIRICAL BIAS-VARIANCE RESULTS")
    print(bv_results.round(5).to_string(index=False))

    # Regularization
    ridge_results = ridge_regularization_experiment(
        X_all, y_all
    )

    print("\nRIDGE REGULARIZATION RESULTS")
    print(ridge_results.round(5).to_string(index=False))

    # Generate figures
    plot_train_test_error(train_test)
    plot_cross_validation(cv_results)
    plot_bias_variance(bv_results)
    plot_model_fits(X_train, y_train)
    plot_error_components(bv_results)
    plot_ridge_results(ridge_results)

    # Final summary
    best_test_degree = int(
        train_test.loc[
            train_test["test_mse"].idxmin(),
            "degree",
        ]
    )

    best_cv_degree = int(
        cv_results.loc[
            cv_results["cv_mse_mean"].idxmin(),
            "degree",
        ]
    )

    lowest_bias_degree = int(
        bv_results.loc[
            bv_results["bias_squared"].idxmin(),
            "degree",
        ]
    )

    lowest_variance_degree = int(
        bv_results.loc[
            bv_results["variance"].idxmin(),
            "degree",
        ]
    )

    summary = pd.DataFrame(
        {
            "metric": [
                "Lowest test MSE degree",
                "Lowest CV MSE degree",
                "Lowest empirical bias² degree",
                "Lowest empirical variance degree",
            ],
            "value": [
                best_test_degree,
                best_cv_degree,
                lowest_bias_degree,
                lowest_variance_degree,
            ],
        }
    )

    summary.to_csv(
        OUTPUT_DIR / "project_summary.csv",
        index=False,
    )

    print("\nPROJECT SUMMARY")
    print(summary.to_string(index=False))

    print("\nAll results and figures have been saved to:")
    print(OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
