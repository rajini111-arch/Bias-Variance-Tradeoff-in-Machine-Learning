# Bias-Variance Tradeoff in Machine Learning

## Project question
Explain the concept of bias-variance tradeoff in machine learning. Provide an example.

## Project approach
This project uses polynomial regression on a noisy nonlinear function to experimentally demonstrate:

- Underfitting and high bias
- Good model complexity
- Overfitting and high variance
- Training vs testing error
- 5-fold cross-validation
- Empirical bias^2 and variance estimation
- Effect of Ridge regularization on a high-degree polynomial model

## How to run

### 1. Create/activate a Python environment (recommended)

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the project

```bash
python bias_variance_project.py
```

## Generated outputs

The program creates an `outputs/` directory containing:

- `train_test_results.csv`
- `cross_validation_results.csv`
- `bias_variance_results.csv`
- `ridge_regularization_results.csv`
- `project_summary.csv`
- `01_train_vs_test_error.png`
- `02_cross_validation_error.png`
- `03_bias_variance_tradeoff.png`
- `04_model_degree_1.png`
- `04_model_degree_3.png`
- `04_model_degree_5.png`
- `04_model_degree_10.png`
- `04_model_degree_15.png`
- `05_error_components.png`
- `06_ridge_regularization.png`

## Important
The numerical results are generated when the program is executed. Do not manually invent results in the report. Use the CSV files and figures produced by your own run.

## Main idea

As polynomial complexity increases:

- Bias generally decreases.
- Variance generally increases.
- Training error tends to decrease.
- Test error may first decrease and later increase.
- The point where generalization error is low represents a useful model-complexity region.

The project also demonstrates that regularization can control the complexity of a high-degree model.
