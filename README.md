# claudedemo

## Linear Regression Simulation Demo

A Python demonstration of linear regression with synthetic data and comprehensive visualizations.

### Features

- Generates synthetic data with a known linear relationship
- Fits a linear regression model using scikit-learn
- Displays model parameters and performance metrics
- Creates 4 informative plots:
  - Scatter plot with regression line
  - Residual plot
  - Predicted vs Actual values
  - Distribution of residuals

### Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

### Usage

Run the simulation:

```bash
python linear_regression_demo.py
```

This will:
1. Generate 100 synthetic data points following y = 2.5x + 1.5 + noise
2. Fit a linear regression model
3. Display model statistics in the console
4. Show visualizations and save them as `linear_regression_results.png`

### Output

The script outputs:
- True vs estimated parameters (slope and intercept)
- Model performance metrics (R², RMSE, MSE)
- A 4-panel visualization showing regression results