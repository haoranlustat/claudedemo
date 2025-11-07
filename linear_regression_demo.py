"""
Linear Regression Simulation Demo
This script demonstrates linear regression with synthetic data and visualizations.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# Set random seed for reproducibility
np.random.seed(42)

# Generate synthetic data
n_samples = 100
X = np.linspace(0, 10, n_samples)
# True relationship: y = 2.5x + 1.5 + noise
true_slope = 2.5
true_intercept = 1.5
noise = np.random.normal(0, 2, n_samples)
y = true_slope * X + true_intercept + noise

# Reshape X for sklearn
X_reshaped = X.reshape(-1, 1)

# Fit linear regression model
model = LinearRegression()
model.fit(X_reshaped, y)

# Make predictions
y_pred = model.predict(X_reshaped)

# Calculate metrics
r2 = r2_score(y, y_pred)
mse = mean_squared_error(y, y_pred)
rmse = np.sqrt(mse)

# Calculate residuals
residuals = y - y_pred

# Print model parameters
print("=" * 60)
print("LINEAR REGRESSION SIMULATION RESULTS")
print("=" * 60)
print(f"\nTrue Parameters:")
print(f"  Slope (β₁): {true_slope}")
print(f"  Intercept (β₀): {true_intercept}")
print(f"\nEstimated Parameters:")
print(f"  Slope (β₁): {model.coef_[0]:.4f}")
print(f"  Intercept (β₀): {model.intercept_:.4f}")
print(f"\nModel Performance:")
print(f"  R² Score: {r2:.4f}")
print(f"  RMSE: {rmse:.4f}")
print(f"  MSE: {mse:.4f}")
print("=" * 60)

# Create visualizations
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Linear Regression Simulation Demo', fontsize=16, fontweight='bold')

# Plot 1: Scatter plot with regression line
axes[0, 0].scatter(X, y, alpha=0.6, color='blue', label='Data points')
axes[0, 0].plot(X, y_pred, color='red', linewidth=2, label='Fitted line')
axes[0, 0].plot(X, true_slope * X + true_intercept, color='green',
                linewidth=2, linestyle='--', label='True line')
axes[0, 0].set_xlabel('X', fontsize=11)
axes[0, 0].set_ylabel('y', fontsize=11)
axes[0, 0].set_title('Data with Regression Line', fontsize=12, fontweight='bold')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Plot 2: Residual plot
axes[0, 1].scatter(y_pred, residuals, alpha=0.6, color='purple')
axes[0, 1].axhline(y=0, color='red', linestyle='--', linewidth=2)
axes[0, 1].set_xlabel('Predicted Values', fontsize=11)
axes[0, 1].set_ylabel('Residuals', fontsize=11)
axes[0, 1].set_title('Residual Plot', fontsize=12, fontweight='bold')
axes[0, 1].grid(True, alpha=0.3)

# Plot 3: Predicted vs Actual
axes[1, 0].scatter(y, y_pred, alpha=0.6, color='orange')
# Perfect prediction line
min_val = min(y.min(), y_pred.min())
max_val = max(y.max(), y_pred.max())
axes[1, 0].plot([min_val, max_val], [min_val, max_val],
                'r--', linewidth=2, label='Perfect prediction')
axes[1, 0].set_xlabel('Actual Values', fontsize=11)
axes[1, 0].set_ylabel('Predicted Values', fontsize=11)
axes[1, 0].set_title(f'Predicted vs Actual (R² = {r2:.4f})',
                     fontsize=12, fontweight='bold')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# Plot 4: Distribution of residuals
axes[1, 1].hist(residuals, bins=20, color='teal', alpha=0.7, edgecolor='black')
axes[1, 1].axvline(x=0, color='red', linestyle='--', linewidth=2)
axes[1, 1].set_xlabel('Residuals', fontsize=11)
axes[1, 1].set_ylabel('Frequency', fontsize=11)
axes[1, 1].set_title('Distribution of Residuals', fontsize=12, fontweight='bold')
axes[1, 1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('/home/user/claudedemo/linear_regression_results.png', dpi=300, bbox_inches='tight')
print("\nPlot saved as 'linear_regression_results.png'")
plt.show()
