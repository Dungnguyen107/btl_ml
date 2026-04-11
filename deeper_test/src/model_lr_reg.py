import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path as P

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# 1. Path configuration
base_dir = P(__file__).resolve().parent.parent
data_path = base_dir / "data" / "processed" / "cleaned_data.csv"
output_dir = base_dir / "plots" / "lr_reg"

output_dir.mkdir(parents=True, exist_ok=True)


# 2. Load processed dataset
df = pd.read_csv(data_path)


# 3. Prepare data for regression
X_reg = df.drop(columns=['productivity_score'])
y_reg = df['productivity_score']


# 4. Holdout technique: Train/Test Split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)


# 5. Scale data for Linear Regression
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# 6. Model Linear Regression
lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)

y_pred_train = lr_model.predict(X_train_scaled)
y_pred_test = lr_model.predict(X_test_scaled)


# 7. Metrics
train_mae = mean_absolute_error(y_train, y_pred_train)
train_mse = mean_squared_error(y_train, y_pred_train)
train_rmse = np.sqrt(train_mse)
train_r2 = r2_score(y_train, y_pred_train)

test_mae = mean_absolute_error(y_test, y_pred_test)
test_mse = mean_squared_error(y_test, y_pred_test)
test_rmse = np.sqrt(test_mse)
test_r2 = r2_score(y_test, y_pred_test)

metrics_df = pd.DataFrame({
    'Dataset': ['Train', 'Test'],
    'MAE': [train_mae, test_mae],
    'MSE': [train_mse, test_mse],
    'RMSE': [train_rmse, test_rmse],
    'R2 Score': [train_r2, test_r2]
})

print("LINEAR REGRESSION PERFORMANCE")
print(metrics_df.to_string(index=False))


# 8. Coefficients
coef_df = pd.DataFrame({
    'Feature': X_reg.columns,
    'Coefficient': lr_model.coef_
}).sort_values(by='Coefficient', key=lambda s: s.abs(), ascending=False)

coef_df.to_csv(output_dir / "lr_coefficients.csv", index=False)

print("\nLINEAR REGRESSION COEFFICIENTS")
print(coef_df.to_string(index=False))


# 9. Regression equation
intercept = lr_model.intercept_
coefficients = lr_model.coef_
feature_names = list(X_reg.columns)

equation_terms = [f"({coef:.6f} * {feature})" for coef, feature in zip(coefficients, feature_names)]
equation = " + ".join(equation_terms)

print("\nLINEAR REGRESSION EQUATION (USING STANDARDIZED FEATURES)")
print(f"productivity_score = {intercept:.6f} + {equation}")


# 10. Actual vs Predicted plot
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred_test, alpha=0.4, label='Predicted')
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    'r--',
    lw=2,
    label='Ideal line (y=x)'
)
plt.title("Linear Regression: Actual vs Predicted", fontsize=14)
plt.xlabel("Actual values")
plt.ylabel("Predicted values")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig(output_dir / "lr_actual_vs_predicted.png")
plt.close()