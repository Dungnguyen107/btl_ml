import pandas as pd
import numpy as np
from pathlib import Path as P

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor, export_text
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import matplotlib.pyplot as plt
import seaborn as sb

# Function
def get_regression_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    return mae, mse, rmse, r2


# 1. Path configuration
base_dir = P(__file__).resolve().parent.parent
data_path = base_dir / "data" / "processed" / "cleaned_data.csv"
output_dir = base_dir / "plots" / "dt_reg"
rules_dir = output_dir / "rules"
importance_dir = output_dir / "importance"
report_path = output_dir / "dt_reg_depth_comparison.csv"

output_dir.mkdir(parents=True, exist_ok=True)
rules_dir.mkdir(parents=True, exist_ok=True)
importance_dir.mkdir(parents=True, exist_ok=True)


# 2. Load processed dataset
df = pd.read_csv(data_path)


# 3. Prepare data for regression
X_reg = df.drop(columns=['productivity_score'])
y_reg = df['productivity_score']


# 4. Holdout technique: Train/Test Split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)


# 5. Train multiple Decision Tree Regressor models with different max_depth
depth_list = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 14, 16, 18]
results = []

for depth in depth_list:
    dt_reg = DecisionTreeRegressor(random_state=42, max_depth=depth)
    dt_reg.fit(X_train, y_train)

    y_pred_train = dt_reg.predict(X_train)
    y_pred_test = dt_reg.predict(X_test)

    train_mae, train_mse, train_rmse, train_r2 = get_regression_metrics(y_train, y_pred_train)
    test_mae, test_mse, test_rmse, test_r2 = get_regression_metrics(y_test, y_pred_test)

    # Save rules to txt
    tree_rules = export_text(dt_reg, feature_names=list(X_reg.columns))
    rule_file = rules_dir / f"dt_reg_rules_depth_{depth}.txt"
    with open(rule_file, "w", encoding="utf-8") as f:
        f.write(f"Decision Tree Regressor Rules - max_depth = {depth}\n")
        f.write(f"Actual depth: {dt_reg.get_depth()}\n")
        f.write(f"Number of leaves: {dt_reg.get_n_leaves()}\n\n")
        f.write(tree_rules)

    # Save feature importance to csv
    importance_df = pd.DataFrame({
        "Feature": X_reg.columns,
        "Importance": dt_reg.feature_importances_
    }).sort_values(by="Importance", ascending=False)

    importance_file = importance_dir / f"dt_reg_feature_importance_depth_{depth}.csv"
    importance_df.to_csv(importance_file, index=False)

    # Save metrics for comparison
    results.append({
        "max_depth": depth,
        "actual_depth": dt_reg.get_depth(),
        "number_of_leaves": dt_reg.get_n_leaves(),

        "train_mae": train_mae,
        "train_mse": train_mse,
        "train_rmse": train_rmse,
        "train_r2": train_r2,

        "test_mae": test_mae,
        "test_mse": test_mse,
        "test_rmse": test_rmse,
        "test_r2": test_r2
    })
    # barplot
    plt.figure(figsize=(12, 7))
    ax = sb.barplot(
        data=importance_df,
        x="Importance",
        y="Feature",
        hue="Feature",
        palette="Blues_r",
        legend=False
    )

    for i, v in enumerate(importance_df["Importance"]):
        ax.text(v + 0.005, i, f"{v:.4f}", va="center", fontsize=10, fontweight="bold")

    plt.title(f"Feature Importance - Decision Tree Regressor (max_depth={depth})")
    plt.xlabel("Importance Score")
    plt.ylabel("Features")
    plt.tight_layout()

    plot_file = importance_dir / f"dt_reg_feature_importance_depth_{depth}.png"
    plt.savefig(plot_file, bbox_inches="tight")
    plt.close()

    print(f"Saved plot for depth {depth}: {plot_file}")

# 6. Save comparison table
results_df = pd.DataFrame(results)
results_df.to_csv(report_path, index=False)

print("DECISION TREE REGRESSOR DEPTH COMPARISON")
print(results_df.to_string(index=False))
print(f"\nComparison file saved to: {report_path}")
print(f"Rules saved in folder: {rules_dir}")
print(f"Feature importance files saved in folder: {importance_dir}")