# ========== PHASE 0: CHECK CONFIG MODEL =========
'''
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sb
from pathlib import Path as P

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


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
output_dir = base_dir / "plots" / "rf_reg"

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


# 5. Model Random Forest Regressor
rf_reg = RandomForestRegressor(n_estimators=100, random_state=42)
rf_reg.fit(X_train, y_train)

y_pred_train = rf_reg.predict(X_train)
y_pred_test = rf_reg.predict(X_test)


# 6. Metrics
train_mae, train_mse, train_rmse, train_r2 = get_regression_metrics(y_train, y_pred_train)
test_mae, test_mse, test_rmse, test_r2 = get_regression_metrics(y_test, y_pred_test)

metrics_df = pd.DataFrame({
    'Dataset': ['Train', 'Test'],
    'MAE': [train_mae, test_mae],
    'MSE': [train_mse, test_mse],
    'RMSE': [train_rmse, test_rmse],
    'R2 Score': [train_r2, test_r2]
})

print("RANDOM FOREST REGRESSOR PERFORMANCE")
print(metrics_df.to_string(index=False))


# 7. Tree depth and leaf statistics
depths = [tree.get_depth() for tree in rf_reg.estimators_]
leaves = [tree.get_n_leaves() for tree in rf_reg.estimators_]

depth_stats_df = pd.DataFrame({
    'Tree Index': list(range(1, len(depths) + 1)),
    'Depth': depths,
    'Leaves': leaves
})

print("\nDEPTH AND LEAF COUNT OF ALL TREES")
print(depth_stats_df.to_string(index=False))

print("\nSUMMARY OF TREE DEPTHS")
print(f"Minimum depth: {min(depths)}")
print(f"Maximum depth: {max(depths)}")
print(f"Average depth: {np.mean(depths):.2f}")

print("\nSUMMARY OF LEAF COUNTS")
print(f"Minimum leaves: {min(leaves)}")
print(f"Maximum leaves: {max(leaves)}")
print(f"Average leaves: {np.mean(leaves):.2f}")

depth_stats_df.to_csv(output_dir / "rf_reg_tree_depth_leaf_stats.csv", index=False)


# 8. Actual vs Predicted plot
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred_test, alpha=0.4, color='purple', label='Predicted')
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    'r--',
    lw=2,
    label='Ideal line (y=x)'
)
plt.title("Random Forest Regressor: Actual vs Predicted", fontsize=14)
plt.xlabel("Actual values")
plt.ylabel("Predicted values")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig(output_dir / "rf_reg_actual_vs_predicted.png")
plt.close()


# 9. Feature importance
features = X_reg.columns
importances = rf_reg.feature_importances_

indices = np.argsort(importances)[::-1]
sorted_features = [features[i] for i in indices]
sorted_importances = importances[indices]

importance_df = pd.DataFrame({
    'Feature': sorted_features,
    'Importance': sorted_importances
})

importance_df.to_csv(output_dir / "rf_reg_feature_importance.csv", index=False)

plt.figure(figsize=(12, 7))
ax = sb.barplot(
    x=sorted_importances,
    y=sorted_features,
    hue=sorted_features,
    palette='Greens_r',
    legend=False
)

for i, v in enumerate(sorted_importances):
    ax.text(v + 0.005, i, f'{v:.4f}', va='center', fontsize=10, fontweight='bold')

plt.title("Top Factors Influencing Productivity Score (Random Forest)", fontsize=14)
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.xlim(0, max(sorted_importances) + 0.05)
plt.tight_layout()
plt.savefig(output_dir / "rf_reg_feature_importance.png")
plt.close() 
'''


# ========== PHASE 1: OPTIMIZE MAX DEPTH =========
'''
import pandas as pd
import numpy as np
from pathlib import Path as P

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def get_regression_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    return mae, mse, rmse, r2


# 1. Path configuration
base_dir = P(__file__).resolve().parent.parent
data_path = base_dir / "data" / "processed" / "cleaned_data.csv"
output_dir = base_dir / "plots" / "rf_reg"
output_csv = output_dir / "rf_reg_phase1_depth_comparison.csv"

output_dir.mkdir(parents=True, exist_ok=True)


# 2. Load dataset
df = pd.read_csv(data_path)

# 3. Prepare data
X_reg = df.drop(columns=['productivity_score'])
y_reg = df['productivity_score']

# 4. Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

# 5. Phase 1: try different max_depth values
depth_list = [2, 4, 6, 8, 10, 12, 14, 16, None]
results = []

for depth in depth_list:
    rf_reg = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        max_depth=depth
    )

    rf_reg.fit(X_train, y_train)

    y_pred_train = rf_reg.predict(X_train)
    y_pred_test = rf_reg.predict(X_test)

    train_mae, train_mse, train_rmse, train_r2 = get_regression_metrics(y_train, y_pred_train)
    test_mae, test_mse, test_rmse, test_r2 = get_regression_metrics(y_test, y_pred_test)

    depths = [tree.get_depth() for tree in rf_reg.estimators_]
    leaves = [tree.get_n_leaves() for tree in rf_reg.estimators_]

    results.append({
        "max_depth_param": depth,
        "train_mae": train_mae,
        "train_mse": train_mse,
        "train_rmse": train_rmse,
        "train_r2": train_r2,
        "test_mae": test_mae,
        "test_mse": test_mse,
        "test_rmse": test_rmse,
        "test_r2": test_r2,
        "min_tree_depth": min(depths),
        "max_tree_depth": max(depths),
        "avg_tree_depth": np.mean(depths),
        "min_leaves": min(leaves),
        "max_leaves": max(leaves),
        "avg_leaves": np.mean(leaves)
    })

results_df = pd.DataFrame(results)
print("PHASE 1 - RANDOM FOREST REGRESSOR MAX_DEPTH COMPARISON")
print(results_df.to_string(index=False))

results_df.to_csv(output_csv, index=False)
print(f"\nSaved to: {output_csv}")
'''

# ========== PHASE 2: OPTIMIZE MIN SAMPLE LEAFS (MAX_DEPTH = 10)=========
'''
import pandas as pd
import numpy as np
from pathlib import Path as P

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def get_regression_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    return mae, mse, rmse, r2


# ===== CHOOSE FROM PHASE 1 =====
SELECTED_MAX_DEPTH = 10


# 1. Path configuration
base_dir = P(__file__).resolve().parent.parent
data_path = base_dir / "data" / "processed" / "cleaned_data.csv"
output_dir = base_dir / "plots" / "rf_reg"
output_csv = output_dir / "rf_reg_phase2_leaf_comparison.csv"

output_dir.mkdir(parents=True, exist_ok=True)


# 2. Load dataset
df = pd.read_csv(data_path)

# 3. Prepare data
X_reg = df.drop(columns=['productivity_score'])
y_reg = df['productivity_score']

# 4. Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

# 5. Phase 2: try different min_samples_leaf values
leaf_list = [1, 2, 3, 5, 10, 12, 14, 18, 20]
results = []

for leaf in leaf_list:
    rf_reg = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        max_depth=SELECTED_MAX_DEPTH,
        min_samples_leaf=leaf
    )

    rf_reg.fit(X_train, y_train)

    y_pred_train = rf_reg.predict(X_train)
    y_pred_test = rf_reg.predict(X_test)

    train_mae, train_mse, train_rmse, train_r2 = get_regression_metrics(y_train, y_pred_train)
    test_mae, test_mse, test_rmse, test_r2 = get_regression_metrics(y_test, y_pred_test)

    depths = [tree.get_depth() for tree in rf_reg.estimators_]
    leaves = [tree.get_n_leaves() for tree in rf_reg.estimators_]

    results.append({
        "selected_max_depth": SELECTED_MAX_DEPTH,
        "min_samples_leaf": leaf,
        "train_mae": train_mae,
        "train_mse": train_mse,
        "train_rmse": train_rmse,
        "train_r2": train_r2,
        "test_mae": test_mae,
        "test_mse": test_mse,
        "test_rmse": test_rmse,
        "test_r2": test_r2,
        "min_tree_depth": min(depths),
        "max_tree_depth": max(depths),
        "avg_tree_depth": np.mean(depths),
        "min_leaves": min(leaves),
        "max_leaves": max(leaves),
        "avg_leaves": np.mean(leaves)
    })

results_df = pd.DataFrame(results)
print("PHASE 2 - RANDOM FOREST REGRESSOR MIN_SAMPLES_LEAF COMPARISON")
print(results_df.to_string(index=False))

results_df.to_csv(output_csv, index=False)
print(f"\nSaved to: {output_csv}")
'''

# ========== PHASE 3: OPTIMIZE NUMBER ESTIMATORS (MAX_DEPTH = 14, MIN_SAMPLES_LEAF=12)=========
'''
import pandas as pd
import numpy as np
from pathlib import Path as P

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def get_regression_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    return mae, mse, rmse, r2


# ===== CHOOSE FROM PHASE 1 AND PHASE 2 =====
SELECTED_MAX_DEPTH = 10
SELECTED_MIN_SAMPLES_LEAF = 12


# 1. Path configuration
base_dir = P(__file__).resolve().parent.parent
data_path = base_dir / "data" / "processed" / "cleaned_data.csv"
output_dir = base_dir / "plots" / "rf_reg"
output_csv = output_dir / "rf_reg_phase3_estimators_comparison.csv"

output_dir.mkdir(parents=True, exist_ok=True)


# 2. Load dataset
df = pd.read_csv(data_path)

# 3. Prepare data
X_reg = df.drop(columns=['productivity_score'])
y_reg = df['productivity_score']

# 4. Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

# 5. Phase 3: try different n_estimators values
estimators_list = [10, 30, 50, 70, 90, 100, 120, 130, 150, 200]
results = []

for n in estimators_list:
    rf_reg = RandomForestRegressor(
        n_estimators=n,
        random_state=42,
        max_depth=SELECTED_MAX_DEPTH,
        min_samples_leaf=SELECTED_MIN_SAMPLES_LEAF
    )

    rf_reg.fit(X_train, y_train)

    y_pred_train = rf_reg.predict(X_train)
    y_pred_test = rf_reg.predict(X_test)

    train_mae, train_mse, train_rmse, train_r2 = get_regression_metrics(y_train, y_pred_train)
    test_mae, test_mse, test_rmse, test_r2 = get_regression_metrics(y_test, y_pred_test)

    depths = [tree.get_depth() for tree in rf_reg.estimators_]
    leaves = [tree.get_n_leaves() for tree in rf_reg.estimators_]

    results.append({
        "selected_max_depth": SELECTED_MAX_DEPTH,
        "selected_min_samples_leaf": SELECTED_MIN_SAMPLES_LEAF,
        "n_estimators": n,
        "train_mae": train_mae,
        "train_mse": train_mse,
        "train_rmse": train_rmse,
        "train_r2": train_r2,
        "test_mae": test_mae,
        "test_mse": test_mse,
        "test_rmse": test_rmse,
        "test_r2": test_r2,
        "min_tree_depth": min(depths),
        "max_tree_depth": max(depths),
        "avg_tree_depth": np.mean(depths),
        "min_leaves": min(leaves),
        "max_leaves": max(leaves),
        "avg_leaves": np.mean(leaves)
    })

results_df = pd.DataFrame(results)
print("PHASE 3 - RANDOM FOREST REGRESSOR N_ESTIMATORS COMPARISON")
print(results_df.to_string(index=False))

results_df.to_csv(output_csv, index=False)
print(f"\nSaved to: {output_csv}")
'''

# chọn maxdepth =10, min_samples_leaf=12, estimators =100
