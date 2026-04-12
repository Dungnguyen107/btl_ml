# ========== PHASE 0: RANDOM CONFIG MODEL =========
'''
import pandas as pd
import numpy as np
from pathlib import Path as P

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


# Function
def get_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='macro'
    )
    return acc, prec, rec, f1


# 1. Path configuration
base_dir = P(__file__).resolve().parent.parent
data_path = base_dir / "data" / "processed" / "cleaned_data.csv"
output_dir = base_dir / "plots" / "rf_clf"
output_csv = output_dir / "rf_model_comparison.csv"

output_dir.mkdir(parents=True, exist_ok=True)


# 2. Load processed dataset
df = pd.read_csv(data_path)


# 3. Prepare data for classification
X_class = df.drop(columns=['addiction_level'])
y_class = df['addiction_level']


# 4. Holdout technique: Train/Test Split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X_class,
    y_class,
    test_size=0.2,
    random_state=42,
    stratify=y_class
)


# 5. Define Random Forest configurations
rf_configs = [
    {
        "model_name": "baseline",
        "n_estimators": 100,
        "random_state": 42
    },
    {
        "model_name": "max_depth_10",
        "n_estimators": 100,
        "random_state": 42,
        "max_depth": 10
    },
    {
        "model_name": "max_depth_12",
        "n_estimators": 100,
        "random_state": 42,
        "max_depth": 12
    },
    {
        "model_name": "max_depth_14",
        "n_estimators": 100,
        "random_state": 42,
        "max_depth": 14
    },
    {
        "model_name": "min_samples_leaf_3",
        "n_estimators": 100,
        "random_state": 42,
        "min_samples_leaf": 3
    },
    {
        "model_name": "min_samples_leaf_5",
        "n_estimators": 100,
        "random_state": 42,
        "min_samples_leaf": 5
    },
    {
        "model_name": "depth12_leaf5",
        "n_estimators": 100,
        "random_state": 42,
        "max_depth": 12,
        "min_samples_leaf": 5
    },
    {
        "model_name": "depth10_leaf5",
        "n_estimators": 100,
        "random_state": 42,
        "max_depth": 10,
        "min_samples_leaf": 5
    }
]


# 6. Train and compare models
results = []

for config in rf_configs:
    model_name = config["model_name"]
    model_params = {k: v for k, v in config.items() if k != "model_name"}

    rf_clf = RandomForestClassifier(**model_params)
    rf_clf.fit(X_train, y_train)

    y_pred_train = rf_clf.predict(X_train)
    y_pred_test = rf_clf.predict(X_test)

    train_acc = accuracy_score(y_train, y_pred_train)
    test_acc, test_prec, test_rec, test_f1 = get_metrics(y_test, y_pred_test)

    depths = [tree.get_depth() for tree in rf_clf.estimators_]
    leaves = [tree.get_n_leaves() for tree in rf_clf.estimators_]

    results.append({
        "model_name": model_name,
        "n_estimators": model_params.get("n_estimators", None),
        "max_depth_param": model_params.get("max_depth", None),
        "min_samples_split": model_params.get("min_samples_split", None),
        "min_samples_leaf": model_params.get("min_samples_leaf", None),
        "max_leaf_nodes": model_params.get("max_leaf_nodes", None),
        "ccp_alpha": model_params.get("ccp_alpha", 0.0),

        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "test_precision": test_prec,
        "test_recall": test_rec,
        "test_f1_score": test_f1,

        "min_tree_depth": min(depths),
        "max_tree_depth": max(depths),
        "avg_tree_depth": np.mean(depths),

        "min_leaves": min(leaves),
        "max_leaves": max(leaves),
        "avg_leaves": np.mean(leaves)
    })


# 7. Save comparison table
results_df = pd.DataFrame(results)
results_df = results_df.sort_values(by="test_accuracy", ascending=False)

print("RANDOM FOREST MODEL COMPARISON")
print(results_df.to_string(index=False))

results_df.to_csv(output_csv, index=False)
print(f"\nComparison file saved to: {output_csv}")
'''

# ========== PHASE 1: OPTIMIZE MAX DEPTH =========
'''
import pandas as pd
import numpy as np
from pathlib import Path as P

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def get_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='macro'
    )
    return acc, prec, rec, f1


# 1. Path configuration
base_dir = P(__file__).resolve().parent.parent
data_path = base_dir / "data" / "processed" / "cleaned_data.csv"
output_dir = base_dir / "plots" / "rf_clf"
output_csv = output_dir / "rf_phase1_depth_comparison.csv"

output_dir.mkdir(parents=True, exist_ok=True)


# 2. Load dataset
df = pd.read_csv(data_path)

# 3. Prepare data
X_class = df.drop(columns=['addiction_level'])
y_class = df['addiction_level']

# 4. Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X_class,
    y_class,
    test_size=0.2,
    random_state=42,
    stratify=y_class
)

# 5. Phase 1: try different max_depth values

depth_list = [4, 6, 8, 10, 12, 14, 16, 18, 20, None]
results = []

for depth in depth_list:
    rf_clf = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        max_depth=depth
    )

    rf_clf.fit(X_train, y_train)

    y_pred_train = rf_clf.predict(X_train)
    y_pred_test = rf_clf.predict(X_test)

    train_acc = accuracy_score(y_train, y_pred_train)
    test_acc, test_prec, test_rec, test_f1 = get_metrics(y_test, y_pred_test)

    depths = [tree.get_depth() for tree in rf_clf.estimators_]
    leaves = [tree.get_n_leaves() for tree in rf_clf.estimators_]

    results.append({
        "max_depth_param": depth,
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "test_precision": test_prec,
        "test_recall": test_rec,
        "test_f1_score": test_f1,
        "min_tree_depth": min(depths),
        "max_tree_depth": max(depths),
        "avg_tree_depth": np.mean(depths),
        "min_leaves": min(leaves),
        "max_leaves": max(leaves),
        "avg_leaves": np.mean(leaves)
    })

results_df = pd.DataFrame(results)
print("PHASE 1 - RANDOM FOREST MAX_DEPTH COMPARISON")
print(results_df.to_string(index=False))

results_df.to_csv(output_csv, index=False)
print(f"\nSaved to: {output_csv}")
'''

# ========== PHASE 2: OPTIMIZE MIN SAMPLE LEAFS (MAX_DEPTH = 14)=========
'''
import pandas as pd
import numpy as np
from pathlib import Path as P

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def get_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='macro'
    )
    return acc, prec, rec, f1


# ===== CHOOSE FROM PHASE 1 =====
SELECTED_MAX_DEPTH = 14


# 1. Path configuration
base_dir = P(__file__).resolve().parent.parent
data_path = base_dir / "data" / "processed" / "cleaned_data.csv"
output_dir = base_dir / "plots" / "rf_clf"
output_csv = output_dir / "rf_phase2_leaf_comparison.csv"

output_dir.mkdir(parents=True, exist_ok=True)


# 2. Load dataset
df = pd.read_csv(data_path)

# 3. Prepare data
X_class = df.drop(columns=['addiction_level'])
y_class = df['addiction_level']

# 4. Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X_class,
    y_class,
    test_size=0.2,
    random_state=42,
    stratify=y_class
)

# 5. Phase 2: try different min_samples_leaf values
leaf_list = [1, 2, 3, 5, 10]
results = []

for leaf in leaf_list:
    rf_clf = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        max_depth=SELECTED_MAX_DEPTH,
        min_samples_leaf=leaf
    )

    rf_clf.fit(X_train, y_train)

    y_pred_train = rf_clf.predict(X_train)
    y_pred_test = rf_clf.predict(X_test)

    train_acc = accuracy_score(y_train, y_pred_train)
    test_acc, test_prec, test_rec, test_f1 = get_metrics(y_test, y_pred_test)

    depths = [tree.get_depth() for tree in rf_clf.estimators_]
    leaves = [tree.get_n_leaves() for tree in rf_clf.estimators_]

    results.append({
        "selected_max_depth": SELECTED_MAX_DEPTH,
        "min_samples_leaf": leaf,
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "test_precision": test_prec,
        "test_recall": test_rec,
        "test_f1_score": test_f1,
        "min_tree_depth": min(depths),
        "max_tree_depth": max(depths),
        "avg_tree_depth": np.mean(depths),
        "min_leaves": min(leaves),
        "max_leaves": max(leaves),
        "avg_leaves": np.mean(leaves)
    })

results_df = pd.DataFrame(results)
print("PHASE 2 - RANDOM FOREST MIN_SAMPLES_LEAF COMPARISON")
print(results_df.to_string(index=False))

results_df.to_csv(output_csv, index=False)
print(f"\nSaved to: {output_csv}")
'''

# ========== PHASE 3: OPTIMIZE NUMBER ESTIMATORS (MAX_DEPTH = 14, MIN_SAMPLES_LEAF=1(DEFAULT))=========

import pandas as pd
import numpy as np
from pathlib import Path as P

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def get_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='macro'
    )
    return acc, prec, rec, f1


# ===== CHOOSE FROM PHASE 1 AND PHASE 2 =====
SELECTED_MAX_DEPTH = 14
SELECTED_MIN_SAMPLES_LEAF = 1


# 1. Path configuration
base_dir = P(__file__).resolve().parent.parent
data_path = base_dir / "data" / "processed" / "cleaned_data.csv"
output_dir = base_dir / "plots" / "rf_clf"
output_csv = output_dir / "rf_phase3_estimators_comparison.csv"

output_dir.mkdir(parents=True, exist_ok=True)


# 2. Load dataset
df = pd.read_csv(data_path)

# 3. Prepare data
X_class = df.drop(columns=['addiction_level'])
y_class = df['addiction_level']

# 4. Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X_class,
    y_class,
    test_size=0.2,
    random_state=42,
    stratify=y_class
)

# 5. Phase 3: try different n_estimators values
estimators_list = [10, 30, 50, 55, 60, 70, 100, 150, 200, 300]
results = []

for n in estimators_list:
    rf_clf = RandomForestClassifier(
        n_estimators=n,
        random_state=42,
        max_depth=SELECTED_MAX_DEPTH,
        min_samples_leaf=SELECTED_MIN_SAMPLES_LEAF
    )

    rf_clf.fit(X_train, y_train)

    y_pred_train = rf_clf.predict(X_train)
    y_pred_test = rf_clf.predict(X_test)

    train_acc = accuracy_score(y_train, y_pred_train)
    test_acc, test_prec, test_rec, test_f1 = get_metrics(y_test, y_pred_test)

    depths = [tree.get_depth() for tree in rf_clf.estimators_]
    leaves = [tree.get_n_leaves() for tree in rf_clf.estimators_]

    results.append({
        "selected_max_depth": SELECTED_MAX_DEPTH,
        "selected_min_samples_leaf": SELECTED_MIN_SAMPLES_LEAF,
        "n_estimators": n,
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "test_precision": test_prec,
        "test_recall": test_rec,
        "test_f1_score": test_f1,
        "min_tree_depth": min(depths),
        "max_tree_depth": max(depths),
        "avg_tree_depth": np.mean(depths),
        "min_leaves": min(leaves),
        "max_leaves": max(leaves),
        "avg_leaves": np.mean(leaves)
    })

results_df = pd.DataFrame(results)
print("PHASE 3 - RANDOM FOREST N_ESTIMATORS COMPARISON")
print(results_df.to_string(index=False))

results_df.to_csv(output_csv, index=False)
print(f"\nSaved to: {output_csv}")

# LỰA KHOẢNG NUMBER 55 ESTIMATORS
import matplotlib.pyplot as plt
import seaborn as sb
rf_clf = RandomForestClassifier(
    n_estimators=55,
    random_state=42,
    max_depth=14,
    min_samples_leaf=1
)

rf_clf.fit(X_train, y_train)

# 6. Feature importance
features = X_class.columns
rf_importances = rf_clf.feature_importances_

indices_rf = np.argsort(rf_importances)[::-1]
sorted_features_rf = [features[i] for i in indices_rf]
sorted_importances_rf = rf_importances[indices_rf]

importance_df = pd.DataFrame({
    "Feature": sorted_features_rf,
    "Importance": sorted_importances_rf
})

# Save CSV
importance_df.to_csv(output_dir / "rf_feature_importance.csv", index=False)

# Plot
plt.figure(figsize=(12, 7))
ax_rf = sb.barplot(
    x=sorted_importances_rf,
    y=sorted_features_rf,
    hue=sorted_features_rf,
    palette="Purples_r",
    legend=False
)

for i, v in enumerate(sorted_importances_rf):
    ax_rf.text(v + 0.005, i, f"{v:.4f}", va="center", fontsize=10, fontweight="bold")

plt.title("Top Factors Influencing Social Media Addiction (Random Forest)", fontsize=14)
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.xlim(0, max(sorted_importances_rf) + 0.05)
plt.tight_layout()
plt.savefig(output_dir / "rf_feature_importance.png", bbox_inches="tight")
plt.close()

print(f"Feature importance CSV saved to: {output_dir / 'rf_feature_importance.csv'}")
print(f"Feature importance plot saved to: {output_dir / 'rf_feature_importance.png'}")
