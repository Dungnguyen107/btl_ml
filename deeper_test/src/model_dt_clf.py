import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sb
from pathlib import Path as P

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix


# Function
def get_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='macro')
    return acc, prec, rec, f1


# 1. Path configuration
base_dir = P(__file__).resolve().parent.parent
data_path = base_dir / "data" / "processed" / "cleaned_data.csv"
output_dir = base_dir / "plots" / "dt_clf"
rules_dir = output_dir / "rules"
report_path = output_dir / "dt_depth_comparison.csv"

# 2. Load processed dataset
df = pd.read_csv(data_path)

# 3. Prepare data for classification
X_class = df.drop(columns=['addiction_level'])
y_class = df['addiction_level']

# 4. Holdout technique: Train/Test Split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X_class, y_class, test_size=0.2, random_state=42, stratify=y_class
)

# 5. Train multiple Decision Tree models with different max_depth
depth_list = [1,2 ,3, 5, 7, 10, 14]
results = []

for depth in depth_list:
    dt_clf = DecisionTreeClassifier(random_state=42, max_depth=depth)
    dt_clf.fit(X_train, y_train)

    y_pred_train = dt_clf.predict(X_train)
    y_pred_test = dt_clf.predict(X_test)

    train_acc, train_prec, train_rec, train_f1 = get_metrics(y_train, y_pred_train)
    test_acc, test_prec, test_rec, test_f1 = get_metrics(y_test, y_pred_test)

    # Save rules to txt
    tree_rules = export_text(dt_clf, feature_names=list(X_class.columns))
    rule_file = rules_dir / f"dt_rules_depth_{depth}.txt"
    with open(rule_file, "w", encoding="utf-8") as f:
        f.write(f"Decision Tree Rules - max_depth = {depth}\n")
        f.write(f"Actual depth: {dt_clf.get_depth()}\n")
        f.write(f"Number of leaves: {dt_clf.get_n_leaves()}\n\n")
        f.write(tree_rules)

    # Save metrics for comparison
    results.append({
        "max_depth": depth,
        "actual_depth": dt_clf.get_depth(),
        "number_of_leaves": dt_clf.get_n_leaves(),

        "train_accuracy": train_acc,
        "train_precision": train_prec,
        "train_recall": train_rec,
        "train_f1_score": train_f1,

        "test_accuracy": test_acc,
        "test_precision": test_prec,
        "test_recall": test_rec,
        "test_f1_score": test_f1
    })


# 6. Save comparison table
results_df = pd.DataFrame(results)
results_df.to_csv(report_path, index=False)

print("DECISION TREE DEPTH COMPARISON")
print(results_df.to_string(index=False))
print(f"\nComparison file saved to: {report_path}")
print(f"Rules saved in folder: {rules_dir}")