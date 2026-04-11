#  Library for file_path processing
from pathlib import Path as P

# Libraries for data processing/ analysis
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sb # for data visualization/ EDA (Exploratory Data Analysis)

# Libraries for Machine Learning, number processing
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression  
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, mean_squared_error, r2_score, precision_recall_fscore_support, mean_absolute_error, confusion_matrix

# Function 
def get_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='macro')
    return [acc, prec, rec, f1]

# Path config 
base_dir = P(__file__).resolve().parent
dataset_path = base_dir/"social_media_productivity_6000.csv"
output_dir = base_dir/"plots"

# Load dataset/input
df =  pd.read_csv(dataset_path)

# print(df.info()) # get overview about dataset, 8 columns contain number float64, 1 column contains object
# print(df.describe()) # descriptive statistics (for summarizing the dataset before applying machine learning/ deeper analysis)

# Pre-processing dataset
# print(df.isnull().sum())
# print(df['addiction_level'].value_counts())
df = df.fillna(df.median(numeric_only=True))
df['addiction_level'] = df['addiction_level'].fillna(df['addiction_level'].mode()[0])

# ================ Exploratory Data Analysis ================
# Use Bar Plot for count addiction level
sb.countplot(x=df['addiction_level'])
plt.title("Addiction Level Distribution")
plt.savefig(output_dir/"count_addiction_level.png")
plt.close()

# Use correlation heatmap
plt.figure(figsize=(10,6))
sb.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.savefig(output_dir/"Correlation Heatmap.png")
plt.close()

# Use pair plot
cols_to_plot = ['study_hours', 'focus_score', 'social_media_hours', 'productivity_score']
pair_plot = sb.pairplot(df[cols_to_plot], 
                        diag_kind='kde', 
                        plot_kws={'alpha': 0.4, 's': 10, 'edgecolor': 'none'})
pair_plot.fig.suptitle("Pair Plot: Correlation among main features", y=1.02, fontsize=14)
plt.savefig(output_dir/"Pair Plot with main features.png")
plt.close()

# Use Scatter Plot (STUDY HOURS vs PRODUCTIVITY)
plt.figure(figsize=(10, 6))
sb.regplot(x='study_hours', y='productivity_score', data=df, 
            scatter_kws={'alpha': 0.3, 's': 20}, 
            line_kws={'color': 'red', 'lw': 2})

plt.title("Scatter Plot: Study Hours vs Productivity Score", fontsize=14)
plt.xlabel("study_hours")
plt.ylabel("productivity_score")
plt.grid(True, linestyle='--', alpha=0.5)
plt.savefig(output_dir/"Scatter Plot between Study Hours & Productivity Score.png")
plt.close()

# Use Box Plot
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Box plot overview Productivity Score
sb.boxplot(y=df['productivity_score'], ax=axes[0], color='skyblue', width=0.4)
axes[0].set_title("Box Plot: Overview Productivity Score")
axes[0].set_ylabel("Điểm năng suất")

# Box plot categorized by Addiction Level
sb.boxplot(x='addiction_level', y='productivity_score', data=df, ax=axes[1], palette='Set2', hue='addiction_level', legend=False)
axes[1].set_title("Productivity Score by Addiction Level")
axes[1].set_xlabel("Addiction Level")
axes[1].set_ylabel("Productiviy Score")
plt.savefig(output_dir/"Box plot.png")
plt.close()

# Use Distribution Plot (Histogram)
plt.figure(figsize=(10, 6))
sb.histplot(df['productivity_score'], kde=True, bins=30, color='teal')
plt.title("Distribution of Productivity Score")
plt.savefig(output_dir/"Distribution plot.png")
plt.close()


# ================ MACHINE LEARNING ================
# Data Processing
addiction_mapping = {'Low': 0, 'Medium': 1, 'High': 2}
df['addiction_level'] = df['addiction_level'].map(addiction_mapping)

# ---- Target 1: Classification: Predict Addiction Level -----
# 1. Prepare Data (X: Input, Y: Output)
X_class = df.drop(columns=['addiction_level']) 
y_class = df['addiction_level']

# 2. Holdout Technique: Train/Test Split (80/20)
X_train, X_test, y_train, y_test = train_test_split(X_class, y_class, test_size=0.2, random_state=42, stratify = y_class)

# 3. Model Decision Tree (dt: decision tree, clf: classification)
dt_clf = DecisionTreeClassifier(random_state=42)
dt_clf.fit(X_train, y_train)
y_pred_dt_clf = dt_clf.predict(X_test)

# 4. Model Random Forest (rf: random forest, clf: classification)
rf_clf = RandomForestClassifier(n_estimators=100, random_state=42)
rf_clf.fit(X_train, y_train)
y_pred_rf_clf = rf_clf.predict(X_test)

# 5. Get metrics for both models
dt_metrics = get_metrics(y_test, y_pred_dt_clf)
rf_metrics = get_metrics(y_test, y_pred_rf_clf)

# print("\n DETAILED REPORT (Random Forest):")
# print(classification_report(y_test, y_pred_rf_clf, target_names=['Low', 'Medium', 'High']))

# 6. confusion matrix for both models
classes = ['Low', 'Medium', 'High']
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
cm_dt = confusion_matrix(y_test, y_pred_dt_clf)
sb.heatmap(cm_dt, annot=True, fmt='d', cmap='Blues', ax=axes[0],
           xticklabels=classes, yticklabels=classes, cbar=False)
axes[0].set_title('Decision Tree Matrix')
axes[0].set_xlabel('Predicted')
axes[0].set_ylabel('Actual')
cm_rf = confusion_matrix(y_test, y_pred_rf_clf)
sb.heatmap(cm_rf, annot=True, fmt='d', cmap='Purples', ax=axes[1],
           xticklabels=classes, yticklabels=classes, cbar=False)
axes[1].set_title('Random Forest Matrix')
axes[1].set_xlabel('Predicted')
axes[1].set_ylabel('Actual')
plt.tight_layout()
plt.savefig(output_dir/"Confusion_Matrix_Comparison_clf.png")
plt.close()

# 7. DataFrame for comparison metrics
comparison_df = pd.DataFrame({
    'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
    'Decision Tree': dt_metrics,
    'Random Forest': rf_metrics
})
print(comparison_df)

# 8. Important Features
features = X_class.columns
dt_importances = dt_clf.feature_importances_
rf_importances = rf_clf.feature_importances_
    # Plot 1: Decision Tree Important Features
indices_dt = np.argsort(dt_importances)[::-1]
sorted_features_dt = [features[i] for i in indices_dt]
sorted_importances_dt = dt_importances[indices_dt]
plt.figure(figsize=(12, 7)) # Create new figure
ax_dt = sb.barplot(x=sorted_importances_dt, y=sorted_features_dt, 
                   hue=sorted_features_dt, palette='Blues_r', legend=False)
for i, v in enumerate(sorted_importances_dt):
    ax_dt.text(v + 0.005, i, f'{v:.4f}', va='center', fontsize=10, fontweight='bold')

plt.title("Top factors influencing Social Media Addiction (Decision Tree)", fontsize=14)
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.xlim(0, max(sorted_importances_dt) + 0.05) # Add space for labels
plt.savefig(output_dir/"Important_Features_DT.png", bbox_inches='tight')
plt.close()

#     # Plot 2: Random Forest Important Features
indices_rf = np.argsort(rf_importances)[::-1]
sorted_features_rf = [features[i] for i in indices_rf]
sorted_importances_rf = rf_importances[indices_rf]
plt.figure(figsize=(12, 7))
ax_rf = sb.barplot(x=sorted_importances_rf, y=sorted_features_rf, 
                   hue=sorted_features_rf, palette='Purples_r', legend=False)
for i, v in enumerate(sorted_importances_rf):
    ax_rf.text(v + 0.005, i, f'{v:.4f}', va='center', fontsize=10, fontweight='bold')
plt.title("Top factors influencing Social Media Addiction (Random Forest)", fontsize=14)
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.xlim(0, max(sorted_importances_rf) + 0.05) 
plt.savefig(output_dir/"Important_Features_RF.png", bbox_inches='tight')
plt.close()

# ---- Target 2: Regression: Predict Productivity Score -----
# 1. Prepare Data (X: Input, Y: Output)
X_reg = df.drop(columns=['productivity_score'])
y_reg = df['productivity_score']

# 2. Holdout Technique: Train/Test Split (80/20)
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

# 3. Scale data for Linear Regression
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_r)
X_test_scaled = scaler.transform(X_test_r)

# 4. Model 1: Linear Regression
lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train_r)
y_pred_lr_reg = lr_model.predict(X_test_scaled)

# 5. Model 2: Decision Tree Regressor
dt_reg = DecisionTreeRegressor(random_state=42)
dt_reg.fit(X_train_r, y_train_r) 
y_pred_dt_reg = dt_reg.predict(X_test_r)

# 6. Model 3: Random Forest Regressor
rf_reg = RandomForestRegressor(n_estimators=100, random_state=42)
rf_reg.fit(X_train_r, y_train_r)
y_pred_rf_reg = rf_reg.predict(X_test_r)

# 7. Regression Metrics
models_reg = {
    "Linear Regression": y_pred_lr_reg,
    "Decision Tree": y_pred_dt_reg,
    "Random Forest": y_pred_rf_reg
}

results_r = []
for name, y_pred in models_reg.items():
    mae = mean_absolute_error(y_test_r, y_pred)
    mse = mean_squared_error(y_test_r, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test_r, y_pred)
    
    results_r.append({
        'Model': name,
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse,
        'R2 Score': r2
    })

comparison_reg_df = pd.DataFrame(results_r)
print("\n REGRESSION PERFORMANCE COMPARISON")
print(comparison_reg_df.to_string(index=False))

# 8. Visualize results for model RandomForest_regression
plt.figure(figsize=(10, 6))
plt.scatter(y_test_r, y_pred_rf_reg, alpha=0.4, color='purple', label='Predict')
plt.plot([y_test_r.min(), y_test_r.max()], [y_test_r.min(), y_test_r.max()], 'r--', lw=2, label='Ideal line (y=x)')
plt.title("Comparison between actual and predicted values (Random Forest)", fontsize=14)
plt.xlabel("Actual values")
plt.ylabel("Predicted Value")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.savefig(output_dir/"visualize results for RF_regression.png")
plt.close()

# 9. Feature Importance for Regression (Random Forest)
features_r = X_reg.columns
importances_r = rf_reg.feature_importances_
indices_r = np.argsort(importances_r)[::-1]
sorted_features_rf = [features_r[i] for i in indices_r]
sorted_importances_r = importances_r[indices_r]
plt.figure(figsize=(12, 7))
ax_r = sb.barplot(x=sorted_importances_r, y=sorted_features_rf, 
                   hue=sorted_features_rf, palette='Greens_r', legend=False)

for i, v in enumerate(sorted_importances_r):
    ax_r.text(v + 0.005, i, f'{v:.4f}', va='center', fontsize=10, fontweight='bold')

plt.title("Top factors influencing Productivity Score (Random Forest)", fontsize=14)
plt.xlabel("Importance Score")
plt.savefig(output_dir/"Important_Features_Regression_RF.png", bbox_inches='tight')
plt.close()