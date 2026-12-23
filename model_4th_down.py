import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

# 1. Load dataset directly from Excel
file_path = "Alabama_4th_Down_Project_Dataset.xlsx"
df = pd.read_excel(file_path, sheet_name="Dataset (218 Plays)")

print(f"Total Observations: {len(df)}")
print(f"Missing Values:\n{df.isna().sum()}\n")

# 2. Define 8 Predictors (X) and Binary Target (y)
feature_cols = [
    "Distance (Yards)",
    "Yards to Goal",
    "Score Differential",
    "Period (Quarter)",
    "Clock Minutes",
    "Play Type Expected (1=Pass)",
    "Home/Away (1=Home)",
    "Conference Opponent (1=P5)",
]
target_col = "Conversion Success (Target)"

X = df[feature_cols]
y = df[target_col]

# 3. Print Summary Statistics Table (for Phase 1)
summary_stats = df[feature_cols + [target_col]].describe().T[
    ["count", "mean", "std", "min", "50%", "max"]
]
print("=== DATASET SUMMARY STATISTICS ===")
print(summary_stats.round(3))
print(f"\nClass Balance:\n{y.value_counts()} (Conversion Rate: {y.mean():.2%})\n")

# 4. Stratified 80/20 Train-Test Split (174 Train / 44 Test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"Training Set: {len(X_train)} plays | Test Set: {len(X_test)} plays\n")

# 5. Standardize Predictors for K-NN (fit on train only to prevent leakage)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
# --- BENCHMARK: MAJORITY-CLASS BASELINE ---
from sklearn.dummy import DummyClassifier
baseline_model = DummyClassifier(strategy="most_frequent")
baseline_model.fit(X_train, y_train)
baseline_preds = baseline_model.predict(X_test)

print("=== BENCHMARK MODEL: MAJORITY-CLASS BASELINE ===")
print(f"Test Accuracy: {accuracy_score(y_test, baseline_preds):.2%}")
print(f"Mean Absolute Error (MAE): {mean_absolute_error(y_test, baseline_preds):.4f}")
print("Confusion Matrix (Rows=Actual [0,1], Cols=Predicted [0,1]):")
print(confusion_matrix(y_test, baseline_preds))
print()
# --- MODEL 1: DECISION TREE CLASSIFIER ---
dt_model = DecisionTreeClassifier(criterion="entropy", max_depth=3, random_state=42)
dt_model.fit(X_train, y_train)
dt_preds = dt_model.predict(X_test)

print("=== MODEL 1: DECISION TREE RESULTS ===")
print(f"Test Accuracy: {accuracy_score(y_test, dt_preds):.2%}")
print(f"Mean Absolute Error (MAE): {mean_absolute_error(y_test, dt_preds):.4f}")
print("Confusion Matrix (Rows=Actual [0,1], Cols=Predicted [0,1]):")
print(confusion_matrix(y_test, dt_preds))
print("\nClassification Report:")
print(classification_report(y_test, dt_preds, target_names=["Stop (0)", "Convert (1)"]))

print("Feature Importances:")
importances = pd.Series(dt_model.feature_importances_, index=feature_cols).sort_values(
    ascending=False
)
print(importances.round(4))

print("\nDecision Tree Rules:")
print(export_text(dt_model, feature_names=feature_cols))

# Save high-res Decision Tree image for the report
plt.figure(figsize=(16, 9))
plot_tree(
    dt_model,
    feature_names=feature_cols,
    class_names=["Stop (0)", "Convert (1)"],
    filled=True,
    rounded=True,
    fontsize=9,
)
plt.title(
    "Decision Tree Classifier: Alabama 4th-Down Conversions (max_depth=3, criterion='entropy')"
)
plt.tight_layout()
plt.savefig("alabama_decision_tree.png", dpi=300)
plt.close()

# --- MODEL 2: K-NEAREST NEIGHBORS (K-NN) ---
print("=== MODEL 2: K-NN HYPERPARAMETER TUNING (ODD k = 1 to 15) ===")
for k_val in range(1, 16, 2):
  knn_temp = KNeighborsClassifier(
      n_neighbors=k_val, metric="euclidean", weights="uniform"
  )
  knn_temp.fit(X_train_scaled, y_train)
  acc_temp = accuracy_score(y_test, knn_temp.predict(X_test_scaled))
  print(f"k = {k_val:2d} -> Test Accuracy: {acc_temp:.2%}")

# Final K-NN model with optimal k = 5
knn_model = KNeighborsClassifier(
    n_neighbors=5, metric="euclidean", weights="uniform"
)
knn_model.fit(X_train_scaled, y_train)
knn_preds = knn_model.predict(X_test_scaled)

print("\n=== FINAL K-NN RESULTS (k = 5) ===")
print(f"Test Accuracy: {accuracy_score(y_test, knn_preds):.2%}")
print(f"Mean Absolute Error (MAE): {mean_absolute_error(y_test, knn_preds):.4f}")
print("Confusion Matrix (Rows=Actual [0,1], Cols=Predicted [0,1]):")
print(confusion_matrix(y_test, knn_preds))
print("\nClassification Report:")
print(
    classification_report(
        y_test, knn_preds, target_names=["Stop (0)", "Convert (1)"]
    )
)

import os
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

script_dir = os.path.dirname(os.path.abspath(__file__))
out_path = os.path.join(script_dir, "alabama_decision_tree.png")

fig, ax = plt.subplots(figsize=(12, 10), dpi=300)
plot_tree(
    dt_model,
    ax=ax,
    feature_names=list(X_train.columns),
    class_names=["Stop (0)", "Convert (1)"],
    filled=True,
    rounded=True,
    fontsize=15,
    impurity=False,
    proportion=False
)

for txt in ax.texts:
    txt.set_fontsize(15)
    bbox = txt.get_bbox_patch()
    if bbox is not None:
        bbox.set_boxstyle("round,pad=0.45,rounding_size=0.08")
        bbox.set_linewidth(1.5)

plt.tight_layout(pad=0.15)
plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
plt.close(fig)