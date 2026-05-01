import pandas as pd
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import (
    f1_score,
    classification_report,
    confusion_matrix
)

# =========================
# LOAD DATA
# =========================
df = pd.read_parquet("data/processed/student_data.parquet")

# Create classification target
df["pass"] = (df["final_score"] >= 50).astype(int)

# OPTIONAL: Simulate fairness feature
np.random.seed(42)
df["gender"] = np.random.choice(["Male", "Female"], size=len(df))

# =========================
# FEATURES
# =========================
features = ["study_hours", "attendance", "previous_scores", "sleep_hours"]
target = "pass"

X = df[features]
y = df[target]

# Train-test split
X_train, X_test, y_train, y_test, df_train, df_test = train_test_split(
    X, y, df, test_size=0.2, random_state=42
)

# =========================
# PREPROCESSOR
# =========================
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), features)
    ]
)

# =========================
# MODELS
# =========================
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

best_model = None
best_score = 0

# =========================
# TRAIN + CV
# =========================
for name, model in models.items():
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="f1")
    mean_score = scores.mean()

    print(f"{name} CV F1 Score: {mean_score:.4f}")

    if mean_score > best_score:
        best_score = mean_score
        best_model = pipeline
        best_name = name

# =========================
# FINAL TRAIN
# =========================
best_model.fit(X_train, y_train)

# =========================
# PREDICTIONS
# =========================
y_pred = best_model.predict(X_test)

# =========================
# METRICS
# =========================
f1 = f1_score(y_test, y_pred)
print(f"\n✅ Test F1 Score: {f1:.4f}")

# Classification report
report = classification_report(y_test, y_pred)
print("\nClassification Report:\n", report)

# Save report
os.makedirs("outputs", exist_ok=True)
with open("outputs/classification_report.txt", "w") as f:
    f.write(report)

# =========================
# CONFUSION MATRIX
# =========================
cm = confusion_matrix(y_test, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

plt.savefig("outputs/confusion_matrix.png")
print("📊 Confusion matrix saved")

# =========================
# FAIRNESS ANALYSIS
# =========================
print("\n🔍 Fairness Analysis (Gender-wise F1):")

df_test = df_test.copy()
df_test["y_true"] = y_test.values
df_test["y_pred"] = y_pred

groups = df_test["gender"].unique()

fairness_results = {}

for group in groups:
    group_df = df_test[df_test["gender"] == group]

    if len(group_df) > 0:
        group_f1 = f1_score(group_df["y_true"], group_df["y_pred"])
        fairness_results[group] = group_f1
        print(f"{group} F1 Score: {group_f1:.4f}")

# Save fairness results
fairness_df = pd.DataFrame(list(fairness_results.items()), columns=["Group", "F1"])
fairness_df.to_csv("outputs/fairness_report.csv", index=False)

print("📊 Fairness report saved")

# =========================
# SAVE MODEL
# =========================
os.makedirs("models", exist_ok=True)
joblib.dump(best_model, "models/model.pkl")

print(f"\n🚀 Best Model ({best_name}) saved!")