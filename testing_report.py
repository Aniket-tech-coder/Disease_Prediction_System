"""
Disease Prediction Model - Testing Report Generator
Generates a detailed testing report with accuracy, classification
report, confusion matrix heatmap, and per-disease results.
"""

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)
from pathlib import Path


# -----------------------------------------------
# Load model and data
# -----------------------------------------------

model = joblib.load("MODEL/random_forest_model.pkl")

df_train = pd.read_csv("DATASET/Training.csv")
df_train = df_train.dropna(axis=1, how="all")
df_train = df_train.fillna(0)

df_test = pd.read_csv("DATASET/Testing.csv")

# Get training feature columns
train_features = df_train.drop(columns=["prognosis"]).columns.tolist()

X_test = df_test.drop(columns=["prognosis"])
y_test = df_test["prognosis"]

# Align test columns with training columns
for col in train_features:
    if col not in X_test.columns:
        X_test[col] = 0
X_test = X_test[train_features]


# -----------------------------------------------
# Predictions and Probabilities
# -----------------------------------------------

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)
classes = model.classes_

accuracy = accuracy_score(y_test, y_pred)


# -----------------------------------------------
# Generate Text Report
# -----------------------------------------------

report_path = Path("testing_report.txt")

with report_path.open("w", encoding="utf-8") as f:

    f.write("=" * 70 + "\n")
    f.write("    DISEASE PREDICTION MODEL - TESTING REPORT\n")
    f.write("=" * 70 + "\n\n")

    f.write(f"Model: Random Forest Classifier (100 trees)\n")
    f.write(f"Training Samples: {len(df_train)}\n")
    f.write(f"Testing Samples: {len(df_test)}\n")
    f.write(f"Total Features (Symptoms): {len(train_features)}\n")
    f.write(f"Total Diseases: {len(classes)}\n\n")

    f.write("-" * 70 + "\n")
    f.write(f"  OVERALL ACCURACY: {accuracy * 100:.2f}%\n")
    f.write("-" * 70 + "\n\n")

    # Classification Report
    f.write("CLASSIFICATION REPORT:\n")
    f.write("-" * 70 + "\n")
    f.write(classification_report(y_test, y_pred))
    f.write("\n")

    # Per-disease detailed results
    f.write("-" * 70 + "\n")
    f.write("PER-DISEASE DETAILED RESULTS:\n")
    f.write("-" * 70 + "\n\n")
    f.write(
        f"{'Disease':<45} {'Actual':<10} {'Predicted':<15} "
        f"{'Confidence':<12} {'Status'}\n"
    )
    f.write("-" * 95 + "\n")

    for i in range(len(y_test)):
        actual = y_test.iloc[i]
        predicted = y_pred[i]
        confidence = y_proba[i].max() * 100
        status = "CORRECT" if actual == predicted else "WRONG"
        f.write(
            f"{actual:<45} {actual:<10} {predicted:<15} "
            f"{confidence:>6.1f}%      {status}\n"
        )

    f.write("\n")
    f.write("-" * 70 + "\n")

    # Misclassified samples
    wrong = [(y_test.iloc[i], y_pred[i], y_proba[i].max() * 100)
             for i in range(len(y_test)) if y_test.iloc[i] != y_pred[i]]

    if wrong:
        f.write(f"\nMISCLASSIFIED SAMPLES ({len(wrong)}):\n")
        f.write("-" * 70 + "\n")
        for actual, predicted, conf in wrong:
            f.write(
                f"  Actual: {actual} -> Predicted: {predicted} "
                f"(Confidence: {conf:.1f}%)\n"
            )
    else:
        f.write("\nNo misclassified samples! Perfect accuracy.\n")

    f.write("\n" + "=" * 70 + "\n")
    f.write("  END OF REPORT\n")
    f.write("=" * 70 + "\n")

print(f"Text report saved: {report_path}")


# -----------------------------------------------
# Confusion Matrix Heatmap
# -----------------------------------------------

cm = confusion_matrix(y_test, y_pred, labels=classes)

fig, ax = plt.subplots(figsize=(22, 18))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=classes,
    yticklabels=classes,
    ax=ax,
    linewidths=0.5,
    linecolor="gray"
)
ax.set_xlabel("Predicted Disease", fontsize=14, fontweight="bold")
ax.set_ylabel("Actual Disease", fontsize=14, fontweight="bold")
ax.set_title(
    f"Confusion Matrix - Disease Prediction Model\n"
    f"Overall Accuracy: {accuracy * 100:.2f}%",
    fontsize=16,
    fontweight="bold"
)
plt.xticks(rotation=90, fontsize=8)
plt.yticks(rotation=0, fontsize=8)
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
print("Confusion matrix saved: confusion_matrix.png")


# -----------------------------------------------
# Per-Disease Accuracy Bar Chart
# -----------------------------------------------

diseases = sorted(y_test.unique())
disease_acc = []
for d in diseases:
    mask = y_test == d
    correct = (y_pred[mask] == y_test[mask]).sum()
    total = mask.sum()
    disease_acc.append((d, correct / total * 100))

disease_names = [x[0] for x in disease_acc]
acc_values = [x[1] for x in disease_acc]

fig2, ax2 = plt.subplots(figsize=(18, 8))
colors = ["#2ecc71" if a == 100 else "#e74c3c" for a in acc_values]
bars = ax2.bar(range(len(disease_names)), acc_values, color=colors)
ax2.set_xticks(range(len(disease_names)))
ax2.set_xticklabels(disease_names, rotation=90, fontsize=8)
ax2.set_ylabel("Accuracy (%)", fontsize=12, fontweight="bold")
ax2.set_title(
    "Per-Disease Prediction Accuracy",
    fontsize=14,
    fontweight="bold"
)
ax2.set_ylim(0, 110)
ax2.axhline(y=100, color="gray", linestyle="--", alpha=0.5)

for bar, val in zip(bars, acc_values):
    ax2.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        f"{val:.0f}%",
        ha="center",
        fontsize=7
    )

plt.tight_layout()
plt.savefig("disease_accuracy_chart.png", dpi=150, bbox_inches="tight")
print("Disease accuracy chart saved: disease_accuracy_chart.png")

print("\nAll reports generated successfully!")
