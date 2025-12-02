"""
Fraud Detection with Random Forest using Online Learning Simulation

This script simulates *online learning* on the Credit Card Fraud dataset.
The data is sorted by time, split into sequential slices, and the model 
is trained on past slices while tested on the next slice — similar to a 
real-world streaming fraud detection system.

Key techniques used:
- Random Forest classifier
- SMOTE to handle class imbalance
- Time-based sequential training/testing
- Performance evaluation using Recall and ROC AUC
- Visualization of performance over time
"""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load Dataset
print("Starting Fraud Detection Online Learning Simulation...")

try:
    data = pd.read_csv("creditcard.csv")
    print("Data successfully loaded.")
except Exception as e:
    print(f"ERROR: Cannot load dataset. Reason: {e}")
    exit()

# Sort by time to simulate real-time transaction flow
data = data.sort_values(by="Time").reset_index(drop=True)

# Features and target
X = data.drop("Class", axis=1)
y = data["Class"]


# 2. Prepare Sequential Slices for Online Learning
SPLIT_RATIO = 0.8  # Use 80% of data
split_index = int(len(data) * SPLIT_RATIO)
data_sequence = data.iloc[:split_index]

N_SLICES = 4  # Number of sequential learning stages
slice_size = len(data_sequence) // N_SLICES

print(f"\n--- Online Learning Simulation: {N_SLICES} stages ---")

results = []


# 3. Iterate Through Online Learning Stages
for i in range(N_SLICES - 1):
    print(f"Stage {i+1}")

    # Training data (past slice)
    train_slice = data_sequence.iloc[i * slice_size : (i + 1) * slice_size]
    X_train = train_slice.drop("Class", axis=1)
    y_train = train_slice["Class"]

    # Handle imbalance using SMOTE
    sm = SMOTE(random_state=42)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

    # Testing data (future slice)
    test_slice = data_sequence.iloc[(i + 1) * slice_size : (i + 2) * slice_size]
    X_test = test_slice.drop("Class", axis=1)
    y_test = test_slice["Class"]

    # Train Random Forest
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train_res, y_train_res)

    # Predictions
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # Metrics
    recall = classification_report(y_test, y_pred, output_dict=True)["1"]["recall"]
    roc_auc = roc_auc_score(y_test, y_proba)

    # Save results
    results.append({
        "Stage": i + 1,
        "Start_Time": test_slice["Time"].min(),
        "End_Time": test_slice["Time"].max(),
        "Recall_Fraud": recall,
        "ROC_AUC": roc_auc,
    })

    print(f"   ✔ Recall (Fraud): {recall:.4f} | ROC AUC: {roc_auc:.4f}")

# Convert results to DataFrame
results_df = pd.DataFrame(results)
print("Online Learning Results:")
print(results_df)

# 4. Visualization
print("Generating Performance Plots...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Model Performance Over Time (Online Learning)", fontsize=16)

# Recall plot
sns.lineplot(data=results_df, x="Stage", y="Recall_Fraud", marker="o", ax=axes[0])
axes[0].set_title("Recall over Stages")
axes[0].set_xlabel("Stage")
axes[0].set_ylabel("Recall (Fraud Class)")
axes[0].grid(True, linestyle="--", alpha=0.6)

# ROC AUC plot
sns.lineplot(data=results_df, x="Stage", y="ROC_AUC", marker="o", ax=axes[1])
axes[1].set_title("ROC AUC over Stages")
axes[1].set_xlabel("Stage")
axes[1].set_ylabel("ROC AUC Score")
axes[1].grid(True, linestyle="--", alpha=0.6)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()

print("Simulation Completed.")