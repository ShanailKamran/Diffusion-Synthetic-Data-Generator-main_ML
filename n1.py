import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from catboost import CatBoostClassifier

# --- DATASET CONFIGURATION ---
REAL_DATA_FILE = "nn.csv"
SYNTH_DATA_FILE = "nnn.csv"
TEST_ON_REAL_ONLY = False  # True to test purely on real data; False to test on mixed data
TEST_SIZE_FRAC = 0.20
SYNTH_RATIO = 0.1         # Fraction of real data size to use from synthetic data (e.g., 1.0 = 100%)
# -----------------------------

print(f"Loading real dataset from: {REAL_DATA_FILE}")
print(f"Loading synthetic dataset from: {SYNTH_DATA_FILE}")

def load_and_preprocess(file_path):
    if file_path.endswith('.csv'):
        df = pd.read_csv(file_path)
    else:
        df = pd.read_excel(file_path)
    df.columns = ["P","v","Lt_um","h_um","d_um","Density_percent"]

    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)

    Lt_mm = df["Lt_um"] / 1000
    h_mm  = df["h_um"]  / 1000
    d_mm  = df["d_um"]  / 1000

    df["VED"]   = df["P"] / (df["v"] * Lt_mm * h_mm)
    df["Lt_h"]  = df["Lt_um"] / df["h_um"]
    df["PD"]    = df["P"] / (df["v"] * d_mm)
    df["Lt_d"]  = df["Lt_um"] / df["d_um"]

    df["class"] = (df["Density_percent"] >= 99).astype(int)
    return df

df_real = load_and_preprocess(REAL_DATA_FILE)
df_syn_full = load_and_preprocess(SYNTH_DATA_FILE)

# Sample synthetic data based on real data size and ratio
num_synth_samples = int(len(df_real) * SYNTH_RATIO)
df_syn = df_syn_full.sample(n=num_synth_samples, replace=(num_synth_samples > len(df_syn_full)), random_state=42).reset_index(drop=True)

features = ["VED", "Lt_h", "PD", "Lt_d"]

print("Real rows:", len(df_real))
print(f"Synthetic rows (sampled {SYNTH_RATIO*100}% of real size):", len(df_syn))

X_real = df_real[features].values
y_real = df_real["class"].values

X_syn = df_syn[features].values
y_syn = df_syn["class"].values

if TEST_ON_REAL_ONLY:
    X_train_real, X_test, y_train_real, y_test = train_test_split(
        X_real, y_real, test_size=TEST_SIZE_FRAC, stratify=y_real, random_state=32
    )
    
    X_train = np.vstack((X_train_real, X_syn))
    y_train = np.concatenate((y_train_real, y_syn))
    
    # Shuffle training data
    shuffle_idx = np.random.RandomState(32).permutation(len(X_train))
    X_train = X_train[shuffle_idx]
    y_train = y_train[shuffle_idx]
    
    # For recreation later
    df_test_source = df_real
else:
    X_combined = np.vstack((X_real, X_syn))
    y_combined = np.concatenate((y_real, y_syn))
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_combined, y_combined, test_size=TEST_SIZE_FRAC, stratify=y_combined, random_state=32
    )
    
    df_test_source = pd.concat([df_real, df_syn], ignore_index=True)

print("Training samples:", len(y_train))
print("Testing samples:", len(y_test))
global_model = CatBoostClassifier(
    iterations=3500,
    depth=8,
    learning_rate=0.007,
    loss_function="Logloss",
    eval_metric="F1",
    auto_class_weights="Balanced",
    random_seed=42,
    verbose=False
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cv_scores = cross_val_score(
    global_model,
    X_train,
    y_train,
    cv=cv,
    scoring="f1"
)

print("TRAINING CV F1 SCORE:", cv_scores.mean())
global_model.fit(X_train, y_train)
# ----------------------------------
# PREDICTION & THRESHOLD OPTIMIZATION
# ----------------------------------

y_prob = global_model.predict_proba(X_test)[:, 1]

thresholds = np.linspace(0.4, 0.6, 21)

best_threshold = 0.5
best_f1 = 0.0

for t in thresholds:
    y_tmp = (y_prob >= t).astype(int)
    f1 = f1_score(y_test, y_tmp)
    if f1 > best_f1:
        best_f1 = f1
        best_threshold = t

y_pred = (y_prob >= best_threshold).astype(int)

# ----------------------------------
# METRICS
# ----------------------------------

accuracy = accuracy_score(y_test, y_pred)
conf_mat = confusion_matrix(y_test, y_pred)
class_report_dict = classification_report(y_test, y_pred, output_dict=True)
class_report_text = classification_report(y_test, y_pred)

print(f"BEST THRESHOLD : {best_threshold:.3f}")
print(f"TEST ACCURACY  : {accuracy:.4f}")
print("\nCONFUSION MATRIX:\n", conf_mat)
print("\nCLASSIFICATION REPORT:\n", class_report_text)

# ----------------------------------
# SAFE RECONSTRUCTION OF TEST DATA
# (GUARANTEED LENGTH MATCH)
# ----------------------------------

# Reconstruct test dataframe row-by-row in correct order
rows = []
X_all = df_test_source[features].values

for row in X_test:
    idx = np.where((X_all == row).all(axis=1))[0][0]
    rows.append(df_test_source.iloc[idx])

results_df = pd.DataFrame(rows).reset_index(drop=True)

# ----------------------------------
# ADD PREDICTIONS (LENGTHS NOW MATCH)
# ----------------------------------

results_df = results_df.loc[:, [
    "P", "v", "Lt_um", "h_um", "d_um", "Density_percent"
]]

results_df["True_Class"] = y_test
results_df["Predicted_Probability"] = y_prob
results_df["Predicted_Class"] = y_pred
results_df["Correct_Prediction"] = (y_test == y_pred).astype(int)

# ----------------------------------
# SAVE TO EXCEL
# ----------------------------------

summary_df = pd.DataFrame({
    "Metric": ["Accuracy", "Best_Threshold", "Best_F1"],
    "Value":  [accuracy, best_threshold, best_f1]
})

report_df = pd.DataFrame(class_report_dict).transpose()

output_file = "CatBoost_Holdout20_FullResults.xlsx"

with pd.ExcelWriter(output_file) as writer:
    results_df.to_excel(writer, sheet_name="Predictions", index=False)
    summary_df.to_excel(writer, sheet_name="Summary_Metrics", index=False)
    report_df.to_excel(writer, sheet_name="Classification_Report")

print(f"\nResults successfully saved to: {output_file}")

global_model.save_model("density_classifier_99.cbm")
# ----------------------------------
# PERFORMANCE VISUALIZATION
# ----------------------------------

import matplotlib.pyplot as plt

training_f1 = cv_scores.mean()
test_accuracy = accuracy
test_f1 = best_f1

metrics = ["Training CV F1", "Test Accuracy", "Test F1"]
values = [training_f1, test_accuracy, test_f1]

plt.figure(figsize=(7,5))

bars = plt.bar(metrics, values)

plt.ylim(0,1)
plt.ylabel("Score")
plt.title("CatBoost Model Performance Comparison")

# Display values on bars
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2,
             height + 0.02,
             f"{height:.3f}",
             ha='center')

plt.grid(axis='y', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()
# ----------------------------------
# FEATURE IMPORTANCE ANALYSIS
# ----------------------------------

import matplotlib.pyplot as plt

# Get feature importance values from CatBoost
importance = global_model.get_feature_importance()

# Create dataframe for visualization
feature_importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importance
})

# Sort features by importance
feature_importance_df = feature_importance_df.sort_values(
    by="Importance",
    ascending=True
)

# Plot
plt.figure(figsize=(7,5))
plt.barh(
    feature_importance_df["Feature"],
    feature_importance_df["Importance"]
)

plt.xlabel("Importance Score")
plt.title("CatBoost Feature Importance")
plt.grid(axis="x", linestyle="--", alpha=0.6)

plt.tight_layout()
plt.show()
# ----------------------------------
# CATBOOST REGRESSION STYLE PERFORMANCE PLOTS
# ----------------------------------

import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
from sklearn.model_selection import cross_val_predict

# Predictions for training data
y_train_pred = global_model.predict(X_train)

# Predictions for test data
y_test_pred = global_model.predict(X_test)

# Cross-validated predictions (acts like validation)
y_val_pred = cross_val_predict(global_model, X_train, y_train, cv=5)

# Combine all data
y_all = np.concatenate([y_train, y_test])
y_all_pred = np.concatenate([y_train_pred, y_test_pred])

# Compute correlation coefficients
R_train = np.corrcoef(y_train, y_train_pred)[0,1]
R_val   = np.corrcoef(y_train, y_val_pred)[0,1]
R_test  = np.corrcoef(y_test, y_test_pred)[0,1]
R_all   = np.corrcoef(y_all, y_all_pred)[0,1]

fig, axs = plt.subplots(2,2, figsize=(10,8))

def plot_regression(ax, y_true, y_pred, title, color):
    
    ax.scatter(y_true, y_pred, facecolors='none', edgecolors='k')
    
    # Fit regression line
    m, b = np.polyfit(y_true, y_pred, 1)
    ax.plot(y_true, m*y_true + b, color=color)
    
    # Ideal line
    ax.plot([min(y_true), max(y_true)],
            [min(y_true), max(y_true)],
            'k--')
    
    ax.set_xlabel("Target")
    ax.set_ylabel("Output")
    ax.set_title(title)

# Training plot
plot_regression(
    axs[0,0],
    y_train,
    y_train_pred,
    f"Training: R={R_train:.4f}",
    "blue"
)

# Validation plot
plot_regression(
    axs[0,1],
    y_train,
    y_val_pred,
    f"Validation: R={R_val:.4f}",
    "green"
)

# Test plot
plot_regression(
    axs[1,0],
    y_test,
    y_test_pred,
    f"Test: R={R_test:.4f}",
    "red"
)

# All data plot
plot_regression(
    axs[1,1],
    y_all,
    y_all_pred,
    f"All: R={R_all:.4f}",
    "gray"
)

plt.tight_layout()
plt.show()