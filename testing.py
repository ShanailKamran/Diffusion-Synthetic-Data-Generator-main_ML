import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
)
from sklearn.preprocessing import LabelEncoder, StandardScaler
import warnings
warnings.filterwarnings('ignore')

# ── Configuration ─────────────────────────────────────────────────────────────

DATASET_A_PATH      = 'final.csv'              # real data  — always used at 100%
DATASET_B_PATH      = 'd3s2.csv'    # synthetic  — blended in at x%
OUTPUT_CSV          = 'rrd2.csv'
BLEND_RATIO_X       =               80      # x% of Dataset B rows to add on top of Dataset A

TARGET_COLUMN       = 'diagnosis'                 # label column name

N_RUNS              = 10        # how many times each model is trained & tested

TEST_SIZE           = 0.20      # fraction held out for testing each run
TEST_ON_REAL_ONLY   = True      # True = test purely on real data. False = test on mixed (real+synthetic) data
RANDOM_SEED         = 42        # base seed; each run increments this by 1

# ── Per-model hyperparameters ─────────────────────────────────────────────────

LR_C                = 1.0
LR_MAX_ITER         = 1000
LR_SOLVER           = 'lbfgs'

SVM_C               = 1.0
SVM_KERNEL          = 'rbf'

RF_N_ESTIMATORS     = 100
RF_MAX_DEPTH        = None
RF_MIN_SAMPLES_SPLIT= 2

XGB_N_ESTIMATORS    = 100
XGB_LEARNING_RATE   = 0.1
XGB_MAX_DEPTH       = 6
XGB_SUBSAMPLE       = 0.8

LGBM_N_ESTIMATORS   = 100
LGBM_LEARNING_RATE  = 0.1
LGBM_MAX_DEPTH      = -1        # -1 = unlimited
LGBM_NUM_LEAVES     = 31

# ── Helpers ───────────────────────────────────────────────────────────────────

def encode_dataframe(df, target_col):
    """Label-encode all object/bool columns; returns df + fitted encoders dict."""
    df = df.copy()
    encoders = {}
    for col in df.columns:
        if df[col].dtype == object or df[col].dtype.name == 'bool':
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
    return df, encoders


def compute_metrics(y_true, y_pred, y_prob, multiclass):
    """Return dict of all five metrics."""
    avg = 'weighted' if multiclass else 'binary'
    auc = roc_auc_score(
        y_true,
        y_prob if multiclass else y_prob[:, 1],
        multi_class='ovr' if multiclass else 'raise',
        average='macro' if multiclass else None,
    )
    return {
        'Accuracy' : round(accuracy_score(y_true, y_pred),  4),
        'F1 Score' : round(f1_score(y_true, y_pred, average=avg, zero_division=0), 4),
        'Precision': round(precision_score(y_true, y_pred, average=avg, zero_division=0), 4),
        'Recall'   : round(recall_score(y_true, y_pred, average=avg, zero_division=0), 4),
        'AUC-ROC'  : round(auc, 4),
    }


def make_models(seed):
    """Instantiate all five models with current seed."""
    return {
        'Logistic Regression': LogisticRegression(
            C=LR_C, max_iter=LR_MAX_ITER, solver=LR_SOLVER,
            random_state=seed
        ),
        'SVM': SVC(
            C=SVM_C, kernel=SVM_KERNEL,
            probability=True, random_state=seed
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=RF_N_ESTIMATORS, max_depth=RF_MAX_DEPTH,
            min_samples_split=RF_MIN_SAMPLES_SPLIT, random_state=seed
        ),
        'XGBoost': XGBClassifier(
            n_estimators=XGB_N_ESTIMATORS, learning_rate=XGB_LEARNING_RATE,
            max_depth=XGB_MAX_DEPTH, subsample=XGB_SUBSAMPLE,
            random_state=seed, eval_metric='logloss',
            verbosity=0, use_label_encoder=False
        ),
        'LightGBM': LGBMClassifier(
            n_estimators=LGBM_N_ESTIMATORS, learning_rate=LGBM_LEARNING_RATE,
            max_depth=LGBM_MAX_DEPTH, num_leaves=LGBM_NUM_LEAVES,
            random_state=seed, verbose=-1
        ),
    }

# ── Load & blend datasets ─────────────────────────────────────────────────────

print(f"\n{'='*60}")
print(f"  Loading datasets")
print(f"{'='*60}")

df_a = pd.read_csv(DATASET_A_PATH)
df_b = pd.read_csv(DATASET_B_PATH)
print(f"  Dataset A : {df_a.shape[0]:>6} rows  x  {df_a.shape[1]} cols  ({DATASET_A_PATH})")
print(f"  Dataset B : {df_b.shape[0]:>6} rows  x  {df_b.shape[1]} cols  ({DATASET_B_PATH})")

n_b = int(len(df_a) * (BLEND_RATIO_X / 100))
df_b_sample = df_b.sample(n=min(n_b, len(df_b)), random_state=RANDOM_SEED)

combined = pd.concat([df_a, df_b_sample], ignore_index=True)
print(f"\n  Blend ratio  : 100% of A  +  {BLEND_RATIO_X}% of B")
print(f"  B rows used  : {len(df_b_sample)}")
print(f"  Combined     : {combined.shape[0]} rows  x  {combined.shape[1]} cols")

# ── Encode & split features / target ─────────────────────────────────────────

combined, _ = encode_dataframe(combined, TARGET_COLUMN)

# Spit back to separate real and synthetic data
len_a = len(df_a)
df_a_encoded = combined.iloc[:len_a].copy()
df_b_encoded = combined.iloc[len_a:].copy()

X_real = df_a_encoded.drop(columns=[TARGET_COLUMN])
y_real = df_a_encoded[TARGET_COLUMN]

X_syn = df_b_encoded.drop(columns=[TARGET_COLUMN])
y_syn = df_b_encoded[TARGET_COLUMN]

n_classes   = y_real.nunique()
multiclass  = n_classes > 2
print(f"\n  Target classes : {n_classes}  ({'multi-class' if multiclass else 'binary'})")

# ── Training loop ─────────────────────────────────────────────────────────────

print(f"\n{'='*60}")
print(f"  Training  —  {len(make_models(0))} models  x  {N_RUNS} runs")
print(f"{'='*60}\n")

METRICS     = ['Accuracy', 'F1 Score', 'Precision', 'Recall', 'AUC-ROC']
all_rows    = []   # one row per (model, run)

for run in range(1, N_RUNS + 1):
    seed = RANDOM_SEED + run

    if TEST_ON_REAL_ONLY:
        # Splitting only REAL data to ensure we test strictly on real, unseen data
        X_train_real, X_test, y_train_real, y_test = train_test_split(
            X_real, y_real, test_size=TEST_SIZE, random_state=seed, stratify=y_real
        )
        
        # Adding synthetic data to the training set only
        X_train = pd.concat([X_train_real, X_syn], ignore_index=True)
        y_train = pd.concat([y_train_real, y_syn], ignore_index=True)
        
        # Optionally shuffle the combined training set
        shuffle_idx = np.random.RandomState(seed).permutation(len(X_train))
        X_train = X_train.iloc[shuffle_idx].reset_index(drop=True)
        y_train = y_train.iloc[shuffle_idx].reset_index(drop=True)
    else:
        # Splitting the mixed dataset (real + synthetic) for both training and testing
        X_combined = pd.concat([X_real, X_syn], ignore_index=True)
        y_combined = pd.concat([y_real, y_syn], ignore_index=True)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X_combined, y_combined, test_size=TEST_SIZE, random_state=seed, stratify=y_combined
        )

    # Scale for LR and SVM
    scaler          = StandardScaler()
    X_train_scaled  = scaler.fit_transform(X_train)
    X_test_scaled   = scaler.transform(X_test)

    models = make_models(seed)

    for model_name, model in models.items():
        needs_scaling = model_name in ('Logistic Regression', 'SVM')
        Xtr = X_train_scaled if needs_scaling else X_train
        Xte = X_test_scaled  if needs_scaling else X_test

        model.fit(Xtr, y_train)
        y_pred = model.predict(Xte)
        y_prob = model.predict_proba(Xte)

        metrics = compute_metrics(y_test, y_pred, y_prob, multiclass)

        row = {
            'Model'     : model_name,
            'Run'       : run,
            **metrics
        }
        all_rows.append(row)

        print(f"  Run {run:>2}/{N_RUNS}  |  {model_name:<22}  |  "
              f"Acc={metrics['Accuracy']:.4f}  "
              f"F1={metrics['F1 Score']:.4f}  "
              f"AUC={metrics['AUC-ROC']:.4f}")

# ── Build results dataframe ───────────────────────────────────────────────────

run_df = pd.DataFrame(all_rows)

# Per-run rows (already done above)
run_df['Split'] = 'Per Run'

# Average rows per model
avg_rows = []
for model_name in run_df['Model'].unique():
    subset = run_df[run_df['Model'] == model_name]
    avg_row = {
        'Model' : model_name,
        'Run'   : 'Average',
        'Split' : 'Summary',
    }
    for m in METRICS:
        avg_row[m]              = round(subset[m].mean(), 4)
        avg_row[f'{m} Std Dev'] = round(subset[m].std(),  4)
    avg_rows.append(avg_row)

avg_df = pd.DataFrame(avg_rows)

# Std dev columns only exist on avg rows — fill NaN for per-run rows
std_cols = [f'{m} Std Dev' for m in METRICS]
for col in std_cols:
    if col not in run_df.columns:
        run_df[col] = np.nan

# Final column order
col_order = ['Model', 'Run', 'Split'] + METRICS + std_cols
run_df  = run_df.reindex(columns=col_order)
avg_df  = avg_df.reindex(columns=col_order)

# Separator row for readability
sep_df  = pd.DataFrame([['─' * 20] + ['─' * 12] * (len(col_order) - 1)],
                        columns=col_order)

# Stack:  per-run block → separator → averages block
final_df = pd.concat(
    [run_df, sep_df, avg_df],
    ignore_index=True
)

# ── Save ──────────────────────────────────────────────────────────────────────

final_df.to_csv(OUTPUT_CSV, index=False)

print(f"\n{'='*60}")
print(f"  Results saved to '{OUTPUT_CSV}'")
print(f"  Total rows : {len(final_df)}  "
      f"({N_RUNS * len(make_models(0))} per-run  +  separator  +  {len(avg_rows)} averages)")
print(f"{'='*60}\n")

# ── Pretty-print summary table ────────────────────────────────────────────────

print("  AVERAGE RESULTS SUMMARY")
print(f"  {'Model':<22}  {'Accuracy':>9}  {'F1 Score':>9}  "
      f"{'Precision':>10}  {'Recall':>8}  {'AUC-ROC':>8}")
print(f"  {'-'*22}  {'-'*9}  {'-'*9}  {'-'*10}  {'-'*8}  {'-'*8}")
for _, row in avg_df.iterrows():
    print(f"  {row['Model']:<22}  "
          f"{row['Accuracy']:>9}  "
          f"{row['F1 Score']:>9}  "
          f"{row['Precision']:>10}  "
          f"{row['Recall']:>8}  "
          f"{row['AUC-ROC']:>8}")
print()