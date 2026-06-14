import pandas as pd

# --- HYPERPARAMETERS ---
FILE_1 = "nn.csv"
FILE_2 = "synthetic_ctgan.csv"
OUTPUT_FILE = "mix.csv"

# Ratios can go above 1.0 (100%).
# For example, 0.7 and 0.7 will combine to make a dataset that is 140% of the base size.
RATIO_1 = 1.0
RATIO_2 = 0.8
# -----------------------

# 1. Load the two datasets
df1 = pd.read_csv(FILE_1)
df2 = pd.read_csv(FILE_2)

# 2. Determine base target size (using Dataset 1's size as the base 100% reference)
base_size = len(df1)

rows_to_pick_1 = int(base_size * RATIO_1)
rows_to_pick_2 = int(base_size * RATIO_2)

# 3. Sample the datasets
# We use replace=True to allow sampling more rows than exist if ratios demand it
sampled_df1 = df1.sample(n=rows_to_pick_1, replace=True, random_state=42)
sampled_df2 = df2.sample(n=rows_to_pick_2, replace=True, random_state=42)

# 4. Combine and shuffle
combined_df = pd.concat([sampled_df1, sampled_df2], ignore_index=True)
combined_df = combined_df.sample(frac=1.0, random_state=42).reset_index(drop=True)

# 5. Save to CSV
combined_df.to_csv(OUTPUT_FILE, index=False)

print(f"Successfully combined!")
print(f"Dataset 1 rows used: {rows_to_pick_1} (Ratio: {RATIO_1})")
print(f"Dataset 2 rows used: {rows_to_pick_2} (Ratio: {RATIO_2})")
print(f"Total rows in new dataset: {len(combined_df)} ({(RATIO_1 + RATIO_2)*100}% of base size)")
print(f"Saved as: {OUTPUT_FILE}")

