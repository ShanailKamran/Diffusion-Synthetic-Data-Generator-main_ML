import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def compare_mirrored(file1, file2):
    df1 = pd.read_csv(file1)
    df2 = pd.read_csv(file2)

    # Normalize column names (df1 is source of truth)
    df1.columns = df1.columns.str.strip().str.lower()
    df2.columns = df2.columns.str.strip().str.lower()

    # Ensure same number of columns
    if df1.shape[1] != df2.shape[1]:
        print("⚠️ Column count mismatch — cannot align by index safely")
        return

    numeric_cols = []

    # Convert both datasets column-wise using index
    for i in range(df1.shape[1]):
        col_name = df1.columns[i]

        df1.iloc[:, i] = pd.to_numeric(df1.iloc[:, i], errors='coerce')
        df2.iloc[:, i] = pd.to_numeric(df2.iloc[:, i], errors='coerce')

        # Keep only numeric columns
        if pd.api.types.is_numeric_dtype(df1.iloc[:, i]):
            numeric_cols.append((i, col_name))

    print("Numeric columns (by index):", [c[1] for c in numeric_cols])

    # -------------------------------
    # 1. Distribution Comparison
    # -------------------------------
    for i, col in numeric_cols:
        plt.figure()
        plt.hist(df1.iloc[:, i].dropna(), bins=30, alpha=0.5, label="D1")
        plt.hist(df2.iloc[:, i].dropna(), bins=30, alpha=0.5, label="D2")
        plt.title(f"Distribution: {col}")
        plt.legend()
        plt.show()

    # -------------------------------
    # 2. Boxplots (Outliers)
    # -------------------------------
    for i, col in numeric_cols:
        plt.figure()
        plt.boxplot([df1.iloc[:, i].dropna(), df2.iloc[:, i].dropna()])
        plt.xticks([1, 2], ["D1", "D2"])
        plt.title(f"Outliers: {col}")
        plt.show()

    # -------------------------------
    # 3. Correlation Matrices
    # -------------------------------
    d1_numeric = pd.DataFrame({
        col: df1.iloc[:, i] for i, col in numeric_cols
    })

    d2_numeric = pd.DataFrame({
        col: df2.iloc[:, i] for i, col in numeric_cols
    })

    if d1_numeric.shape[1] == 0:
        print("⚠️ No numeric columns available for correlation")
        return

    corr1 = d1_numeric.corr()
    corr2 = d2_numeric.corr()
    corr_diff = corr1 - corr2

    plt.figure()
    plt.imshow(corr1)
    plt.title("Correlation - Dataset 1")
    plt.colorbar()
    plt.xticks(range(len(corr1.columns)), corr1.columns, rotation=90)
    plt.yticks(range(len(corr1.columns)), corr1.columns)
    plt.show()

    plt.figure()
    plt.imshow(corr2)
    plt.title("Correlation - Dataset 2")
    plt.colorbar()
    plt.xticks(range(len(corr2.columns)), corr2.columns, rotation=90)
    plt.yticks(range(len(corr2.columns)), corr2.columns)
    plt.show()

    plt.figure()
    plt.imshow(corr_diff)
    plt.title("Correlation Difference (D1 - D2)")
    plt.colorbar()
    plt.xticks(range(len(corr_diff.columns)), corr_diff.columns, rotation=90)
    plt.yticks(range(len(corr_diff.columns)), corr_diff.columns)
    plt.show()

    # -------------------------------
    # 4. Outlier Counts (IQR)
    # -------------------------------
    print("\n===== OUTLIER COUNTS =====")
    for i, col in numeric_cols:
        def count_outliers(series):
            Q1 = series.quantile(0.25)
            Q3 = series.quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            return ((series < lower) | (series > upper)).sum()

        o1 = count_outliers(df1.iloc[:, i])
        o2 = count_outliers(df2.iloc[:, i])

        print(f"{col}: D1={o1}, D2={o2}")

# Usage
compare_mirrored("nn.csv", "synthetic_data_taddpm.csv")
