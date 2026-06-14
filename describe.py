import pandas as pd

original = pd.read_csv("nn.csv")
ctg = pd.read_csv("synthetic_ctgan.csv")
tddpm = pd.read_csv("synthetic_data_taddpm.csv")
diff = pd.read_csv("d3s2.csv")   

print("----ORIGINAL----")
print(original.describe())
print("----CTG----")
print(ctg.describe())
print("----TDDPM----")
print(tddpm.describe())
print("----DIFF----")
print(diff.describe())