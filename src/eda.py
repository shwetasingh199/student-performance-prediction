import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_parquet("data/processed/student_data.parquet")

print("Summary Statistics:\n", df.describe())

# Correlation
plt.figure()
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Feature Correlation")
plt.savefig("outputs/plots/correlation.png")

# Distribution
df.hist(figsize=(10, 8))
plt.savefig("outputs/plots/distributions.png")

print("EDA completed. Plots saved.")