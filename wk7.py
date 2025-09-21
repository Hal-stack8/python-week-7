# Task 1: Load and Explore the Dataset
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Error handling during dataset loading
try:
    iris = load_iris(as_frame=True)
    df = iris.frame  # iris dataset already comes as a dataframe
    print("Dataset loaded successfully!")
except Exception as e:
    print("Error loading dataset:", e)

# Display first few rows
print("\nFirst 5 rows of the dataset:")
print(df.head())

# Check data types and missing values
print("\nDataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# Clean the dataset (if missing values existed, here we drop them)
df = df.dropna()


# =========================
# Task 2: Basic Data Analysis
# =========================

# Basic statistics
print("\nBasic Statistics:")
print(df.describe())

# Grouping: mean petal length per species
grouped = df.groupby("target")["petal length (cm)"].mean()
print("\nMean petal length per species:")
print(grouped)

# Mapping target values to species names for clarity
df["species"] = df["target"].map({i: name for i, name in enumerate(iris.target_names)})

# Interesting finding (example)
print("\nObservation: Setosa species generally has the smallest petal length mean, while Virginica has the largest.")


# =========================
# Task 3: Data Visualization
# =========================

# Set seaborn style
sns.set(style="whitegrid")

# 1. Line chart (using sepal length as a pseudo "time-series")
plt.figure(figsize=(8,5))
plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length")
plt.title("Trend of Sepal Length across Samples")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# 2. Bar chart - average petal length per species
plt.figure(figsize=(8,5))
sns.barplot(x="species", y="petal length (cm)", data=df, ci=None)
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Petal Length (cm)")
plt.show()

# 3. Histogram - distribution of sepal width
plt.figure(figsize=(8,5))
plt.hist(df["sepal width (cm)"], bins=15, color="skyblue", edgecolor="black")
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter plot - Sepal length vs Petal length
plt.figure(figsize=(8,5))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df)
plt.title("Sepal Length vs Petal Length by Species")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()


