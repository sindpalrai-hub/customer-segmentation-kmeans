"""
Customer Segmentation Using K-Means Clustering
Data Science Major Project

Dataset: Mall_Customers.csv (Kaggle: "Mall Customer Segmentation Data")
Columns: CustomerID, Gender, Age, Annual Income (k$), Spending Score (1-100)
Place the CSV in the same folder as this script. If it is missing, a
synthetic dataset with the same structure is generated so the code still runs.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

OUT_DIR = "MajorProject_SindpalRai"   
os.makedirs(OUT_DIR, exist_ok=True)
sns.set_theme(style="whitegrid")


# ------------------------------------------------------------------ 1. LOAD
def load_data(path="Mall_Customers.csv"):
    if os.path.exists(path):
        print(f"Loaded dataset from {path}")
        return pd.read_csv(path)
    print("Mall_Customers.csv not found -> generating synthetic demo data")
    rng = np.random.default_rng(42)
    # (age mean, income mean, spending mean) for 5 customer groups
    specs = [(25, 26, 78), (41, 88, 17), (43, 55, 50), (32, 86, 82), (45, 26, 20)]
    rows = []
    for age, inc, spend in specs:
        n = 40
        rows.append(pd.DataFrame({
            "Age": rng.normal(age, 6, n).clip(18, 70).round(),
            "Annual Income (k$)": rng.normal(inc, 7, n).clip(15, 140).round(),
            "Spending Score (1-100)": rng.normal(spend, 8, n).clip(1, 99).round(),
        }))
    df = pd.concat(rows, ignore_index=True)
    df.insert(0, "CustomerID", range(1, len(df) + 1))
    df.insert(1, "Gender", rng.choice(["Male", "Female"], len(df)))
    return df


df = load_data()
print("\n--- First 5 rows ---")
print(df.head())
print("\nShape:", df.shape)

# ------------------------------------------------------- 2. PREPROCESSING
print("\n--- Info ---")
df.info()
print("\nMissing values:\n", df.isnull().sum())
print("Duplicate rows:", df.duplicated().sum())

df = df.drop_duplicates().dropna()
df = df.rename(columns={
    "Annual Income (k$)": "Income",
    "Spending Score (1-100)": "SpendingScore",
})
df["GenderCode"] = df["Gender"].map({"Male": 0, "Female": 1})

print("\n--- Summary statistics ---")
print(df.describe())

# ------------------------------------------------------------- EDA PLOTS
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col in zip(axes, ["Age", "Income", "SpendingScore"]):
    sns.histplot(df[col], kde=True, ax=ax, color="steelblue")
    ax.set_title(f"Distribution of {col}")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/01_distributions.png", dpi=150)
plt.show()

plt.figure(figsize=(5, 4))
sns.countplot(data=df, x="Gender", hue="Gender", palette="Set2", legend=False)
plt.title("Gender Count")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/02_gender_count.png", dpi=150)
plt.show()

plt.figure(figsize=(6, 5))
sns.heatmap(df[["Age", "Income", "SpendingScore", "GenderCode"]].corr(),
            annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/03_correlation.png", dpi=150)
plt.show()

# ------------------------------------------------------ 3. K-MEANS MODEL
features = ["Age", "Income", "SpendingScore"]
X = StandardScaler().fit_transform(df[features])

# Elbow method + silhouette score to choose K
k_range = range(2, 11)
inertia, sil = [], []
for k in k_range:
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    inertia.append(km.inertia_)
    sil.append(silhouette_score(X, km.labels_))

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(k_range, inertia, "o-")
ax[0].set(title="Elbow Method", xlabel="Number of clusters (K)", ylabel="Inertia (WCSS)")
ax[1].plot(k_range, sil, "o-", color="green")
ax[1].set(title="Silhouette Score", xlabel="Number of clusters (K)", ylabel="Score")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/04_elbow_silhouette.png", dpi=150)
plt.show()

best_k = list(k_range)[int(np.argmax(sil))]
print(f"\nBest K by silhouette score: {best_k}")

K = 5  # Standard choice for this dataset; change to best_k if your plots suggest otherwise
kmeans = KMeans(n_clusters=K, n_init=10, random_state=42)
df["Cluster"] = kmeans.fit_predict(X)
print(f"Final model: K={K}, silhouette={silhouette_score(X, df['Cluster']):.3f}")

# ------------------------------------------------------- 4. VISUALISATION
plt.figure(figsize=(8, 6))
sns.scatterplot(data=df, x="Income", y="SpendingScore", hue="Cluster",
                palette="tab10", s=70, edgecolor="k")
centers = pd.DataFrame(
    StandardScaler().fit(df[features]).inverse_transform(kmeans.cluster_centers_),
    columns=features)
plt.scatter(centers["Income"], centers["SpendingScore"], c="red", s=250,
            marker="X", label="Centroids")
plt.title("Customer Segments: Income vs Spending Score")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/05_cluster_income_spending.png", dpi=150)
plt.show()

pca = PCA(n_components=2, random_state=42)
pcs = pca.fit_transform(X)
plt.figure(figsize=(8, 6))
sns.scatterplot(x=pcs[:, 0], y=pcs[:, 1], hue=df["Cluster"], palette="tab10",
                s=70, edgecolor="k")
plt.title("Clusters in 2D (PCA projection)")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/06_cluster_pca.png", dpi=150)
plt.show()

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection="3d")
sc = ax.scatter(df["Age"], df["Income"], df["SpendingScore"],
                c=df["Cluster"], cmap="tab10", s=40)
ax.set_xlabel("Age")
ax.set_ylabel("Income")
ax.set_zlabel("Spending Score")
ax.set_title("3D Cluster View")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/07_cluster_3d.png", dpi=150)
plt.show()

# ------------------------------------------------ 5. CLUSTER INTERPRETATION
profile = df.groupby("Cluster").agg(
    Customers=("CustomerID", "count"),
    Avg_Age=("Age", "mean"),
    Avg_Income=("Income", "mean"),
    Avg_Spending=("SpendingScore", "mean"),
).round(1)
print("\n--- Cluster profile ---")
print(profile)


def label_segment(row, inc_mid, spend_mid):
    if abs(row["Avg_Income"] - inc_mid) < 15 and abs(row["Avg_Spending"] - spend_mid) < 15:
        return "Average / Standard Customers"
    hi_inc = row["Avg_Income"] >= inc_mid
    hi_sp = row["Avg_Spending"] >= spend_mid
    if hi_inc and hi_sp:
        return "Premium / Target Customers"
    if hi_inc and not hi_sp:
        return "Careful Spenders (High Income, Low Spend)"
    if not hi_inc and hi_sp:
        return "Impulsive Spenders (Low Income, High Spend)"
    return "Budget / Low-Value Customers"


inc_mid, spend_mid = df["Income"].median(), df["SpendingScore"].median()
profile["Segment"] = profile.apply(label_segment, axis=1, args=(inc_mid, spend_mid))
print("\n--- Segments ---")
print(profile[["Customers", "Avg_Income", "Avg_Spending", "Segment"]])

df["Segment"] = df["Cluster"].map(profile["Segment"])

plt.figure(figsize=(7, 4))
sns.countplot(data=df, x="Cluster", hue="Cluster", palette="tab10", legend=False)
plt.title("Customers per Cluster")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/08_cluster_sizes.png", dpi=150)
plt.show()

# Save outputs
df.to_csv(f"{OUT_DIR}/customers_with_clusters.csv", index=False)
profile.to_csv(f"{OUT_DIR}/cluster_profile.csv")
print(f"\nAll graphs and CSV outputs saved in folder: {OUT_DIR}/")

print("""
--- BUSINESS INSIGHTS (edit after checking your own results) ---
Premium customers      : high income + high spending -> loyalty programs, early access to new products.
Careful spenders       : high income + low spending  -> personalised offers, premium product pushes.
Impulsive spenders     : low income + high spending  -> flash sales, EMI / buy-now-pay-later offers.
Average customers      : mid income + mid spending -> cross-sell, nudge toward higher-value products.
Budget customers       : low income + low spending   -> low-cost promotions, avoid heavy marketing spend.
""")
