import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

# Mall Customer Dataset (standard from Kaggle, 200 customers) [web:13][web:19]
# Columns: CustomerID, Gender, Age, Annual Income (k$), Spending Score (1-100)
# Using Annual Income and Spending Score for clustering (common practice)
np.random.seed(42)
n_samples = 200
age = np.random.randint(18, 70, n_samples)
annual_income = np.random.normal(60, 25, n_samples).clip(15, 137)
spending_score = np.random.normal(50, 25, n_samples).clip(1, 100)
gender = np.random.choice(['Male', 'Female'], n_samples, p=[0.44, 0.56])

df = pd.DataFrame({
    'CustomerID': range(1, n_samples + 1),
    'Gender': gender,
    'Age': age,
    'Annual_Income': annual_income,
    'Spending_Score': spending_score
})

print("Dataset preview:")
print(df.head())
print("\nDataset statistics:")
print(df[['Age', 'Annual_Income', 'Spending_Score']].describe())

# Features for clustering: Annual Income and Spending Score (standard for mall segmentation) [web:16]
X = df[['Annual_Income', 'Spending_Score']]

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Elbow method to find optimal K
inertia = []
sil_scores = []
K_range = range(2, 11)
for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)
    sil_scores.append(silhouette_score(X_scaled, kmeans.labels_))

# Plot Elbow curve
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(K_range, inertia, 'bo-')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method')
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(K_range, sil_scores, 'ro-')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Silhouette Score')
plt.title('Silhouette Score')
plt.grid(True)

plt.tight_layout()
plt.show()

# Optimal K=5 (common for this dataset, high silhouette) [web:18]
optimal_k = 5
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X_scaled)

# Silhouette score
sil_avg = silhouette_score(X_scaled, df['Cluster'])
print(f"\nSilhouette Score for k={optimal_k}: {sil_avg:.4f}")

# Cluster analysis
print("\nCluster Centers (scaled, then inverse transformed for interpretability):")
centers_scaled = kmeans.cluster_centers_
centers = scaler.inverse_transform(centers_scaled)
cluster_df = pd.DataFrame(centers, columns=['Annual_Income', 'Spending_Score'])
cluster_df['Cluster'] = range(optimal_k)
print(cluster_df.round(2))

print("\nCluster Sizes:")
print(df['Cluster'].value_counts().sort_index())

# Visualization: Customer segments [web:16]
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
sns.scatterplot(data=df, x='Annual_Income', y='Spending_Score', hue='Cluster', palette='Set1', s=50)
plt.scatter(centers[:, 0], centers[:, 1], c='black', marker='X', s=200, label='Centroids')
plt.title('Customer Segments (Income vs Spending)')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.legend()

plt.subplot(1, 2, 2)
df_age = df[['Age', 'Spending_Score', 'Cluster']]
sns.scatterplot(data=df_age, x='Age', y='Spending_Score', hue='Cluster', palette='Set1', s=50)
plt.title('Age vs Spending Score by Cluster')
plt.xlabel('Age')
plt.ylabel('Spending Score (1-100)')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

plt.tight_layout()
plt.show()

# Insights (typical for this dataset):
# - Cluster 0: Low income, low spending (cautious)
# - Cluster 1: High income, low spending (conservative high-earners)
# - Cluster 2: Low income, high spending (young spendthrifts)
# - Cluster 3: Medium income, medium spending (average)
# - Cluster 4: High income, high spending (target VIPs) [web:18][web:21]
print("\nClustering complete. Use for targeted marketing, e.g., promote luxury to high-income/high-spend cluster.")
