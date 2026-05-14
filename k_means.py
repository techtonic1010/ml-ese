# =========================================
# EXP 7: K-MEANS CLUSTERING
#
# Problem:
# Group customers into clusters based on:
# 1. Annual Income
# 2. Spending Score
#
# Evaluation:
# 1. Elbow Method
# 2. Cluster Visualization
# 3. Silhouette Score
# 4. Davies-Bouldin Score
# =========================================

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score
)

# =========================================
# STEP 1: CREATE DATASET
# =========================================

data = {
    "Annual_Income": [15, 16, 17, 18, 19,
                      45, 46, 47, 48, 49,
                      80, 81, 82, 83, 84],

    "Spending_Score": [39, 40, 42, 38, 41,
                       60, 62, 63, 61, 64,
                       20, 22, 19, 18, 21]
}

df = pd.DataFrame(data)

# =========================================
# STEP 2: SELECT FEATURES
# =========================================

X = df[["Annual_Income", "Spending_Score"]]

# =========================================
# STEP 3: FEATURE SCALING
# =========================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# =========================================
# STEP 4: FIND OPTIMAL K USING ELBOW METHOD
# =========================================

wcss = []

for k in range(1, 6):

    model = KMeans(
        n_clusters=k,
        random_state=42
    )

    model.fit(X_scaled)

    wcss.append(model.inertia_)

# =========================================
# STEP 5: PLOT ELBOW GRAPH
# =========================================

plt.figure(figsize=(6,4))

plt.plot(range(1, 6), wcss, marker='o')

plt.xlabel("Number of Clusters (K)")
plt.ylabel("WCSS")

plt.title("Elbow Method for Optimal K")

plt.show()

# =========================================
# STEP 6: APPLY K-MEANS WITH BEST K
# =========================================

kmeans = KMeans(
    n_clusters=3,
    random_state=42
)

clusters = kmeans.fit_predict(X_scaled)

# Add cluster labels
df["Cluster"] = clusters

# =========================================
# STEP 7: EVALUATION METRICS
# =========================================

silhouette = silhouette_score(X_scaled, clusters)

davies = davies_bouldin_score(X_scaled, clusters)

# =========================================
# STEP 8: DISPLAY RESULTS
# =========================================

print("===== K-MEANS CLUSTERING =====")

print("\nClustered Dataset:")
print(df)

print("\nSilhouette Score:")
print(silhouette)

print("\nDavies-Bouldin Score:")
print(davies)

# =========================================
# STEP 9: VISUALIZE CLUSTERS
# =========================================

plt.figure(figsize=(7,5))

plt.scatter(
    df["Annual_Income"],
    df["Spending_Score"],
    c=df["Cluster"]
)

plt.xlabel("Annual Income")
plt.ylabel("Spending Score")

plt.title("Customer Clusters using K-Means")

plt.show()

# =========================================
# CONCLUSION
# =========================================

print("\nConclusion:")
print("K-Means groups similar data points")
print("into clusters based on distance.")

print("\nHigher Silhouette Score means better clustering.")
print("Lower Davies-Bouldin Score means better cluster separation.")



K-Means Clustering is an unsupervised machine learning algorithm used to divide similar data points into different groups called clusters. Unlike classification algorithms, K-Means does not require labeled output data because it automatically identifies patterns in the dataset. The algorithm works by selecting a fixed number of clusters (K) and assigning each data point to the nearest cluster centroid using distance calculations. In this experiment, customer data containing Annual Income and Spending Score was used to group customers with similar purchasing behavior. K-Means clustering is commonly used in customer segmentation, market analysis, recommendation systems, and business intelligence applications.

First, the dataset was created using pandas DataFrame and the required features were selected for clustering. Since K-Means is a distance-based algorithm, feature scaling was performed using StandardScaler() so that all features contribute equally during distance calculation. Then, the Elbow Method was applied to determine the optimal value of K by calculating WCSS (Within Cluster Sum of Squares) for different cluster values and plotting them on a graph. After selecting the best K value, the KMeans() model was trained and cluster labels were assigned to the dataset. Additional evaluation metrics such as Silhouette Score and Davies-Bouldin Score were also calculated. The Silhouette Score measures how well data points fit within their clusters, while the Davies-Bouldin Score measures cluster separation quality.

The results showed that customers were successfully grouped into different clusters based on their Annual Income and Spending Score. The Elbow Graph helped identify the optimal number of clusters by showing the point where WCSS reduction became slower. The Cluster Visualization graph displayed customer groups using different colors, making the segmentation easy to understand visually. The Silhouette Score indicated the quality of clustering, where a higher value means better cluster formation, while a lower Davies-Bouldin Score indicated better separation between clusters. These graphs and evaluation metrics helped analyze clustering performance effectively and demonstrated how K-Means can identify hidden patterns in customer behavior.
