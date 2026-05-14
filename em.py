# =========================================
# EXP 8: EXPECTATION-MAXIMIZATION (EM)
# USING GAUSSIAN MIXTURE MODEL (GMM)
#
# Problem:
# Group customers into clusters based on:
# 1. Annual Income
# 2. Spending Score
#
# Evaluation:
# 1. Cluster Visualization
# 2. Silhouette Score
# 3. Davies-Bouldin Score
# =========================================

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.mixture import GaussianMixture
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
# STEP 4: CREATE EM MODEL
# USING GAUSSIAN MIXTURE MODEL
# =========================================

gmm = GaussianMixture(
    n_components=3,
    random_state=42
)

# Train Model and Predict Clusters
clusters = gmm.fit_predict(X_scaled)

# Add cluster labels
df["Cluster"] = clusters

# =========================================
# STEP 5: EVALUATION METRICS
# =========================================

silhouette = silhouette_score(X_scaled, clusters)

davies = davies_bouldin_score(X_scaled, clusters)

# =========================================
# STEP 6: DISPLAY RESULTS
# =========================================

print("===== EM ALGORITHM USING GMM =====")

print("\nClustered Dataset:")
print(df)

print("\nSilhouette Score:")
print(silhouette)

print("\nDavies-Bouldin Score:")
print(davies)

# =========================================
# STEP 7: VISUALIZE CLUSTERS
# =========================================

plt.figure(figsize=(7,5))

plt.scatter(
    df["Annual_Income"],
    df["Spending_Score"],
    c=df["Cluster"]
)

plt.xlabel("Annual Income")
plt.ylabel("Spending Score")

plt.title("Customer Clusters using EM Algorithm")

plt.show()

# =========================================
# CONCLUSION
# =========================================

print("\nConclusion:")
print("EM Algorithm groups data probabilistically")
print("using Gaussian distributions.")

print("\nHigher Silhouette Score means better clustering.")
print("Lower Davies-Bouldin Score means better separation.")




Expectation-Maximization (EM) is an unsupervised machine learning algorithm used for clustering and probabilistic modeling. Unlike K-Means clustering, which assigns each data point strictly to one cluster, the EM algorithm calculates the probability of a data point belonging to different clusters. EM commonly uses the Gaussian Mixture Model (GMM), where data is assumed to be generated from multiple Gaussian distributions. The algorithm works in two iterative steps: the Expectation step estimates the probability of cluster membership, and the Maximization step updates the cluster parameters to maximize the likelihood of the data. In this experiment, the EM algorithm was used to group customers based on Annual Income and Spending Score.

First, the dataset was created using pandas DataFrame and the required features were selected for clustering. Feature scaling was performed using StandardScaler() because clustering algorithms work better when all features are on a similar scale. Then, the Gaussian Mixture Model (GaussianMixture) was created with three clusters using the n_components parameter. The model was trained using the dataset and cluster labels were predicted using fit_predict(). After clustering, evaluation metrics such as Silhouette Score and Davies-Bouldin Score were calculated to measure clustering quality. A cluster visualization graph was also plotted to visually represent customer groups formed by the EM algorithm.

The results showed that customers were successfully divided into different probabilistic clusters based on Annual Income and Spending Score. The cluster visualization graph displayed different customer segments using different colors. The Silhouette Score indicated how well data points matched their assigned clusters, while the Davies-Bouldin Score measured the separation between clusters. Compared to K-Means, the EM algorithm provides more flexibility because it uses probability distributions instead of strict distance-based assignment. This experiment demonstrated how the EM algorithm can effectively discover hidden patterns and soft clustering structures in customer data.