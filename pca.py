# =========================================
# EXP 9: PRINCIPAL COMPONENT ANALYSIS (PCA)
#
# Problem:
# Reduce dataset dimensions using PCA
#
# Evaluation:
# 1. Explained Variance Ratio
# 2. PCA Visualization Graph
# =========================================

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# =========================================
# STEP 1: CREATE DATASET
# =========================================

data = {
    "Age": [22, 25, 47, 52, 46, 56, 48, 25, 44, 34],
    
    "Income": [15000, 29000, 48000, 60000, 52000,
               80000, 62000, 27000, 54000, 39000],
    
    "Spending_Score": [39, 81, 6, 55, 31,
                       70, 15, 77, 29, 60],
    
    "Savings": [5000, 7000, 15000, 20000, 17000,
                25000, 22000, 8000, 18000, 12000]
}

df = pd.DataFrame(data)

# =========================================
# STEP 2: FEATURE SCALING
# =========================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(df)

# =========================================
# STEP 3: APPLY PCA
# =========================================

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

# =========================================
# STEP 4: EXPLAINED VARIANCE
# =========================================

print("===== PCA RESULT =====")

print("\nExplained Variance Ratio:")
print(pca.explained_variance_ratio_)

# =========================================
# STEP 5: VISUALIZATION
# =========================================

plt.figure(figsize=(7,5))

plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1]
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.title("PCA Visualization")

plt.show()

# =========================================
# CONCLUSION
# =========================================

print("\nConclusion:")
print("PCA reduces dimensions while")
print("preserving maximum information.")



Principal Component Analysis (PCA) is a dimensionality reduction technique used to reduce the number of features in a dataset while preserving maximum important information. PCA transforms the original correlated features into a new set of uncorrelated variables called Principal Components. The first principal component captures the maximum variance in the data, while the next components capture the remaining variance. PCA is widely used for data compression, visualization, noise reduction, and improving machine learning model performance. In this experiment, PCA was applied to customer data containing Age, Income, Spending Score, and Savings.

First, the dataset was created using pandas DataFrame and feature scaling was applied using StandardScaler() because PCA is sensitive to feature magnitude. Then, the PCA() model was created with n_components=2 to reduce the dataset into two principal components. The transformed data was generated using fit_transform(). After dimensionality reduction, the explained variance ratio was displayed to show how much information each principal component retained from the original dataset. Finally, a scatter plot was drawn to visualize the reduced two-dimensional data.

The results showed that PCA successfully reduced the dataset dimensions while preserving most of the important information. The explained variance ratio indicated the percentage of variance captured by each principal component. The PCA visualization graph displayed the transformed data points in two dimensions, making the dataset easier to analyze visually. PCA helps simplify complex datasets, reduce computational cost, and improve visualization without losing significant information from the original data.