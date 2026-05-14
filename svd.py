# =========================================
# EXP 10: SINGULAR VALUE DECOMPOSITION (SVD)
#
# Problem:
# Reduce dataset dimensions using SVD
#
# Evaluation:
# 1. Singular Values
# 2. SVD Visualization Graph
# =========================================

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import TruncatedSVD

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
# STEP 3: APPLY SVD
# =========================================

svd = TruncatedSVD(n_components=2)

X_svd = svd.fit_transform(X_scaled)

# =========================================
# STEP 4: DISPLAY SINGULAR VALUES
# =========================================

print("===== SVD RESULT =====")

print("\nSingular Values:")
print(svd.singular_values_)

# =========================================
# STEP 5: VISUALIZATION
# =========================================

plt.figure(figsize=(7,5))

plt.scatter(
    X_svd[:, 0],
    X_svd[:, 1]
)

plt.xlabel("Component 1")
plt.ylabel("Component 2")

plt.title("SVD Visualization")

plt.show()

# =========================================
# CONCLUSION
# =========================================

print("\nConclusion:")
print("SVD decomposes data into smaller")
print("matrices for dimensionality reduction.")



Singular Value Decomposition (SVD) is a matrix factorization and dimensionality reduction technique used in machine learning, recommendation systems, and data compression. SVD decomposes a dataset matrix into three smaller matrices representing important data patterns and relationships. It helps reduce dimensionality while preserving significant information from the original dataset. SVD is commonly used in text mining, image compression, and collaborative filtering systems. In this experiment, SVD was applied to customer data containing Age, Income, Spending Score, and Savings.

First, the dataset was created and converted into a pandas DataFrame. Feature scaling was performed using StandardScaler() to normalize the feature values before decomposition. Then, the TruncatedSVD() model was created with two components to reduce the dataset dimensions. The transformed dataset was generated using fit_transform(). After decomposition, singular values were displayed to measure the importance of each component in representing the dataset. Finally, a scatter plot was generated to visualize the reduced data in two dimensions.

The results showed that SVD successfully reduced the dataset dimensions while retaining important data patterns. The singular values represented the contribution strength of each component in explaining the dataset structure. The SVD visualization graph displayed the transformed low-dimensional data points clearly. SVD is highly useful for handling high-dimensional data efficiently and improving computational performance while maintaining essential information from the original dataset