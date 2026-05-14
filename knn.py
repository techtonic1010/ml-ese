# =========================================
# EXP 3: K-NEAREST NEIGHBORS (KNN)
# Problem:
# Build a KNN classifier to predict whether
# a customer will Purchase a Product (Yes/No)
# using:
# Age, Annual Income, Spending Score
#
# Evaluate using:
# Accuracy, Confusion Matrix,
# Precision, Recall, F1-Score
# =========================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# =========================================
# STEP 1: CREATE DATASET
# =========================================

data = {
    "Age": [22, 25, 47, 52, 46, 56, 48, 25, 44, 34],
    
    "Annual_Income": [15000, 29000, 48000, 60000, 52000,
                      80000, 62000, 27000, 54000, 39000],
    
    "Spending_Score": [39, 81, 6, 55, 31, 70, 15, 77, 29, 60],
    
    "Purchase": ["No", "Yes", "No", "Yes", "No",
                 "Yes", "No", "Yes", "No", "Yes"]
}

df = pd.DataFrame(data)

# =========================================
# STEP 2: HANDLE MISSING VALUES
# =========================================

# Add one missing value for demonstration
df.loc[3, "Annual_Income"] = np.nan

# Replace missing values using mean
imputer = SimpleImputer(strategy="mean")

df["Annual_Income"] = imputer.fit_transform(
    df[["Annual_Income"]]
)

# =========================================
# STEP 3: LABEL ENCODING
# =========================================

le = LabelEncoder()

df["Purchase"] = le.fit_transform(df["Purchase"])

# =========================================
# STEP 4: INPUT AND OUTPUT VARIABLES
# =========================================

X = df[["Age", "Annual_Income", "Spending_Score"]]
y = df["Purchase"]

# =========================================
# STEP 5: FEATURE SCALING
# =========================================

scaler = StandardScaler()

X = scaler.fit_transform(X)

# =========================================
# STEP 6: SPLIT DATA
# =========================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42
)

# =========================================
# STEP 7: TRAIN KNN MODEL
# =========================================

# Try different K values
k_values = [1, 3, 5]

for k in k_values:

    print("\n=================================")
    print("RESULT FOR K =", k)
    print("=================================")

    # Create Model
    model = KNeighborsClassifier(
        n_neighbors=k,
        metric='euclidean'
    )

    # Train Model
    model.fit(X_train, y_train)

    # Prediction
    y_pred = model.predict(X_test)

    # =========================================
    # STEP 8: EVALUATION
    # =========================================

    accuracy = accuracy_score(y_test, y_pred)

    cm = confusion_matrix(y_test, y_pred)

    precision = precision_score(y_test, y_pred)

    recall = recall_score(y_test, y_pred)

    f1 = f1_score(y_test, y_pred)

    # =========================================
    # DISPLAY RESULTS
    # =========================================

    print("\nAccuracy:")
    print(accuracy)

    print("\nConfusion Matrix:")
    print(cm)

    print("\nPrecision:")
    print(precision)

    print("\nRecall:")
    print(recall)

    print("\nF1 Score:")
    print(f1)

# =========================================
# CONCLUSION
# =========================================

print("\n=================================")
print("CONCLUSION")
print("=================================")

print("""
1. KNN is a distance-based classification algorithm.

2. Euclidean distance is used to find the nearest neighbors.

3. Small K values may lead to overfitting.

4. Large K values may reduce accuracy.

5. The best K value is the one giving
   highest testing accuracy and balanced metrics.
""")






In this experiment, we developed a K-Nearest Neighbors (KNN) classifier to predict whether a customer will purchase a product based on features such as Age, Annual Income, and Spending Score. First, a dataset was created and converted into a pandas DataFrame. Missing values were handled using the SimpleImputer() method, which replaced missing values with the mean of the column. Since KNN is a distance-based algorithm, feature scaling was performed using StandardScaler() to ensure all features have equal importance. The target variable “Purchase” was converted into numerical form using Label Encoding. Finally, the dataset was divided into training and testing sets using train_test_split().

After preprocessing, the KNN model was implemented using different values of K such as 1, 3, and 5 with Euclidean distance as the distance metric. The model was trained on the training data and predictions were made on the testing data. Performance was evaluated using Accuracy, Confusion Matrix, Precision, Recall, and F1-score. By comparing the results for different K values, we analyzed how the choice of K affects the classifier’s performance. Smaller K values can cause overfitting, while very large K values may reduce accuracy. The optimal K value is selected based on the highest accuracy and balanced evaluation metrics.


K-Nearest Neighbors (KNN) is a supervised machine learning algorithm used mainly for classification problems. It works on the principle of similarity, where a new data point is classified based on the majority class of its nearest neighbors. In this experiment, the KNN classifier was used to predict whether a customer will purchase a product or not using features such as Age, Annual Income, and Spending Score. Before applying KNN, the dataset was preprocessed by handling missing values using mean replacement and scaling the features using StandardScaler(). Feature scaling is very important in KNN because the algorithm calculates Euclidean distance, and features with larger values can dominate the distance calculation if scaling is not performed. The dataset was then divided into training and testing datasets for model evaluation.

The code trained the KNN model for different values of K such as 1, 3, and 5 to observe how the choice of neighbors affects performance. For each K value, predictions were made on the testing data and evaluation metrics such as Accuracy, Confusion Matrix, Precision, Recall, and F1-score were calculated. The confusion matrix showed the number of correctly and incorrectly classified instances, while precision measured prediction correctness, recall measured the ability to identify actual positive cases, and F1-score provided a balance between precision and recall. Smaller K values may lead to overfitting because the model becomes too sensitive to nearby points, whereas larger K values may reduce accuracy by oversimplifying classification. The optimal K value is the one that gives the best testing accuracy along with balanced precision, recall, and F1-score, indicating better overall model performance.