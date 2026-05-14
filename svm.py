# =========================================
# EXP 4: SUPPORT VECTOR MACHINE (SVM)
# Problem:
# Build a Linear SVM classifier,
# predict test labels and evaluate using:
#
# 1. Accuracy
# 2. Confusion Matrix
# 3. Precision
# 4. Recall
# =========================================

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score
)

# =========================================
# STEP 1: CREATE DATASET
# =========================================

data = {
    "Age": [22, 25, 47, 52, 46, 56, 48, 25, 44, 34],
    
    "Income": [15000, 29000, 48000, 60000, 52000,
               80000, 62000, 27000, 54000, 39000],
    
    "Spending_Score": [39, 81, 6, 55, 31,
                       70, 15, 77, 29, 60],
    
    "Purchase": ["No", "Yes", "No", "Yes", "No",
                 "Yes", "No", "Yes", "No", "Yes"]
}

df = pd.DataFrame(data)

# =========================================
# STEP 2: LABEL ENCODING
# Convert text values into numbers
# =========================================

le = LabelEncoder()

df["Purchase"] = le.fit_transform(df["Purchase"])

# =========================================
# STEP 3: INPUT AND OUTPUT VARIABLES
# =========================================

X = df[["Age", "Income", "Spending_Score"]]

y = df["Purchase"]

# =========================================
# STEP 4: FEATURE SCALING
# SVM performs better on scaled data
# =========================================

scaler = StandardScaler()

X = scaler.fit_transform(X)

# =========================================
# STEP 5: SPLIT DATA
# =========================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42
)

# =========================================
# STEP 6: CREATE LINEAR SVM MODEL
# =========================================

model = SVC(kernel='linear')

# Train Model
model.fit(X_train, y_train)

# =========================================
# STEP 7: PREDICTION
# =========================================

y_pred = model.predict(X_test)

# =========================================
# STEP 8: EVALUATION
# =========================================

accuracy = accuracy_score(y_test, y_pred)

cm = confusion_matrix(y_test, y_pred)

precision = precision_score(y_test, y_pred)

recall = recall_score(y_test, y_pred)

# =========================================
# DISPLAY RESULTS
# =========================================

print("===== LINEAR SVM CLASSIFIER =====")

print("\nActual Test Values:")
print(list(y_test))

print("\nPredicted Values:")
print(list(y_pred))

print("\nAccuracy:")
print(accuracy)

print("\nConfusion Matrix:")
print(cm)

print("\nPrecision:")
print(precision)

print("\nRecall:")
print(recall)

print("\nConclusion:")
print("Linear SVM successfully classified the dataset.")




Support Vector Machine (SVM) is a supervised machine learning algorithm mainly used for classification problems. The main objective of SVM is to find the best decision boundary, called a hyperplane, that separates different classes with maximum margin. In this experiment, a Linear SVM classifier was used to predict whether a customer will purchase a product or not based on features such as Age, Income, and Spending Score. Linear SVM is suitable when the data can be separated using a straight-line boundary. SVM is widely used because it provides good accuracy and works effectively for both small and large datasets.

Procedure and Why Each Step is Used

First, the dataset was created and stored in a pandas DataFrame. Since machine learning models cannot understand text labels like “Yes” and “No,” Label Encoding was used to convert categorical output values into numerical form. After that, feature scaling was applied using StandardScaler() because SVM depends on distance calculations, and scaling ensures that all features contribute equally to the model. The dataset was then divided into training and testing datasets using train_test_split(). The Linear SVM model was created using SVC(kernel='linear') and trained on the training dataset so it could learn patterns and relationships between input features and output classes.

Result and Interpretation

After training, the model predicted labels for the testing dataset. The performance of the classifier was evaluated using Accuracy, Confusion Matrix, Precision, and Recall. Accuracy measured the overall correctness of predictions, while the confusion matrix showed the number of correct and incorrect classifications. Precision measured how many predicted positive values were actually correct, and Recall measured how effectively the model identified actual positive cases. The results showed that the Linear SVM classifier successfully classified customer purchase behavior with good performance. This experiment demonstrated that SVM is an efficient classification algorithm for binary classification problems.