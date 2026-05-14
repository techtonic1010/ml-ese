# =========================================
# EXP 6: ENSEMBLE LEARNING - BOOSTING
# USING ADABOOST CLASSIFIER
#
# Problem:
# Predict whether a customer will Buy
# a Product or not using Boosting
#
# Evaluation:
# 1. Accuracy
# 2. Confusion Matrix
# 3. Classification Report
# 4. Graph Visualization
# =========================================

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import AdaBoostClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

# =========================================
# STEP 1: CREATE DATASET
# =========================================

data = {
    "Age": [22, 25, 47, 52, 46, 56, 48, 25, 44, 34,
            29, 31, 50, 41, 39],
    
    "Income": [15000, 29000, 48000, 60000, 52000,
               80000, 62000, 27000, 54000, 39000,
               35000, 42000, 76000, 50000, 45000],
    
    "Spending_Score": [39, 81, 6, 55, 31,
                       70, 15, 77, 29, 60,
                       73, 50, 20, 40, 65],
    
    "Buy_Product": ["No", "Yes", "No", "Yes", "No",
                    "Yes", "No", "Yes", "No", "Yes",
                    "Yes", "Yes", "No", "No", "Yes"]
}

df = pd.DataFrame(data)

# =========================================
# STEP 2: LABEL ENCODING
# =========================================

le = LabelEncoder()

df["Buy_Product"] = le.fit_transform(df["Buy_Product"])

# =========================================
# STEP 3: INPUT AND OUTPUT VARIABLES
# =========================================

X = df[["Age", "Income", "Spending_Score"]]

y = df["Buy_Product"]

# =========================================
# STEP 4: SPLIT DATA
# =========================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42
)

# =========================================
# STEP 5: CREATE ADABOOST MODEL
# =========================================

model = AdaBoostClassifier(
    n_estimators=50,
    random_state=42
)

# Train Model
model.fit(X_train, y_train)

# =========================================
# STEP 6: PREDICTION
# =========================================

y_pred = model.predict(X_test)

# =========================================
# STEP 7: EVALUATION
# =========================================

accuracy = accuracy_score(y_test, y_pred)

cm = confusion_matrix(y_test, y_pred)

report = classification_report(y_test, y_pred)

# =========================================
# DISPLAY RESULTS
# =========================================

print("===== ADABOOST CLASSIFIER =====")

print("\nAccuracy:")
print(accuracy)

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(report)

# =========================================
# STEP 8: CONFUSION MATRIX GRAPH
# =========================================

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No", "Yes"]
)

disp.plot()

plt.title("Confusion Matrix - AdaBoost")

plt.show()

# =========================================
# STEP 9: FEATURE IMPORTANCE GRAPH
# =========================================

importance = model.feature_importances_

features = X.columns

plt.figure(figsize=(6,4))

plt.bar(features, importance)

plt.xlabel("Features")
plt.ylabel("Importance")

plt.title("Feature Importance - AdaBoost")

plt.show()

# =========================================
# CONCLUSION
# =========================================

print("\nConclusion:")
print("AdaBoost improves performance by")
print("focusing more on wrongly classified data.")




Boosting is an ensemble learning technique where multiple weak learning models are combined sequentially to create a strong predictive model. Unlike bagging, where models work independently, boosting trains models one after another, and each new model focuses more on the mistakes made by the previous model. AdaBoost (Adaptive Boosting) is one of the most commonly used boosting algorithms. It improves prediction accuracy by assigning higher importance to incorrectly classified data points. In this experiment, AdaBoost was used to predict whether a customer will buy a product based on features such as Age, Income, and Spending Score.

First, the dataset was created using pandas DataFrame and the target values (“Yes” and “No”) were converted into numerical form using Label Encoding because machine learning models require numeric data. The dataset was then divided into input features (X) and output labels (y). After that, the data was split into training and testing datasets using train_test_split() to train and evaluate the model separately. The AdaBoostClassifier() model was created with multiple weak learners using the n_estimators parameter. The model was trained using the training dataset and predictions were generated on the testing dataset. Evaluation metrics such as Accuracy, Confusion Matrix, and Classification Report were used to measure model performance. Graphs for confusion matrix and feature importance were also plotted for better analysis.

The results showed that the AdaBoost classifier successfully predicted customer purchase behavior with good accuracy. The confusion matrix displayed correct and incorrect classifications, while the classification report provided precision, recall, and F1-score values for performance evaluation. The feature importance graph showed which input features contributed the most to predictions. Since boosting focuses on correcting previous errors, AdaBoost often provides higher accuracy and better learning performance compared to a single classifier. This experiment demonstrated how boosting improves model performance by combining multiple weak learners into a strong classifier.