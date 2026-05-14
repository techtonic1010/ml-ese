# =========================================
# EXP 5: ENSEMBLE LEARNING - BAGGING
# USING RANDOM FOREST CLASSIFIER
#
# Problem:
# Predict whether a customer will Buy
# a Product or not using Random Forest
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
from sklearn.ensemble import RandomForestClassifier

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
# STEP 5: CREATE RANDOM FOREST MODEL
# =========================================

model = RandomForestClassifier(
    n_estimators=100,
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

print("===== RANDOM FOREST CLASSIFIER =====")

print("\nAccuracy:")
print(accuracy)

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(report)

# =========================================
# STEP 8: DRAW CONFUSION MATRIX GRAPH
# =========================================

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No", "Yes"]
)

disp.plot()

plt.title("Confusion Matrix - Random Forest")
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

plt.title("Feature Importance - Random Forest")

plt.show()

# =========================================
# CONCLUSION
# =========================================

print("\nConclusion:")
print("Random Forest uses multiple decision trees")
print("and combines their outputs for better accuracy.")




Ensemble Learning is a machine learning technique where multiple models are combined to improve prediction accuracy and reduce errors. Random Forest is one of the most popular ensemble learning algorithms that uses the bagging technique. In Random Forest, many Decision Trees are created using different random subsets of the dataset, and the final prediction is made based on majority voting in classification problems. This helps reduce overfitting and increases model stability compared to a single Decision Tree. In this experiment, Random Forest was used to predict whether a customer will buy a product or not using features such as Age, Income, and Spending Score.

First, the dataset was created using pandas DataFrame and the target variable containing “Yes” and “No” values was converted into numerical form using Label Encoding. Then the dataset was divided into input features (X) and output labels (y). After that, the data was split into training and testing datasets using train_test_split() so the model could be trained on one part of the data and tested on unseen data. The RandomForestClassifier() was created with multiple decision trees using the n_estimators parameter. The model was then trained using fit() and predictions were generated using predict(). Evaluation metrics such as Accuracy, Confusion Matrix, and Classification Report were used to measure model performance. Graphs like the confusion matrix plot and feature importance graph were also generated to visually analyze the results.

The results showed that the Random Forest classifier successfully classified customer purchase behavior with good accuracy. The confusion matrix displayed the number of correctly and incorrectly classified samples, while the classification report provided precision, recall, and F1-score values. The feature importance graph showed which features had the highest impact on prediction. Since Random Forest combines the predictions of multiple trees, it generally provides better performance, higher accuracy, and reduced overfitting compared to individual classifiers. This experiment demonstrated how ensemble learning improves the reliability and efficiency of machine learning models.