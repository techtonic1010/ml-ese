# =========================================
# EXP 11: LINEAR DISCRIMINANT ANALYSIS (LDA)
#
# Problem:
# Perform dimensionality reduction and
# classification using LDA
#
# Evaluation:
# 1. Accuracy
# 2. Confusion Matrix
# 3. LDA Visualization
# =========================================

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay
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
    
    "Savings": [5000, 7000, 15000, 20000, 17000,
                25000, 22000, 8000, 18000, 12000],
    
    "Purchase": ["No", "Yes", "No", "Yes", "No",
                 "Yes", "No", "Yes", "No", "Yes"]
}

df = pd.DataFrame(data)

# =========================================
# STEP 2: LABEL ENCODING
# =========================================

le = LabelEncoder()

df["Purchase"] = le.fit_transform(df["Purchase"])

# =========================================
# STEP 3: INPUT AND OUTPUT VARIABLES
# =========================================

X = df[["Age", "Income", "Spending_Score", "Savings"]]

y = df["Purchase"]

# =========================================
# STEP 4: FEATURE SCALING
# =========================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# =========================================
# STEP 5: SPLIT DATA
# =========================================

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y,
    test_size=0.3,
    random_state=42
)

# =========================================
# STEP 6: APPLY LDA
# =========================================

lda = LinearDiscriminantAnalysis(n_components=1)

X_train_lda = lda.fit_transform(X_train, y_train)

X_test_lda = lda.transform(X_test)

# =========================================
# STEP 7: TRAIN LDA CLASSIFIER
# =========================================

lda.fit(X_train, y_train)

# Prediction
y_pred = lda.predict(X_test)

# =========================================
# STEP 8: EVALUATION
# =========================================

accuracy = accuracy_score(y_test, y_pred)

cm = confusion_matrix(y_test, y_pred)

# =========================================
# DISPLAY RESULTS
# =========================================

print("===== LDA RESULT =====")

print("\nAccuracy:")
print(accuracy)

print("\nConfusion Matrix:")
print(cm)

# =========================================
# STEP 9: CONFUSION MATRIX GRAPH
# =========================================

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No", "Yes"]
)

disp.plot()

plt.title("Confusion Matrix - LDA")

plt.show()

# =========================================
# STEP 10: LDA VISUALIZATION
# =========================================

plt.figure(figsize=(7,5))

plt.scatter(
    X_train_lda,
    y_train
)

plt.xlabel("LDA Component 1")
plt.ylabel("Class")

plt.title("LDA Visualization")

plt.show()

# =========================================
# CONCLUSION
# =========================================

print("\nConclusion:")
print("LDA reduces dimensions and")
print("improves class separability.")


Linear Discriminant Analysis (LDA) is a supervised machine learning and dimensionality reduction technique used to separate different classes effectively. Unlike PCA, which focuses on maximizing variance, LDA focuses on maximizing class separability. LDA transforms the original features into a smaller set of linear discriminants while preserving the information needed for classification. It is commonly used in pattern recognition, face recognition, medical diagnosis, and classification problems. In this experiment, LDA was used to classify whether a customer will purchase a product based on features such as Age, Income, Spending Score, and Savings.

First, the dataset was created using pandas DataFrame and the target variable (“Yes” and “No”) was converted into numerical values using Label Encoding. Then, input features (X) and output labels (y) were separated. Feature scaling was applied using StandardScaler() because LDA performs better when features are normalized. After splitting the dataset into training and testing data, the LinearDiscriminantAnalysis() model was created with one component for dimensionality reduction. The model transformed the data into a lower-dimensional space and was trained to classify customer purchase behavior. Predictions were then generated for the testing dataset.

The results showed that LDA successfully classified customer purchase behavior with good accuracy. The confusion matrix displayed correct and incorrect classifications, helping evaluate model performance visually. The LDA visualization graph showed how different classes were separated after dimensionality reduction. Since LDA focuses on maximizing the separation between classes, it improves classification performance while reducing the number of dimensions. This experiment demonstrated how LDA can simplify datasets and improve classification efficiency at the same time.