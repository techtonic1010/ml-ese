# =========================================
# EXP 2: DECISION TREE CLASSIFICATION
# Problem:
# Build a Decision Tree model to predict
# whether a customer will Buy a Product
# (Yes/No) using:
# Age, Income, Student Status, Credit Rating
#
# Find Accuracy on Training and Testing Data
# =========================================

import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

# Sample Dataset
data = {
    "Age": ["Youth", "Youth", "Middle", "Senior", "Senior",
            "Senior", "Middle", "Youth", "Youth", "Senior"],
    
    "Income": ["High", "High", "High", "Medium", "Low",
               "Low", "Low", "Medium", "Low", "Medium"],
    
    "Student": ["No", "No", "No", "No", "Yes",
                "Yes", "Yes", "No", "Yes", "Yes"],
    
    "Credit_Rating": ["Fair", "Excellent", "Fair", "Fair", "Fair",
                      "Excellent", "Excellent", "Fair", "Fair", "Fair"],
    
    "Buy_Product": ["No", "No", "Yes", "Yes", "Yes",
                    "No", "Yes", "No", "Yes", "Yes"]
}

# Convert dataset into DataFrame
df = pd.DataFrame(data)

# Label Encoding for converting text to numbers
le = LabelEncoder()

for column in df.columns:
    df[column] = le.fit_transform(df[column])

# Independent Variables
X = df.drop("Buy_Product", axis=1)

# Dependent Variable
y = df["Buy_Product"]

# Split dataset into Training and Testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Create Decision Tree Model
model = DecisionTreeClassifier()

# Train Model
model.fit(X_train, y_train)

# Predictions
train_pred = model.predict(X_train)
test_pred = model.predict(X_test)

# Accuracy Calculation
train_accuracy = accuracy_score(y_train, train_pred)
test_accuracy = accuracy_score(y_test, test_pred)

# Results
print("===== DECISION TREE CLASSIFICATION =====")

print("\nTraining Accuracy:")
print(train_accuracy)

print("\nTesting Accuracy:")
print(test_accuracy)

print("\nActual Test Values:")
print(list(y_test))

print("\nPredicted Test Values:")
print(list(test_pred))

print("\nConclusion:")
print("Decision Tree model is used for classification problems.")
print("Accuracy measures how correctly the model predicts output values.")





In this experiment, we built a Decision Tree Classification model to predict whether a customer will buy a product or not based on features such as Age, Income, Student Status, and Credit Rating. First, a sample dataset was created and converted into a pandas DataFrame. Since machine learning models cannot directly understand text values like “Youth” or “High,” Label Encoding was used to convert categorical data into numerical form. The dataset was then divided into independent variables (input features) and the dependent variable (Buy Product). After that, the data was split into training data and testing data using train_test_split().

Next, the DecisionTreeClassifier() model was created and trained using the training dataset. Once the model learned the patterns from the training data, predictions were made on both training and testing datasets. The performance of the model was evaluated using Accuracy Score, which measures how many predictions were correct. Training accuracy shows how well the model learned from the training data, while testing accuracy checks how well the model performs on unseen data. This experiment demonstrated how Decision Tree algorithms can be used for classification tasks and decision-making problems in machine learning.