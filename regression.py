# =========================================
# EXP 1: SIMPLE LINEAR REGRESSION
# Problem:
# Build a Simple Linear Regression model
# and evaluate its performance using RMSE.
# =========================================

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from math import sqrt

# Sample Dataset
data = {
    "Hours_Studied": [1, 2, 3, 4, 5, 6, 7, 8],
    "Marks": [35, 40, 50, 55, 65, 70, 75, 85]
}

df = pd.DataFrame(data)

# Independent and Dependent Variables
X = df[["Hours_Studied"]]
y = df["Marks"]

# Create Model
model = LinearRegression()

# Train Model
model.fit(X, y)

# Predict Output
y_pred = model.predict(X)

# Calculate RMSE using code
rmse_code = sqrt(mean_squared_error(y, y_pred))

# Manual RMSE Calculation
errors = y - y_pred
squared_errors = errors ** 2
mse_manual = sum(squared_errors) / len(y)
rmse_manual = sqrt(mse_manual)

# Results
print("===== SIMPLE LINEAR REGRESSION =====")
print("Slope:", model.coef_[0])
print("Intercept:", model.intercept_)

print("\nActual Values:")
print(list(y))

print("\nPredicted Values:")
print(y_pred)

print("\nRMSE (Code):", rmse_code)
print("RMSE (Manual):", rmse_manual)

print("\nExplanation:")
print("Minor differences may occur due to rounding of decimal values.")





# =========================================
# EXP 1: MULTIPLE LINEAR REGRESSION
# Problem:
# Build a Multiple Linear Regression model
# and evaluate its performance using RMSE.
# =========================================

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from math import sqrt

# Sample Dataset
data = {
    "Hours_Studied": [1, 2, 3, 4, 5, 6, 7, 8],
    "Attendance": [60, 65, 70, 72, 78, 80, 85, 90],
    "Assignments": [1, 2, 2, 3, 3, 4, 4, 5],
    "Marks": [35, 40, 50, 55, 65, 70, 75, 85]
}

df = pd.DataFrame(data)

# Independent Variables
X = df[["Hours_Studied", "Attendance", "Assignments"]]

# Dependent Variable
y = df["Marks"]

# Create Model
model = LinearRegression()

# Train Model
model.fit(X, y)

# Predict Output
y_pred = model.predict(X)

# RMSE using code
rmse_code = sqrt(mean_squared_error(y, y_pred))

# Manual RMSE Calculation
errors = y - y_pred
squared_errors = errors ** 2
mse_manual = sum(squared_errors) / len(y)
rmse_manual = sqrt(mse_manual)

# Results
print("===== MULTIPLE LINEAR REGRESSION =====")

print("\nCoefficients:")
print("Hours Studied Coefficient:", model.coef_[0])
print("Attendance Coefficient:", model.coef_[1])
print("Assignments Coefficient:", model.coef_[2])

print("\nIntercept:", model.intercept_)

print("\nActual Values:")
print(list(y))

print("\nPredicted Values:")
print(y_pred)

print("\nRMSE (Code):", rmse_code)
print("RMSE (Manual):", rmse_manual)

print("\nExplanation:")
print("The RMSE values are almost the same.")
print("Small differences can happen because of decimal rounding during manual calculations.")




Formula:

MSE=
n
∑(y−
y
^
	​

)
2
	​
