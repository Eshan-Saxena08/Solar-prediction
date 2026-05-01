# Task 1: Solar Prediction System
# Uses two models: Linear Regression and Decision Tree
# Compares them and saves the better one

import pandas as pd
import random
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error
import pickle

# Create Dataset ( 80 rows)

# We make our own data since we don't have a real sensor
# random.randint(a, b) picks a whole number between a and b
data = []

for _ in range(100):  # loop 100 times → 100 rows of data
    temp       = random.randint(20, 40)    # temperature in Celsius (realistic daytime range)
    irradiance = random.randint(200, 1000) # sunlight intensity in W/m² (low cloud → high sun)
    cloud      = random.randint(0, 100)    # cloud cover in % (0 = clear sky, 100 = fully cloudy)

    # Formula: more sun + less cloud = more energy
    # (1 - cloud/100) converts cloud% to a fraction that reduces output
    # 0.75 is the panel efficiency (75% of sunlight becomes electricity)
    output = irradiance * (1 - cloud / 100) * 0.75

    data.append([temp, irradiance, cloud, output])  # add this row to our list

# Convert list of rows into a proper table (DataFrame)
df = pd.DataFrame(data, columns=["temp", "irradiance", "cloud", "output"])

# Save to CSV so we can load it in other tasks
df.to_csv("solar_data.csv", index=False)
print("Dataset saved: solar_data.csv")
print(df.head())  # show first 5 rows to verify

# Prepare Data for Training

# X = inputs (what we know), y = output (what we want to predict)
X = df[["temp", "irradiance", "cloud"]]
y = df["output"]

# Split data: 80% for training, 20% for testing
# The model learns on train data, and we check accuracy on test data
# (test data is hidden from the model during training → fair evaluation)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train Model 1 – Linear Regression

# Linear Regression tries to find a straight-line formula like:
# output = a*temp + b*irradiance + c*cloud + d
# .fit() does the math to find best values of a, b, c, d
lr = LinearRegression()
lr.fit(X_train, y_train)
pred1 = lr.predict(X_test)  # use model to guess outputs for test inputs

# MAE = Mean Absolute Error = average difference between predicted and actual
# Lower MAE = better model
lr_error = mean_absolute_error(y_test, pred1)
print(f"\nLinear Regression MAE: {lr_error:.2f}")

#Train Model 2 – Decision Tree

# Decision Tree learns by asking yes/no questions:
# "Is irradiance > 600? → go left. Is cloud < 30? → go right." etc.
# max_depth=5 limits how many questions deep the tree goes (prevents overfitting)
dt = DecisionTreeRegressor(max_depth=5)
dt.fit(X_train, y_train)
pred2 = dt.predict(X_test)

dt_error = mean_absolute_error(y_test, pred2)
print(f"Decision Tree MAE:    {dt_error:.2f}")

# Compare and Choose Final Model

print("\nModel Comparison:")
print(f"  Linear Regression MAE: {lr_error:.2f}")
print(f"  Decision Tree MAE:     {dt_error:.2f}")

# Pick whichever model made smaller errors on test data
if dt_error < lr_error:
    model = dt
    print("Selected: Decision Tree (lower error)")
else:
    model = lr
    print("Selected: Linear Regression (lower error)")

# Decision Tree wins most of the time here because our formula
# (irradiance × cloud factor) has a non-linear multiplication
# that Decision Trees handle better than straight lines

# Test with Assignment Input

# Test input given in the PDF: Temperature=32, Irradiance=850, Cloud Cover=12
test = [[32, 850, 12]]
result = model.predict(test)
print(f"\nTest Input: temp=32, irradiance=850, cloud=12")
print(f"Predicted Output: {result[0]:.2f} W/m²")

#  Save Model to File

# pickle saves the trained model as a binary file
# Later, task3 (Flask API) will load this file and use it
pickle.dump(model, open("model.pkl", "wb"))
print("\nModel saved: model.pkl")

"""
Failure Cases:
- Input out of range: temp=70°C (never seen in training) → bad prediction
- Our formula ignores humidity, wind, panel age
- Synthetic data may not reflect real sensor readings
- No seasonal variation (July and May treated the same)
 
Improvements:
- Use real solar data from NASA POWER API
- Add more features (humidity, wind speed, hour of day)
- Use cross-validation instead of single train/test split
"""