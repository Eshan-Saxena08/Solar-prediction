#  Model Optimization for Low-End Devices (2GB RAM)
# We compare a big model vs a small model
# and explain when to use on-device vs API

import pandas as pd
import random
import time
import pickle
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

#  Make the Dataset (same as Task 1)

data = []
for _ in range(100):
    temp       = random.randint(20, 40)
    irradiance = random.randint(200, 1000)
    cloud      = random.randint(0, 100)
    output     = irradiance * (1 - cloud / 100) * 0.75
    data.append([temp, irradiance, cloud, output])

df = pd.DataFrame(data, columns=["temp", "irradiance", "cloud", "output"])

X = df[["temp", "irradiance", "cloud"]]
y = df["output"]

# 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

#  Big Model (not optimized)

# No max_depth = tree grows as big as it wants
# This uses more memory and can overfit (memorise training data)
big_model = DecisionTreeRegressor()
big_model.fit(X_train, y_train)

big_preds = big_model.predict(X_test)
big_error = mean_absolute_error(y_test, big_preds)

# Time how long one prediction takes
start = time.time()
big_model.predict([[32, 850, 12]])
big_time = (time.time() - start) * 1000  # convert to milliseconds

print("Big Model (no depth limit):")
print(f"  Error : {big_error:.2f}")
print(f"  Time  : {big_time:.4f} ms")

# STEP 3: Small Model (optimized)

# max_depth=3 means the tree only asks 3 yes/no questions max
# This makes it smaller, faster, and uses less RAM
# Slight accuracy loss is acceptable on low-end devices
small_model = DecisionTreeRegressor(max_depth=3)
small_model.fit(X_train, y_train)

small_preds = small_model.predict(X_test)
small_error = mean_absolute_error(y_test, small_preds)

start = time.time()
small_model.predict([[32, 850, 12]])
small_time = (time.time() - start) * 1000

print("\nSmall Model (max_depth=3):")
print(f"  Error : {small_error:.2f}")
print(f"  Time  : {small_time:.4f} ms")

# Even Lighter - Linear Regression

# Linear Regression is the lightest possible model
# It is just a simple formula: output = a*temp + b*irr + c*cloud + d
# Uses almost zero memory, works on any device
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)

lr_preds = lr_model.predict(X_test)
lr_error = mean_absolute_error(y_test, lr_preds)

start = time.time()
lr_model.predict([[32, 850, 12]])
lr_time = (time.time() - start) * 1000

print("\nLinear Regression (lightest):")
print(f"  Error : {lr_error:.2f}")
print(f"  Time  : {lr_time:.4f} ms")

# Compare All Three

print("\n-- Comparison --")
print(f"{'Model':<30} {'Error':>8} {'Speed':>10}")
print("-" * 50)
print(f"{'Big DT (no limit)':<30} {big_error:>8.2f} {big_time:>8.4f}ms")
print(f"{'Small DT (depth=3)':<30} {small_error:>8.2f} {small_time:>8.4f}ms")
print(f"{'Linear Regression':<30} {lr_error:>8.2f} {lr_time:>8.4f}ms")

#Save the Optimized Model

# We pick the small model for low-end devices
# It has good enough accuracy and uses less memory
pickle.dump(small_model, open("model_optimized.pkl", "wb"))
print("\nOptimized model saved as model_optimized.pkl")

#explainations
"""
Speed vs Accuracy Trade-off:
- Big model   -> most accurate, uses more RAM, slower
- Small model -> slightly less accurate, uses less RAM, faster
- Linear      -> least accurate, almost no RAM, fastest
 
For a 2GB RAM device, use the Small model (max_depth=3).
It gives good accuracy without overloading the device.
"""
 

"""
On-Device vs API:
 
On-Device (run model on the phone/sensor itself):
  + Works without internet
  + Fast response (no network delay)
  - Device must have enough RAM to load model
  - Harder to update the model
 
API (send data to server, get prediction back):
  + Server has more power and RAM
  + Easy to update model on server
  - Needs internet connection
  - Adds network delay (50-500ms)
 
Best choice for this project:
  Use on-device with the small optimized model.
  Solar sensors are often in remote areas with no internet.
"""
 
"""
Limitations:
- We only tested 3 models; more options exist (e.g. Random Forest)
- Timing results vary depending on the device and CPU load
- Small model may struggle with very complex real-world data
 
Improvements:
- Use joblib instead of pickle (faster for large models)
- Test on actual low-RAM hardware to get real numbers
- Remove unused features to make model even smaller
"""