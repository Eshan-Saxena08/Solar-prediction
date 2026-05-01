import pandas as pd
import random
from sklearn.tree import DecisionTreeRegressor

# STEP 1: Generate Data with Seasonal Variation

data = []

for day in range(180): # 180 rows (one row per "day")

    # ── Seasonal Factor ──
    # day % 30 gives a number 0–29 that repeats every 30 days (like months)
    # Dividing by 100 gives a small fraction: 0.00 to 0.29
    # Adding 1 gives: 1.00 to 1.29 → a multiplier that slowly varies
    # This mimics seasonal change: some months get more sun than others
    season_factor = 1 + (day % 30) / 100

    # ── Random Inputs ──
    temp  = random.randint(20, 40)    # temperature, same range as Task 1

    # irradiance is multiplied by season_factor
    # So peak season rows can go up to 1000 * 1.29 = 1290 W/m²
    irr   = random.randint(300, 1000) * season_factor

    # Cloud cover capped at 80 (not 100) — assumes at least 20% chance of sun
    cloud = random.randint(0, 80)

    # ── Energy Formula ──
    # irr already includes seasonal boost, so output reflects seasonal variation
    output = irr * (1 - cloud / 100) * 0.7

    data.append([temp, irr, cloud, output])  # append one row

#Save to CSV

df = pd.DataFrame(data, columns=["temp", "irr", "cloud", "output"])
df.to_csv("synthetic_data.csv", index=False)

print("Synthetic dataset saved: synthetic_data.csv")

# STEP 3: Verify Seasonal Pattern

# Add a "month" column to check seasonal variation makes sense
df["month"] = [d % 30 for d in range(180)]

# Group rows by month and average the irradiance
# If seasonal_factor is working, months 25-29 should have higher irr than months 0-4
monthly_avg = df.groupby("month")[["irr", "output"]].mean().round(2)
print("\nAverage irradiance by month index (should increase over 0→29):")
print(monthly_avg.to_string())

# Train Model on Synthetic Data

# Using max_depth=5 
# This limits tree depth to prevent memorising the training data
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

X = df[["temp", "irr", "cloud"]]
y = df["output"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = DecisionTreeRegressor(max_depth=5)
# max_depth=5 means the tree can ask at most 5 yes/no questions
# Without max_depth, the tree memorises training data (overfitting)
model.fit(X_train, y_train)

preds = model.predict(X_test)
mae   = mean_absolute_error(y_test, preds)
print(f"\nDecision Tree (max_depth=5) MAE on synthetic data: {mae:.2f}")

#explainations
"""
Limitations of this synthetic data:
1. season_factor is a simple repeating pattern, not real monthly irradiance data
2. Temperature is still random (not correlated with season)
3. No time-of-day variation (noon vs morning treated the same)
4. Cloud cover capped at 80 but real monsoons can hit 95%+
5. No panel degradation, dust, or shading effects
 
Improvements:
- Use real irradiance data per month from NASA POWER API
- Add hour-of-day feature with cosine curve
- Correlate humidity with cloud cover
- Add panel age as a feature (efficiency drops ~0.5% per year)
"""
