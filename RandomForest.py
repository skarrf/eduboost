# RandomForest / DecisionTree

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

# Load the cleaned data
df = pd.read_csv("clean.csv")

# Drop high-leakage column
df = df.drop(columns=["Total_Score"])

# Features and label
X = df.drop(columns=["Grade"])
y = df["Grade"]

# Normalize features (optional)
# scaler = StandardScaler()
# X_scaled = scaler.fit_transform(X)

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define and tune the Random Forest model
param_grid = {
    "n_estimators": [100, 150, 200],
    "max_depth": [5, 10, 15],
    "min_samples_split": [2, 5],
    "max_features": ["auto", "sqrt", "log2"]
}

rf = RandomForestRegressor(random_state=42)
grid = GridSearchCV(estimator=rf, param_grid=param_grid, cv=5, scoring='neg_mean_squared_error', n_jobs=-1)
grid.fit(X_train, y_train)

# Best model
best_rf = grid.best_estimator_
print("Best Parameters Found:")
print(grid.best_params_)

# Evaluate
test_prediction = best_rf.predict(X_test)
test_loss = mean_squared_error(y_test, test_prediction)

mae = mean_absolute_error(y_test, test_prediction)
mse = mean_squared_error(y_test, test_prediction)
residuals = np.array(y_test) - np.array(test_prediction)
l2_norm = np.linalg.norm(residuals)

print("\nEvaluation Metrics:")
print(f"Final Test Loss: {test_loss:4f}")
print(f"Mean Absolute Error (MAE): {mae:4f}")
print(f"Mean Squared Error (MSE): {mse:4f}")
print(f"L2-Norm: {l2_norm:4f}")

# Feature importance
importances = best_rf.feature_importances_
feature_names = df.drop(columns=["Grade"]).columns
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

print("\nTop Important Features:")
print(importance_df.head(5))

# Plot feature importance
plt.figure(figsize=(10, 6))
plt.barh(importance_df["Feature"], importance_df["Importance"], color="skyblue")
plt.xlabel("Importance")
plt.title("Feature Importance in Improved Random Forest")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()
